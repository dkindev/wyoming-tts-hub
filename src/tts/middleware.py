import asyncio
import contextlib
from collections.abc import AsyncIterator, Callable, Iterator

from loguru import logger

from src.tts.models import ModelInfo, TextFormat, TtsResult, Voice
from src.tts.preprocessing import TextNormalizer, TextNormalizerFactory, TextSentencizerFactory


class SynthesisContext:
    def __init__(
        self,
        text: str,
        model_info: ModelInfo,
        voice: Voice,
        text_format: TextFormat,
        language: str | None = None,
    ):
        self.raw_text = text
        self.model_info = model_info
        self.voice = voice
        self.text_format = text_format
        self.language = language
        self.sentences: AsyncIterator[str] = self._init_source()

    async def _init_source(self) -> AsyncIterator[str]:
        yield self.raw_text


AudioStream = AsyncIterator[TtsResult]
NextCall = Callable[[], AudioStream]
MiddlewareType = Callable[[SynthesisContext, NextCall], AudioStream]


class ResolveLanguageMiddleware:
    """Fills in the request's Language from the Model Info when the client sent none.

    Only a Model Info declaring exactly one Language and not auto-detecting can supply
    one. Anything else is left alone for the Hub to reject, since guessing a
    Language the Model Info does not declare would synthesize speech in the wrong one.
    """

    async def invoke(self, ctx: SynthesisContext, next_call: NextCall):
        if (
            ctx.language is None
            and len(ctx.model_info.languages) == 1
            and not ctx.model_info.language_auto_detected
        ):
            ctx.language = ctx.model_info.languages[0]
            logger.debug(
                "Resolved Language '{language}' from the sole declared Language of model '{model_id}'",
                language=ctx.language,
                model_id=ctx.model_info.id,
            )

        async for result in next_call():
            yield result


class SplitSentencesMiddleware:
    def __init__(self, max_sentence_chars: int, text_sentencizer_factory: TextSentencizerFactory):
        self._max_sentence_chars = max_sentence_chars
        self._text_sentencizer_factory = text_sentencizer_factory

    async def invoke(self, ctx: SynthesisContext, next_call: NextCall):
        text_sentencizer = self._text_sentencizer_factory.create(ctx.text_format, ctx.language)
        if text_sentencizer is None:
            raise RuntimeError(
                f"Text sentencizer not found for voice '{ctx.voice.id}' and '{ctx.language if ctx.language else 'None'}' language"
            )

        logger.debug(
            "Convert text into sentences using '{text_sentencizer}'",
            text_sentencizer=text_sentencizer.__class__.__name__,
        )

        sentences = ctx.sentences

        async def make_aiter() -> AsyncIterator[str]:
            async with contextlib.aclosing(sentences) as stream:
                async for sentence in stream:
                    for splitted_sentence in text_sentencizer.text_to_sentences(
                        sentence, self._max_sentence_chars
                    ):
                        yield splitted_sentence

        splitted_stream = make_aiter()
        ctx.sentences = splitted_stream

        async with contextlib.aclosing(splitted_stream):
            async for result in next_call():
                yield result


class FramingMiddleware:
    """Splits each Chunk into Frames of the configured duration.

    It is wired as the outermost audio post-processing, so middleware inside it see
    Chunks and the consumer sees Frames. Each Frame is a view over the Chunk's audio
    rather than a copy, so a Sentence costs one buffer however many Frames it is
    streamed in.
    """

    def __init__(self, frame_duration: float):
        self._frame_duration = frame_duration

    async def invoke(self, ctx: SynthesisContext, next_call: NextCall):
        async for chunk in next_call():
            for frame in self._frames(chunk):
                yield frame

    def _frames(self, chunk: TtsResult) -> Iterator[TtsResult]:
        """Split one Chunk into Frames of `frame_duration` milliseconds each."""
        duration_sec = self._frame_duration / 1000.0
        samples_per_frame = max(int(chunk.sample_rate * duration_sec), 1)
        total_samples = chunk.audio.shape[0]

        for i in range(0, total_samples, samples_per_frame):
            yield TtsResult(
                audio=chunk.audio[i : i + samples_per_frame],
                sample_rate=chunk.sample_rate,
                bytes_per_sample=chunk.bytes_per_sample,
                channels=chunk.channels,
            )


class NormalizeTextMiddleware:
    def __init__(
        self,
        timeout: float,
        max_concurrent_sentences: int,
        text_normalizer_factory: TextNormalizerFactory,
    ):
        self._timeout = timeout
        self._max_concurrent_sentences = max_concurrent_sentences
        self._text_normalizer_factory = text_normalizer_factory

    async def invoke(self, ctx: SynthesisContext, next_call: NextCall):
        if not ctx.language:
            async for result in next_call():
                yield result
            return

        text_normalizer = self._text_normalizer_factory.create(
            ctx.voice, ctx.text_format, ctx.language
        )
        if text_normalizer is None:
            async for result in next_call():
                yield result
            return

        logger.debug(
            "Normalize text using '{text_normalizer}'",
            text_normalizer=text_normalizer.__class__.__name__,
        )

        normalized_sentences = self._normalize_text(text_normalizer, ctx.sentences)
        ctx.sentences = normalized_sentences

        async with contextlib.aclosing(normalized_sentences):
            async for result in next_call():
                yield result

    async def _normalize_text(self, normalizer: TextNormalizer, sentences: AsyncIterator[str]):
        queue = asyncio.Queue(maxsize=self._max_concurrent_sentences)
        active_tasks = set()

        producer_task = asyncio.create_task(
            self._queue_sentences(
                sentences,
                normalizer,
                queue,
                active_tasks,
            )
        )

        active_tasks.add(producer_task)
        producer_task.add_done_callback(active_tasks.discard)

        try:
            while True:
                if queue.empty() and producer_task.done():
                    producer_task.result()
                    break

                future = await queue.get()
                if future is None:
                    queue.task_done()
                    break

                try:
                    yield await future
                finally:
                    queue.task_done()
        finally:
            for task in list(active_tasks):
                if not task.done():
                    task.cancel()

            if active_tasks:
                await asyncio.gather(*active_tasks, return_exceptions=True)

    async def _queue_sentences(
        self,
        sentences: AsyncIterator[str],
        normalizer: TextNormalizer,
        queue: asyncio.Queue,
        active_tasks: set,
    ):
        semaphore = asyncio.Semaphore(self._max_concurrent_sentences)
        loop = asyncio.get_running_loop()

        try:
            async with contextlib.aclosing(sentences) as sentences_stream:
                async for sentence in sentences_stream:
                    future = loop.create_future()

                    await queue.put(future)

                    logger.debug(
                        "Sentence queued for normalizing. Text: {sentence}", sentence=sentence
                    )

                    task = asyncio.create_task(
                        self._process_sentence(sentence, normalizer, semaphore, future)
                    )

                    active_tasks.add(task)
                    task.add_done_callback(active_tasks.discard)
        finally:
            if not asyncio.current_task().cancelled():
                try:
                    queue.put_nowait(None)
                except asyncio.QueueFull:
                    pass

    async def _process_sentence(
        self,
        sentence: str,
        normalizer: TextNormalizer,
        semaphore: asyncio.Semaphore,
        future: asyncio.Future,
    ) -> str:
        if future.done():
            return

        try:
            async with semaphore:
                if future.done():
                    return

                normalized_sentence = await asyncio.wait_for(
                    normalizer.normalize_text(sentence),
                    timeout=self._timeout,
                )

                if not future.done():
                    future.set_result(normalized_sentence)
        except (TimeoutError, asyncio.CancelledError):
            if not future.done():
                future.cancel()
        except Exception as e:
            if not future.done():
                future.set_exception(e)
