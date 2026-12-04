import asyncio

import numpy as np

from src.tts.models import TextFormat
from tests.helpers import FakeTtsEngine, make_model_info, make_voice, sample_index_audio

MODEL_ID = "v5_6_ru"


def make_engine(**kwargs):
    """Return a FakeTtsEngine for one Model Info, with a Voice that points at it."""
    voice = make_voice(voice_id=f"ru_RU-{MODEL_ID}-aidar", name="aidar", model=MODEL_ID)
    engine = FakeTtsEngine(make_model_info(id=MODEL_ID), **kwargs)
    return engine, voice


async def synthesize(engine, voice):
    """Synthesize one sentence through `engine` and return the yielded Chunks."""
    return [chunk async for chunk in engine.synthesize_pcm("Привет", voice, TextFormat.TEXT)]


class TestWarmupProtocol:
    """The warm-up protocol carries the Voices a caller wants pre-built."""

    async def test_synthesizing_a_cold_engine_warms_it_with_the_requested_voice(self):
        """The first synthesis of a cold TTS Engine warms it for that Voice's Prompt."""
        engine, voice = make_engine()

        await synthesize(engine, voice)

        assert engine.warmup_count == 1
        assert engine.warmup_voices == [[voice]]

    async def test_a_second_warmup_with_voices_does_not_load_the_model_again(self):
        """Warm-up stays idempotent: a loaded TTS Engine is not loaded twice."""
        engine, voice = make_engine()

        await engine.warmup()
        await engine.warmup([voice])

        assert engine.warmup_count == 2
        assert engine.load_count == 1


class ResourceHoldingEngine(FakeTtsEngine):
    """A TTS Engine holding both a synchronous resource and a connection-owning client.

    Its inherited `close` is the only teardown path; the test observes what that path
    released through the state left behind, and counts invocations of the cleanup hook
    through `cleanup_count`.
    """

    def __init__(self, model_info):
        super().__init__(model_info)
        self.resource: object | None = object()
        self.client: object | None = object()
        self.cleanup_count = 0

    async def _cleanup(self) -> None:
        self.cleanup_count += 1
        self.resource = None
        self.client = None
        await super()._cleanup()

    async def _warmup(self, voices=None) -> bool:
        loaded = await super()._warmup(voices)
        self.resource = object()
        self.client = object()
        return loaded


class BlockingWarmupEngine(FakeTtsEngine):
    """A TTS Engine whose warm-up blocks, so teardown ordering can be observed."""

    def __init__(self, model_info):
        super().__init__(model_info)
        self.warmup_started = asyncio.Event()
        self.release_warmup = asyncio.Event()
        self.order: list[str] = []

    async def _warmup(self, voices=None) -> bool:
        self.warmup_started.set()
        await self.release_warmup.wait()
        self.order.append("warmup")
        return True

    async def _cleanup(self) -> None:
        self.order.append("teardown")
        await super()._cleanup()


class TestTeardown:
    """Closing a TTS Engine leaves it cold and ready to warm again."""

    async def test_teardown_waits_for_a_warmup_in_progress(self):
        """Warm-up and teardown share one lock, so teardown cannot cut a load short."""
        engine = BlockingWarmupEngine(make_model_info(id=MODEL_ID))

        warmup = asyncio.create_task(engine.warmup())
        await engine.warmup_started.wait()
        close = asyncio.create_task(engine.close())
        await asyncio.sleep(0)
        engine.release_warmup.set()
        await asyncio.gather(warmup, close)

        assert engine.order == ["warmup", "teardown"]

    async def test_closing_releases_both_the_resources_and_the_client(self):
        """One unified cleanup hook frees both kinds of state an Engine can hold."""
        engine = ResourceHoldingEngine(make_model_info(id=MODEL_ID))

        await engine.close()

        assert engine.resource is None
        assert engine.client is None

    async def test_closing_a_warmed_engine_twice_invokes_cleanup_once(self):
        """A second close on an already-closed TTS Engine does not run cleanup again."""
        engine = ResourceHoldingEngine(make_model_info(id=MODEL_ID))

        await engine.warmup()
        await engine.close()
        await engine.close()

        assert engine.cleanup_count == 1

    async def test_a_closed_engine_warms_again_on_its_next_use(self):
        """Teardown does not leave a stale loaded state behind for later requests."""
        engine, voice = make_engine()
        other_voice = make_voice(voice_id=f"ru_RU-{MODEL_ID}-other", name="other", model=MODEL_ID)

        await synthesize(engine, voice)
        await engine.close()
        await synthesize(engine, other_voice)

        assert engine.warmup_voices[-1] == [other_voice]
        assert len(engine.emitted_audio) == 2


class TestContiguousAudio:
    """Audio a TTS Engine yields is addressable as raw bytes, whatever layout it synthesized."""

    async def test_audio_is_c_contiguous(self):
        """Audio the TTS Engine synthesized with gaps between samples reaches the caller contiguous."""
        engine, voice = make_engine(strided_audio=True)

        chunks = await synthesize(engine, voice)

        assert len(chunks) == 1
        assert chunks[0].audio.flags["C_CONTIGUOUS"]

    async def test_audio_samples_are_the_ones_synthesized(self):
        """Making the audio contiguous leaves every sample, and the Sample Rate, as synthesized."""
        engine, voice = make_engine(strided_audio=True)

        chunks = await synthesize(engine, voice)

        assert chunks[0].sample_rate == engine.sample_rate
        assert chunks[0].bytes_per_sample == 2
        assert chunks[0].channels == 1
        assert np.array_equal(
            chunks[0].audio, sample_index_audio(engine.samples_per_sentence, engine.sample_dtype)
        )
