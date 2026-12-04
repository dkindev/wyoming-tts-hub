import asyncio
import contextlib
from collections.abc import AsyncIterator, Callable

from loguru import logger

from src.tts.data_storage import DataStorage
from src.tts.engine import TtsEngine
from src.tts.engine_cache import ExponentialDecayCache
from src.tts.engine_factory import TtsEngineFactory
from src.tts.models import BackendType, ModelInfo, TextFormat, TtsResult, Voice

# Torch device namespaces whose accelerator cache is released after teardown.
CACHE_CLEARABLE_DEVICES = frozenset({"cuda", "mps", "xpu"})

# How often the background worker drains engines that are no longer in use.
CLEANER_INTERVAL_SECONDS = 3.0


class CachedTtsEngine:
    """Bundles a loaded engine with its concurrency control and Model Info identity.

    The identity is recorded at build time so it outlives teardown, which detaches
    the engine itself.
    """

    def __init__(self, engine: TtsEngine, max_concurrency: int = 1) -> None:
        # Recorded at build time: teardown detaches the engine, but the cached entry
        # must still know which Model Info it belongs to when its last ref is released.
        self.model_id = engine.model_info.id
        self.engine: TtsEngine | None = engine
        self.max_concurrency = max_concurrency
        self.semaphore = asyncio.Semaphore(max_concurrency)
        self.ref_count: int = 0
        self.is_evicted: bool = False

    async def acquire_all(self, timeout: float = 10.0) -> bool:
        """Waits for all active synthesis tasks to finish by acquiring all semaphore slots."""
        acquired = 0
        try:
            async with asyncio.timeout(timeout):
                for _ in range(self.max_concurrency):
                    await self.semaphore.acquire()
                    acquired += 1
            acquired = 0
            return True
        except TimeoutError:
            return False
        finally:
            for _ in range(acquired):
                self.semaphore.release()


class TtsEngineContext:
    def __init__(
        self,
        cached_engine: CachedTtsEngine,
        inference_timeout: float,
        release_engine_ref: Callable[[CachedTtsEngine], None],
    ):
        self._cached_engine = cached_engine
        self._inference_timeout = inference_timeout
        self._release_engine_ref = release_engine_ref
        self._ref_held = True

    async def __aenter__(self) -> TtsEngine:
        if not self._ref_held:
            raise RuntimeError("TtsEngineContext cannot be entered more than once")

        return ImmutableSharedTtsEngine(
            inference_timeout=self._inference_timeout, cached_engine=self._cached_engine
        )

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        self._release_ref_once()

    def _release_ref_once(self) -> None:
        if self._ref_held:
            self._ref_held = False
            self._release_engine_ref(self._cached_engine)

    def __del__(self) -> None:
        if getattr(self, "_ref_held", False):
            self._release_ref_once()


class ImmutableSharedTtsEngine(TtsEngine):
    def __init__(
        self,
        inference_timeout: float,
        cached_engine: CachedTtsEngine,
    ):
        super().__init__(cached_engine.engine.model_info)

        self._inference_timeout = inference_timeout
        self._cached = cached_engine

    async def warmup(self, voices: list[Voice] | None = None) -> None:
        raise RuntimeError("Manual warmup is forbidden.")

    async def close(self) -> None:
        raise RuntimeError("Manual close is forbidden.")

    async def synthesize_pcm(
        self, text: str, voice: Voice, text_format: TextFormat, language: str | None = None
    ) -> AsyncIterator[TtsResult]:
        async with self._cached.semaphore:
            engine_generator = self._cached.engine.synthesize_pcm(
                text=text, voice=voice, text_format=text_format, language=language
            ).__aiter__()

            async with contextlib.aclosing(engine_generator) as iterator:
                while True:
                    try:
                        chunk = await asyncio.wait_for(
                            iterator.__anext__(), timeout=self._inference_timeout
                        )
                        yield chunk
                    except StopAsyncIteration:
                        break
                    except TimeoutError:
                        logger.error(
                            f"[Timeout] Chunk timeout exceeded ({self._inference_timeout}с) "
                            f"for model '{voice.model_id}'"
                        )
                        raise

    async def _warmup(self, voices: list[Voice] | None = None) -> bool:
        raise NotImplementedError()

    def _synthesize_pcm(
        self,
        text: str,
        voice: Voice,
        text_format: TextFormat,
        language: str | None = None,
    ) -> AsyncIterator[TtsResult]:
        raise NotImplementedError()


class TtsEngineManager:
    def __init__(
        self,
        engine_factory: TtsEngineFactory,
        data_storage: DataStorage,
        cache_half_life_seconds: float = 60,
        cache_capacity: int = 2,
        inference_timeout: float = 10,
        max_concurrent_sentences_per_model: int = 2,
        max_concurrent_warmups: int = 1,
        max_voice_prompts: int = 8,
        shutdown_timeout: float = 10,
        cleaner_interval_seconds: float = CLEANER_INTERVAL_SECONDS,
    ):
        self._closed = False
        self._shutdown_timeout = shutdown_timeout
        self._cleaner_interval_seconds = cleaner_interval_seconds
        self._cache_capacity = cache_capacity
        self._inference_timeout = inference_timeout
        self._max_concurrent_sentences_per_model = max_concurrent_sentences_per_model
        self._max_voice_prompts = max_voice_prompts
        self._engine_factory = engine_factory
        self._data_storage = data_storage
        self._cache = ExponentialDecayCache[str, CachedTtsEngine](
            capacity=cache_capacity,
            half_life_seconds=cache_half_life_seconds,
            on_evict=self._handle_cache_eviction,
        )
        self._warmup_semaphore = asyncio.Semaphore(max_concurrent_warmups)
        self._pending_warmups: dict[str, asyncio.Task[CachedTtsEngine]] = {}
        self._pending_eviction: dict[str, CachedTtsEngine] = {}
        self._dead_pool: dict[str, CachedTtsEngine] = {}
        self._cleaner_task = asyncio.create_task(self._cleaner_worker())
        self._active_cleanup_tasks: set[asyncio.Task[None]] = set()

    async def warmup(self):
        if self._closed:
            raise RuntimeError("Engine manager is closed")

        if len(self._cache) > 0:
            logger.debug("Warmup skipped: models are already in the cache.")
            return

        logger.info("Warming up...")

        models_for_warmup = self._get_models_for_warmup()
        logger.debug("Models to warm up: {count}", count=len(models_for_warmup))

        voices_for_warmup = self._get_voices_for_warmup()

        for model_info in models_for_warmup:
            if self._closed:
                raise RuntimeError("Engine manager is closed")

            model_id = model_info.id
            if self._cache.get(model_id) is not None:
                continue

            task = self._pending_warmups.get(model_id)
            if task is None:
                task = asyncio.create_task(
                    self._warmup_and_cache(model_id, model_info, voices_for_warmup)
                )
                self._pending_warmups[model_id] = task

            try:
                await asyncio.shield(task)
            except Exception:
                if self._closed:
                    raise
                logger.exception(
                    "Failed to warm up model '{model_id}'. Skipping.",
                    model_id=model_id,
                )

        logger.info(f"Warmup completed. Loaded {len(self._cache)} models.")

    async def get_context(self, model_id: str) -> TtsEngineContext:
        if self._closed:
            raise RuntimeError("Engine manager is closed")

        cached = self._cache.get(model_id)
        if cached is not None:
            self._acquire_engine_ref(cached)
            return self._create_engine_context(cached)

        cached = self._try_resurrect_engine(model_id)
        if cached is not None:
            return self._create_engine_context(cached)

        logger.debug("Model '{name}' not found in cache. Warming up...", name=model_id)

        task = self._pending_warmups.get(model_id)
        if task is None:
            task = asyncio.create_task(self._warmup_and_cache(model_id))
            self._pending_warmups[model_id] = task

        cached = await asyncio.shield(task)

        if self._closed:
            raise RuntimeError("Engine manager is closed")

        self._acquire_engine_ref(cached)
        return self._create_engine_context(cached)

    def _get_models_for_warmup(self) -> list[ModelInfo]:
        models = self._data_storage.get_model_infos()
        flagged = [model_info for model_info in models if model_info.warmup]
        to_warm = flagged[: self._cache_capacity]
        left_cold = flagged[self._cache_capacity :]

        if left_cold:
            logger.warning(
                "Skipping warm-up for {count} model(s) beyond the model cache capacity "
                "({capacity}): {model_ids}",
                count=len(left_cold),
                capacity=self._cache_capacity,
                model_ids=", ".join(model_info.id for model_info in left_cold),
            )

        return to_warm

    def _get_voices_for_warmup(self) -> list[Voice]:
        # A Voice with no Reference Audio has no Voice Prompt to build, so its
        # warm-up flag cannot be honoured. Report every such Voice once and leave
        # it out of the set handed to the engines.
        warmup_voices: list[Voice] = []
        without_reference: list[Voice] = []
        for voice in self._data_storage.get_voices():
            if not voice.warmup:
                continue
            if (voice.ref_audio or "").strip():
                warmup_voices.append(voice)
            else:
                without_reference.append(voice)

        if without_reference:
            logger.warning(
                "Skipping warm-up for Voice(s) with no Reference Audio, so no Voice "
                "Prompt can be built: {voice_ids}",
                voice_ids=", ".join(voice.id for voice in without_reference),
            )

        return warmup_voices

    async def _warmup_and_cache(
        self,
        model_id: str,
        model_info: ModelInfo | None = None,
        warmup_voices: list[Voice] | None = None,
    ) -> CachedTtsEngine:
        try:
            if self._closed:
                raise RuntimeError("Engine manager is closed")

            async with self._warmup_semaphore:
                if self._closed:
                    raise RuntimeError("Engine manager was closed while waiting in warmup queue")

                if model_info is None:
                    model_info = self._data_storage.get_model_info(model_id)
                    if not model_info:
                        raise RuntimeError(f"Model '{model_id}' not found")

                cached = await self._warmup_engine(model_info, warmup_voices)

                if self._closed:
                    cached.is_evicted = True
                    self._dead_pool[model_info.id] = cached
                    raise RuntimeError("ModelManager was closed during model warmup")

                self._cache.put(model_info.id, cached)
                return cached
        finally:
            self._pending_warmups.pop(model_id, None)

    def _create_engine_context(self, cached_engine: CachedTtsEngine):
        return TtsEngineContext(
            cached_engine=cached_engine,
            inference_timeout=self._inference_timeout,
            release_engine_ref=self._release_engine_ref,
        )

    def _try_resurrect_engine(self, model_id: str) -> CachedTtsEngine | None:
        cached = self._pending_eviction.pop(model_id, None)
        if cached is None:
            cached = self._dead_pool.pop(model_id, None)

        if cached is None:
            return None

        cached.is_evicted = False
        # IMPORTANT: We increment `ref_count` first, so that regardless of how `self._cache.put()` behaves—even
        # if the item is immediately evicted again—it ends up in `_pending_eviction` rather than `_dead_pool`!
        self._acquire_engine_ref(cached)
        self._cache.put(model_id, cached)

        logger.debug("Resurrected model '{model_id}' back to active cache", model_id=model_id)
        return cached

    async def _warmup_engine(
        self, model_info: ModelInfo, warmup_voices: list[Voice] | None = None
    ) -> CachedTtsEngine:
        engine = self._engine_factory.create(model_info)
        # Prompt-cache capacity caps each model's Voices: a model's own flagged voices
        # must not be displaced by another model's filling the slice.
        flagged_voices = [voice for voice in warmup_voices or [] if voice.model_id == model_info.id]
        model_voices = flagged_voices[: self._max_voice_prompts]
        skipped = flagged_voices[self._max_voice_prompts :]
        if skipped:
            logger.warning(
                "Skipping {count} warm-up voice(s) for model '{model_id}' beyond the Voice "
                "Prompt cache capacity ({capacity}): {voice_ids}",
                count=len(skipped),
                model_id=model_info.id,
                capacity=self._max_voice_prompts,
                voice_ids=", ".join(voice.id for voice in skipped),
            )
        await engine.warmup(voices=model_voices)

        return CachedTtsEngine(
            engine=engine,
            max_concurrency=self._max_concurrent_sentences_per_model,
        )

    def _handle_cache_eviction(self, model_id: str, cached_engine: CachedTtsEngine) -> None:
        cached_engine.is_evicted = True

        if cached_engine.ref_count > 0:
            self._pending_eviction[model_id] = cached_engine
            logger.warning(
                "Deletion of model '{model}' postponed: it is being used by {task_count} tasks.",
                model=model_id,
                task_count=cached_engine.ref_count,
            )
        else:
            self._dead_pool[model_id] = cached_engine

    def _acquire_engine_ref(self, cached_engine: CachedTtsEngine) -> None:
        cached_engine.ref_count += 1

    def _release_engine_ref(self, cached_engine: CachedTtsEngine) -> None:
        cached_engine.ref_count = max(0, cached_engine.ref_count - 1)

        if cached_engine.ref_count == 0 and cached_engine.is_evicted:
            model_id = cached_engine.model_id
            # Remove from _pending_eviction only if that specific instance is present there.
            if self._pending_eviction.get(model_id) is cached_engine:
                del self._pending_eviction[model_id]
                self._dead_pool[model_id] = cached_engine

    async def _cleaner_worker(self):
        while True:
            try:
                await asyncio.sleep(self._cleaner_interval_seconds)

                if self._closed:
                    break

                if self._dead_pool:
                    batch = list(self._dead_pool.items())
                    self._dead_pool.clear()

                    await self._run_protected_cleanup(batch)
            except asyncio.CancelledError:
                logger.debug("Cleanup background worker has been stopped")
                raise
            except Exception:
                logger.exception("Error was occured when clearing the models resources")

    async def _run_protected_cleanup(
        self,
        batch: list[tuple[str, CachedTtsEngine]],
        drain_timeout: float | None = None,
    ) -> None:
        task = asyncio.create_task(self._clear_engines(batch, drain_timeout))
        self._active_cleanup_tasks.add(task)
        task.add_done_callback(self._active_cleanup_tasks.discard)

        await asyncio.shield(task)

    async def _clear_engines(
        self,
        engines_to_destroy: list[tuple[str, CachedTtsEngine]],
        drain_timeout: float | None = None,
    ):
        batch_count = len(engines_to_destroy)
        if not batch_count:
            return

        logger.debug("Freeing up models resources. Models count: {count}", count=batch_count)

        results = await asyncio.gather(
            *(
                self._dispose_single_engine(model_id, cached, drain_timeout)
                for model_id, cached in engines_to_destroy
            )
        )
        engines_to_destroy.clear()

        devices_to_clear = {device for device in results if device is not None}
        if devices_to_clear:
            await asyncio.to_thread(self._cleanup_memory, devices_to_clear)

        logger.info("{count} model(s) has been successfully deleted", count=batch_count)

    async def _dispose_single_engine(
        self,
        model_id: str,
        cached: CachedTtsEngine,
        drain_timeout: float | None = None,
    ) -> str | None:
        if drain_timeout is not None:
            if not await cached.acquire_all(drain_timeout):
                logger.warning(
                    "Timeout ({timeout}s) draining engine '{model}'. Forcing close.",
                    timeout=drain_timeout,
                    model=model_id,
                )

        engine = getattr(cached, "engine", None)
        if engine is None:
            return None
        del cached.engine

        device_to_clear = None
        if engine.model_info.backend_type == BackendType.TORCH and hasattr(engine, "device"):
            device_to_clear = engine.device.type

        await self._safe_close_engine(engine, model_id)
        del engine
        return device_to_clear

    async def _safe_close_engine(self, engine: TtsEngine, model_id: str) -> None:
        try:
            await engine.close()
        except Exception:
            logger.exception(
                "Error occurred when calling close() for engine with model '{model}'",
                model=model_id,
            )

    def _cleanup_memory(self, devices: set[str]) -> None:
        import gc

        gc.collect()

        clearable_devices = devices & CACHE_CLEARABLE_DEVICES
        if not clearable_devices:
            return

        import torch

        for device_type in clearable_devices:
            device_module = getattr(torch, device_type, None)
            if device_module and hasattr(device_module, "empty_cache"):
                device_module.empty_cache()

    async def close(self):
        if self._closed:
            return

        self._closed = True
        cleaner_task = self._cleaner_task

        try:
            await self._cancel_cleaner_task(cleaner_task)
        finally:
            pending_warmup_tasks = list(self._pending_warmups.values())
            self._pending_warmups.clear()

            if pending_warmup_tasks:
                logger.debug(
                    "Waiting for {count} pending warmup task(s) to finish before shutdown...",
                    count=len(pending_warmup_tasks),
                )
                await asyncio.shield(asyncio.gather(*pending_warmup_tasks, return_exceptions=True))

            self._cache.clear()

            final_batch = self._collect_remaining_engines()
            if final_batch:
                await self._run_protected_cleanup(final_batch, self._shutdown_timeout)

            if self._active_cleanup_tasks:
                await asyncio.shield(
                    asyncio.gather(*self._active_cleanup_tasks, return_exceptions=True)
                )

        logger.info("Engine manager successfully closed, all resources cleared")

    async def _cancel_cleaner_task(self, task: asyncio.Task | None) -> None:
        if not task or task.done():
            return

        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            current_task = asyncio.current_task()
            # If the `close()` coroutine itself is cancelled—rather than just a child task—we propagate the error upward.
            if current_task and current_task.cancelling() > 0:
                logger.warning(
                    "Manager's graceful shutdown process was interrupted by an external cancellation"
                )
                raise

    def _collect_remaining_engines(self) -> list[tuple[str, CachedTtsEngine]]:
        final_batch: list[tuple[str, CachedTtsEngine]] = []

        if self._dead_pool:
            final_batch.extend(self._dead_pool.items())
            self._dead_pool.clear()

        if self._pending_eviction:
            final_batch.extend(self._pending_eviction.items())
            self._pending_eviction.clear()

        return final_batch
