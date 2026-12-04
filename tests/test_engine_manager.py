import asyncio
import unittest.mock

import pytest

from src.tts.engine_manager import TtsEngineManager
from src.tts.models import BackendType, TextFormat, Voice
from tests.helpers import (
    FakeDataStorage,
    FakeEngineFactory,
    FakeTtsEngine,
    make_model_info,
    make_voice,
)

MODEL_ID = "v5_6_ru"
VOICE_ID = "v5_6_ru-aidar"

# A cleaner cadence short enough for a test to see a pass promptly.
FAST_CLEANER_INTERVAL_SECONDS = 0.01
# A test waiting for the background cleaner must allow more than one poll.
CLEANER_TIMEOUT_SECONDS = 2.0
# A cadence long enough that the cleaner cannot reap an engine during a test.
HOLD_CLEANER_INTERVAL_SECONDS = 3600.0


async def wait_until(predicate, timeout=CLEANER_TIMEOUT_SECONDS, interval=0.01):
    """Await `predicate()` becoming true, polling until `timeout` elapses."""
    deadline = asyncio.get_running_loop().time() + timeout

    while asyncio.get_running_loop().time() < deadline:
        if predicate():
            return True
        await asyncio.sleep(interval)

    return predicate()


def make_manager(
    *,
    models=(),
    voices=(),
    engines=None,
    cache_capacity=2,
    max_concurrent_sentences_per_model=1,
    max_voice_prompts=8,
    half_life_seconds=600.0,
    inference_timeout=5.0,
    cleaner_interval_seconds=None,
):
    """Return a manager wired to fakes, plus the factory and storage behind it."""
    models = list(models) or [make_model_info(id=MODEL_ID, warmup=False)]
    factory = FakeEngineFactory(engines=engines)
    storage = FakeDataStorage(models=models, voices=list(voices))
    cadence = (
        {}
        if cleaner_interval_seconds is None
        else {"cleaner_interval_seconds": cleaner_interval_seconds}
    )

    manager = TtsEngineManager(
        cache_half_life_seconds=half_life_seconds,
        cache_capacity=cache_capacity,
        inference_timeout=inference_timeout,
        max_concurrent_sentences_per_model=max_concurrent_sentences_per_model,
        max_voice_prompts=max_voice_prompts,
        **cadence,
        engine_factory=factory,
        data_storage=storage,
    )
    return manager, factory, storage


def make_engine(model_id=MODEL_ID, **kwargs):
    """Return a FakeTtsEngine for `model_id`, with the default Voice pointing at it."""
    return FakeTtsEngine(make_model_info(id=model_id), **kwargs)


def make_voice_for(model_id=MODEL_ID):
    return make_voice(voice_id=VOICE_ID, name="aidar", model=model_id)


async def synthesize_via(manager, model_id=MODEL_ID, text="hello"):
    """Run one synthesis through `manager` for `model_id`, consuming all chunks."""
    voice = make_voice_for(model_id)
    async with await manager.get_context(model_id) as engine:
        return await _drain(engine.synthesize_pcm(text, voice, TextFormat.TEXT))


class TestWarmup:
    async def test_warmup_uses_the_backend_each_model_declares(self):
        """Warming hands each Model Info to the factory with its own backend."""
        torch_model = make_model_info(id="torch_model", warmup=True)
        openai_model = make_model_info(
            id="openai_model", warmup=True, backend_type=BackendType.OPENAI
        )
        manager, factory, _ = make_manager(
            models=[torch_model, openai_model],
            engines={
                "torch_model": make_engine("torch_model"),
                "openai_model": make_engine("openai_model"),
            },
        )

        await manager.warmup()
        await manager.close()

        assert factory.requested_backends == [BackendType.TORCH, BackendType.OPENAI]

    async def test_warmup_loads_only_models_flagged_for_warmup(self):
        """Only Model Infos flagged `warmup` are loaded at startup."""
        eager = make_model_info(id="eager", warmup=True)
        lazy = make_model_info(id="lazy", warmup=False)
        eager_engine = make_engine("eager")
        lazy_engine = make_engine("lazy")
        manager, factory, _ = make_manager(
            models=[eager, lazy],
            engines={"eager": eager_engine, "lazy": lazy_engine},
        )

        await manager.warmup()
        await manager.close()

        assert eager_engine.warmup_count == 1
        assert lazy_engine.warmup_count == 0

    async def test_model_info_failing_warmup_is_skipped_and_others_still_load(self):
        """A Model Info whose engine raises during warmup is skipped; the rest still load."""
        broken = make_model_info(id="broken", warmup=True)
        healthy = make_model_info(id="healthy", warmup=True)
        healthy_engine = make_engine("healthy")
        manager, _, _ = make_manager(
            models=[broken, healthy],
            engines={
                "broken": make_engine("broken", warmup_error=RuntimeError("no such model")),
                "healthy": healthy_engine,
            },
        )

        await manager.warmup()
        await manager.close()

        assert healthy_engine.warmup_count == 1

    async def test_warmup_passes_flagged_voices_of_their_own_model_to_engine_warmup(self):
        """Each warmed engine receives its own warm-up-flagged Voices, and only those."""
        eager = make_model_info(id="eager", warmup=True)
        other = make_model_info(id="other", warmup=True)
        eager_engine = make_engine("eager")
        other_engine = make_engine("other")
        voices = [
            make_voice(
                voice_id="eager-anna",
                name="anna",
                model="eager",
                ref_audio="anna.wav",
                warmup=True,
            ),
            make_voice(voice_id="eager-not-flagged", name="not_flagged", model="eager"),
            make_voice(
                voice_id="other-boris",
                name="boris",
                model="other",
                ref_audio="boris.wav",
                warmup=True,
            ),
        ]
        manager, _, _ = make_manager(
            models=[eager, other],
            engines={"eager": eager_engine, "other": other_engine},
            voices=voices,
        )

        await manager.warmup()
        await manager.close()

        assert [voice.id for voice in eager_engine.warmup_voices[0]] == ["eager-anna"]
        assert [voice.id for voice in other_engine.warmup_voices[0]] == ["other-boris"]

    async def test_warmup_reports_models_left_cold_by_the_model_cache_capacity(self):
        """Warmed Models beyond the cache capacity are named; the server still boots."""
        engines = {model_id: make_engine(model_id) for model_id in ("first", "second", "third")}
        manager, _, _ = make_manager(
            models=[make_model_info(id=model_id, warmup=True) for model_id in engines],
            engines=engines,
            cache_capacity=1,
        )

        with unittest.mock.patch("src.tts.engine_manager.logger.warning") as warning:
            await manager.warmup()
        await manager.close()

        warning.assert_called_once()
        assert "second" in str(warning.call_args)
        assert "third" in str(warning.call_args)
        assert [engine.warmup_count for engine in engines.values()] == [1, 0, 0]

    async def test_warmup_voice_without_reference_audio_is_reported_and_skipped(self):
        """A flagged Voice with no Reference Audio has no Voice Prompt to build."""
        no_reference = Voice(
            id="eager-noref",
            name="noref",
            speaker="noref",
            model_id="eager",
            warmup=True,
        )
        engine = make_engine("eager")
        manager, _, _ = make_manager(
            models=[make_model_info(id="eager", warmup=True)],
            engines={"eager": engine},
            voices=[no_reference],
        )

        with unittest.mock.patch("src.tts.engine_manager.logger.warning") as warning:
            await manager.warmup()
        await manager.close()

        warning.assert_called_once()
        assert "eager-noref" in str(warning.call_args)
        assert engine.warmup_voices == [[]]

    async def test_warmup_slices_voices_to_prompt_cache_capacity(self):
        """No more than `max_voice_prompts` Voices are passed for a model."""
        engine = make_engine()
        voices = [
            make_voice(
                voice_id=f"eager-voice-{i}",
                name=f"voice_{i}",
                model="eager",
                ref_audio=f"voice_{i}.wav",
                warmup=True,
            )
            for i in range(3)
        ]
        manager, _, _ = make_manager(
            models=[make_model_info(id="eager", warmup=True)],
            engines={"eager": engine},
            voices=voices,
            max_voice_prompts=2,
        )

        await manager.warmup()
        await manager.close()

        assert [voice.id for voice in engine.warmup_voices[0]] == [
            "eager-voice-0",
            "eager-voice-1",
        ]

    async def test_warmup_reports_voices_skipped_by_the_prompt_cache_capacity(self):
        """Excess warm-up Voices for one Model are reported once, with the skip count."""
        engine = make_engine("eager")
        voices = [
            make_voice(
                voice_id=f"eager-v{i}",
                name=f"v{i}",
                model="eager",
                ref_audio=f"v{i}.wav",
                warmup=True,
            )
            for i in range(3)
        ]
        manager, _, _ = make_manager(
            models=[make_model_info(id="eager", warmup=True)],
            engines={"eager": engine},
            voices=voices,
            max_voice_prompts=1,
        )

        with unittest.mock.patch("src.tts.engine_manager.logger.warning") as warning:
            await manager.warmup()
        await manager.close()

        warning.assert_called_once()
        assert "eager" in str(warning.call_args)
        assert "2" in str(warning.call_args)
        assert [voice.id for voice in engine.warmup_voices[0]] == ["eager-v0"]

    async def test_warmup_slices_voices_per_model_to_prompt_cache_capacity(self):
        """The prompt-cache capacity limits each model's Voices, not all models' pooled."""
        # "second" comes before "first" in the warm-up order, so a pooled slice
        # would hand "second" nothing and starve its engine.
        second = make_model_info(id="second", warmup=True)
        first = make_model_info(id="first", warmup=True)
        second_engine = make_engine("second")
        first_engine = make_engine("first")
        voices = [
            make_voice(
                voice_id=f"second-voice-{i}",
                name=f"s_{i}",
                model="second",
                ref_audio=f"s_{i}.wav",
                warmup=True,
            )
            for i in range(2)
        ] + [
            make_voice(
                voice_id=f"first-voice-{i}",
                name=f"f_{i}",
                model="first",
                ref_audio=f"f_{i}.wav",
                warmup=True,
            )
            for i in range(2)
        ]
        manager, _, _ = make_manager(
            models=[second, first],
            engines={"second": second_engine, "first": first_engine},
            voices=voices,
            max_voice_prompts=1,
        )

        await manager.warmup()
        await manager.close()

        assert [voice.id for voice in second_engine.warmup_voices[0]] == ["second-voice-0"]
        assert [voice.id for voice in first_engine.warmup_voices[0]] == ["first-voice-0"]

    async def test_warmup_sends_no_voices_when_none_are_flagged(self):
        """A warmed engine with no warm-up-flagged Voices gets none."""
        engine = make_engine()
        manager, _, _ = make_manager(
            models=[make_model_info(id=MODEL_ID, warmup=True)],
            engines={MODEL_ID: engine},
            voices=[make_voice_for(MODEL_ID)],
        )

        await manager.warmup()
        await manager.close()

        assert engine.warmup_voices == [[]]

    async def test_warmup_engine_raising_on_voices_is_skipped_and_others_still_load(self):
        """A warmed engine whose Voice Prompt builds fail does not stop the rest."""
        broken = make_model_info(id="broken", warmup=True)
        healthy = make_model_info(id="healthy", warmup=True)
        healthy_engine = make_engine("healthy")
        voices = [
            make_voice(
                voice_id="broken-anna",
                name="anna",
                model="broken",
                ref_audio="anna.wav",
                warmup=True,
            ),
        ]
        manager, _, _ = make_manager(
            models=[broken, healthy],
            engines={
                "broken": make_engine("broken", warmup_error=RuntimeError("bad voice")),
                "healthy": healthy_engine,
            },
            voices=voices,
        )

        await manager.warmup()
        await manager.close()

        assert healthy_engine.warmup_count == 1

    async def test_warmup_reports_no_contradiction_for_a_consistent_configuration(self):
        """Warmed Models and Voices within both caches need no warning."""
        engine = make_engine("eager")
        manager, _, _ = make_manager(
            models=[make_model_info(id="eager", warmup=True)],
            engines={"eager": engine},
            voices=[
                make_voice(
                    voice_id="eager-anna",
                    name="anna",
                    model="eager",
                    ref_audio="anna.wav",
                    warmup=True,
                )
            ],
            cache_capacity=2,
            max_voice_prompts=2,
        )

        with unittest.mock.patch("src.tts.engine_manager.logger.warning") as warning:
            await manager.warmup()
        await manager.close()

        warning.assert_not_called()
        assert [voice.id for voice in engine.warmup_voices[0]] == ["eager-anna"]

    async def test_warmup_does_nothing_when_models_already_loaded(self):
        """Warmup is a no-op once the manager holds engines."""
        engine = make_engine()
        manager, _, _ = make_manager(
            models=[make_model_info(id=MODEL_ID, warmup=True)], engines={MODEL_ID: engine}
        )

        await manager.warmup()
        await manager.warmup()
        await manager.close()

        assert engine.warmup_count == 1


class TestOnDemandLoading:
    async def test_on_demand_loading_uses_the_models_declared_backend(self):
        """A cold model is built through the factory with the backend it declares."""
        manager, factory, _ = make_manager(
            models=[make_model_info(id=MODEL_ID, backend_type=BackendType.OPENAI)],
            engines={MODEL_ID: make_engine()},
        )

        await synthesize_via(manager)
        await manager.close()

        assert factory.requested_backends == [BackendType.OPENAI]

    async def test_first_request_loads_engine_and_second_reuses_it(self):
        """A Model Info's engine loads once on first use; later requests reuse it."""
        engine = make_engine()
        manager, factory, _ = make_manager(engines={MODEL_ID: engine})

        first = await synthesize_via(manager)
        second = await synthesize_via(manager)
        await manager.close()

        assert engine.warmup_count == 1
        assert factory.requested_model_ids == [MODEL_ID]
        assert len(first) > 0
        assert len(second) > 0

    async def test_request_for_unknown_model_raises(self):
        """Asking for a model the storage does not know raises an error naming it."""
        manager, _, _ = make_manager()

        with pytest.raises(RuntimeError) as exc_info:
            await synthesize_via(manager, model_id="no_such_model")
        await manager.close()

        assert "no_such_model" in str(exc_info.value)


class TestConcurrency:
    async def test_no_more_than_the_configured_sentences_synthesize_at_once(self):
        """With the per-Model limit at two, a third sentence waits rather than proceeding."""
        release = asyncio.Event()
        engine = make_engine(hold=release)
        manager, _, _ = make_manager(
            engines={MODEL_ID: engine}, max_concurrent_sentences_per_model=2
        )

        started = [asyncio.create_task(synthesize_via(manager)) for _ in range(3)]

        # Let the first two acquire the semaphore and block inside synthesis.
        assert await wait_until(lambda: engine.active_syntheses == 2, timeout=5.0)
        assert engine.peak_syntheses == 2

        release.set()
        await asyncio.gather(*started)
        await manager.close()

        assert engine.peak_syntheses == 2


class TestEviction:
    async def test_evicted_engine_is_closed_exactly_once(self):
        """An engine evicted from the model cache closes once; shutdown does not close it again."""
        evicted = make_engine("evicted")
        kept = make_engine("kept")
        manager, _, _ = make_manager(
            models=[make_model_info(id="evicted"), make_model_info(id="kept")],
            engines={"evicted": evicted, "kept": kept},
            cache_capacity=1,
            cleaner_interval_seconds=FAST_CLEANER_INTERVAL_SECONDS,
        )

        await synthesize_via(manager, model_id="evicted")
        await synthesize_via(manager, model_id="kept")

        assert await wait_until(lambda: evicted.close_count == 1)
        await manager.close()

        assert evicted.close_count == 1

    async def test_least_recently_used_engine_is_the_one_evicted(self):
        """The recently-used engine survives eviction; the idle one is closed."""
        idle = make_engine("idle")
        recent = make_engine("recent")
        newcomer = make_engine("newcomer")
        manager, _, _ = make_manager(
            models=[
                make_model_info(id="idle"),
                make_model_info(id="recent"),
                make_model_info(id="newcomer"),
            ],
            engines={"idle": idle, "recent": recent, "newcomer": newcomer},
            cache_capacity=2,
            cleaner_interval_seconds=FAST_CLEANER_INTERVAL_SECONDS,
        )

        await synthesize_via(manager, model_id="idle")
        await synthesize_via(manager, model_id="recent")
        # Touch "idle" so "recent" becomes the least recently used.
        await synthesize_via(manager, model_id="idle")
        await synthesize_via(manager, model_id="newcomer")

        assert await wait_until(lambda: recent.close_count == 1)

        # Before shutdown, the cleaner has torn down only the least recently used engine.
        assert idle.close_count == 0
        assert recent.close_count == 1

        await manager.close()

        assert idle.close_count == 1

    async def test_engine_in_use_is_closed_only_after_its_request_completes(self):
        """An engine held by an in-flight request survives cleaner passes, then closes once."""
        release = asyncio.Event()
        held = make_engine("held", hold=release)
        other = make_engine("other")
        probe = make_engine("probe")
        manager, _, _ = make_manager(
            models=[
                make_model_info(id="held"),
                make_model_info(id="other"),
                make_model_info(id="probe"),
                make_model_info(id="second_probe"),
            ],
            engines={"held": held, "other": other, "probe": probe},
            cache_capacity=1,
            cleaner_interval_seconds=FAST_CLEANER_INTERVAL_SECONDS,
        )

        voice = make_voice_for("held")
        async with await manager.get_context("held") as shared:
            request = asyncio.create_task(
                _drain(shared.synthesize_pcm("hello", voice, TextFormat.TEXT))
            )
            assert await wait_until(lambda: held.active_syntheses == 1, timeout=5.0)

            # Loading another model evicts "held" while the request still holds it.
            await synthesize_via(manager, model_id="other")
            # Each further model evicts the previous one outright, so closing both
            # proves more than one cleaner pass ran while "held" was still in use.
            await synthesize_via(manager, model_id="probe")
            await synthesize_via(manager, model_id="second_probe")
            assert await wait_until(lambda: other.close_count == 1 and probe.close_count == 1)

            assert held.close_count == 0, "an in-use engine must survive cleaner passes"

            release.set()
            await request

        assert await wait_until(lambda: held.close_count == 1)
        await manager.close()

        assert held.close_count == 1


class TestQueuedAcquire:
    """A request queued on the per-Model limit keeps its engine open until it runs.

    Evicting the model meanwhile must defer teardown of the engine the queued
    request is waiting on, rather than stripping it before the request completes.
    """

    async def test_queued_acquire_keeps_its_engine_open_until_the_request_completes(self):
        """A queued request survives cleaner passes, completes after release, then closes once."""
        release = asyncio.Event()
        held = make_engine("held", hold=release)
        other = make_engine("other")
        probe = make_engine("probe")
        manager, _, _ = make_manager(
            models=[
                make_model_info(id="held"),
                make_model_info(id="other"),
                make_model_info(id="probe"),
                make_model_info(id="second_probe"),
            ],
            engines={"held": held, "other": other, "probe": probe},
            cache_capacity=1,
            max_concurrent_sentences_per_model=1,
            cleaner_interval_seconds=FAST_CLEANER_INTERVAL_SECONDS,
        )
        voice = make_voice_for("held")

        holder = await manager.get_context("held")
        shared = await holder.__aenter__()
        request = asyncio.create_task(
            _drain(shared.synthesize_pcm("hello", voice, TextFormat.TEXT))
        )
        assert await wait_until(lambda: held.active_syntheses == 1, timeout=5.0)

        # A second request queues behind the per-Model limit.
        waiter = asyncio.create_task(synthesize_via(manager, model_id="held"))
        for _ in range(3):
            await asyncio.sleep(0)
        assert not waiter.done(), "the queued request should be waiting on the limit"

        # Release the holder's reference while its synthesis still holds the limit.
        # The queued request is now the only reason "held" must stay alive.
        await holder.__aexit__(None, None, None)

        # Loading further models evicts "held", but its queued request still needs it.
        # Each new model evicts the previous one outright, so waiting for both to close
        # proves more than one cleaner pass ran while "held" was queued.
        await synthesize_via(manager, model_id="other")
        await synthesize_via(manager, model_id="probe")
        await synthesize_via(manager, model_id="second_probe")
        assert await wait_until(lambda: other.close_count == 1 and probe.close_count == 1)
        assert held.close_count == 0, "a queued request must keep its engine open"

        # Releasing the limit lets the queued request finish; only then may the engine
        # be torn down.
        release.set()
        await request
        await asyncio.wait_for(waiter, timeout=CLEANER_TIMEOUT_SECONDS)

        assert await wait_until(lambda: held.close_count == 1)
        await manager.close()

        assert held.close_count == 1


class TestCancelledAcquire:
    """A cancelled request must leave its engine as free as it was before the request.

    The request holds the engine while it waits on the per-Model limit, so cancelling
    it must release that hold: the engine then stays evictable and the cleaner closes
    it on schedule rather than shutdown closing it later.
    """

    async def test_cancelled_acquire_leaves_the_engine_evictable(self):
        """Cancelling a request blocked on the per-Model limit does not pin its engine."""
        release = asyncio.Event()
        evictable = make_engine("evictable", hold=release)
        manager, _, _ = make_manager(
            models=[make_model_info(id="evictable"), make_model_info(id="other")],
            engines={"evictable": evictable},
            cache_capacity=1,
            max_concurrent_sentences_per_model=1,
            cleaner_interval_seconds=FAST_CLEANER_INTERVAL_SECONDS,
        )
        voice = make_voice_for("evictable")

        async with await manager.get_context("evictable") as shared:
            held = asyncio.create_task(
                _drain(shared.synthesize_pcm("hello", voice, TextFormat.TEXT))
            )
            assert await wait_until(lambda: evictable.active_syntheses == 1, timeout=5.0)

            # A second request for the same model id waits for the concurrency limit.
            # The engine is already loaded and the limit is taken, so yielding a few
            # times puts the request on the semaphore.
            waiting = asyncio.create_task(synthesize_via(manager, model_id="evictable"))
            for _ in range(3):
                await asyncio.sleep(0)
            assert not waiting.done()
            assert evictable.peak_syntheses == 1, "the second request must not have started"

            waiting.cancel()
            with pytest.raises(asyncio.CancelledError):
                await waiting

            release.set()
            await held

        # Loading another model evicts "evictable". The cancelled request must not
        # still hold it, so the background cleaner closes the engine on schedule.
        await synthesize_via(manager, model_id="other")
        assert await wait_until(lambda: evictable.close_count == 1)
        await manager.close()

        assert evictable.close_count == 1, "shutdown must not close an already-closed engine"


class TestResurrection:
    """A model requested again before its engine is reaped reuses that engine.

    An evicted engine waits either for teardown (idle, in the dead pool) or for its
    last request to finish (in use, pending eviction). Requesting the model again
    while it waits must take it back rather than build and warm a second engine.
    """

    async def test_dead_pool_engine_is_reused_when_the_model_is_requested_again(self):
        """An idle engine awaiting teardown is reused, with one factory build and one warm-up."""
        reused = make_engine("reused")
        other = make_engine("other")
        manager, factory, _ = make_manager(
            models=[make_model_info(id="reused"), make_model_info(id="other")],
            engines={"reused": reused, "other": other},
            cache_capacity=1,
            cleaner_interval_seconds=HOLD_CLEANER_INTERVAL_SECONDS,
        )

        await synthesize_via(manager, model_id="reused")
        # Loading "other" evicts "reused" while it is idle. The held-back cleaner
        # leaves it awaiting teardown.
        await synthesize_via(manager, model_id="other")

        await synthesize_via(manager, model_id="reused")
        await manager.close()

        assert factory.requested_model_ids == ["reused", "other"]
        assert reused.warmup_count == 1

    async def test_pending_eviction_engine_is_reused_when_the_model_is_requested_again(self):
        """An in-use engine awaiting teardown is reused, with one factory build and one warm-up."""
        reused = make_engine("reused")
        other = make_engine("other")
        manager, factory, _ = make_manager(
            models=[make_model_info(id="reused"), make_model_info(id="other")],
            engines={"reused": reused, "other": other},
            cache_capacity=1,
            cleaner_interval_seconds=HOLD_CLEANER_INTERVAL_SECONDS,
        )
        voice = make_voice_for("reused")

        async with await manager.get_context("reused"):
            # Loading "other" evicts "reused" while this request holds it, so the
            # engine waits for teardown until the request finishes.
            await synthesize_via(manager, model_id="other")

            async with await manager.get_context("reused") as resurrected:
                chunks = await _drain(resurrected.synthesize_pcm("hello", voice, TextFormat.TEXT))
                assert len(chunks) > 0

        await manager.close()

        assert factory.requested_model_ids == ["reused", "other"]
        assert reused.warmup_count == 1


class TestShutdown:
    async def test_shutdown_closes_every_remaining_engine_exactly_once(self):
        """Shutting down closes each engine the manager still holds, once."""
        first = make_engine("first")
        second = make_engine("second")
        manager, _, _ = make_manager(
            models=[make_model_info(id="first"), make_model_info(id="second")],
            engines={"first": first, "second": second},
        )

        await synthesize_via(manager, model_id="first")
        await synthesize_via(manager, model_id="second")
        await manager.close()

        assert first.close_count == 1
        assert second.close_count == 1

    async def test_shutdown_closes_engines_deferred_from_eviction(self):
        """Shutdown closes an in-use engine once; releasing its last ref afterwards is safe."""
        release = asyncio.Event()
        held = make_engine("held", hold=release)
        manager, _, _ = make_manager(
            models=[make_model_info(id="held"), make_model_info(id="other")],
            engines={"held": held},
            cache_capacity=1,
        )

        voice = make_voice_for("held")
        async with await manager.get_context("held") as shared:
            request = asyncio.create_task(
                _drain(shared.synthesize_pcm("hello", voice, TextFormat.TEXT))
            )
            assert await wait_until(lambda: held.active_syntheses == 1, timeout=5.0)

            # Evict "held" while it is in use, then begin shutdown before it finishes.
            await synthesize_via(manager, model_id="other")
            shutdown = asyncio.create_task(manager.close())
            for _ in range(5):
                await asyncio.sleep(0)
            assert not shutdown.done(), "shutdown should still be draining the in-use engine"

            release.set()
            await request
            await shutdown
            assert held.close_count == 1, "shutdown must close the engine once it drains"

        # Exiting the context releases the last reference, after the engine is detached.
        assert held.close_count == 1

    async def test_shutdown_is_safe_to_call_twice(self):
        """Calling close() twice is harmless and does not re-close engines."""
        engine = make_engine()
        manager, _, _ = make_manager(engines={MODEL_ID: engine})

        await synthesize_via(manager)
        await manager.close()
        await manager.close()

        assert engine.close_count == 1

    async def test_requesting_a_model_after_shutdown_raises(self):
        """Using the manager after shutdown is an error."""
        manager, _, _ = make_manager()

        await manager.close()

        with pytest.raises(RuntimeError) as exc_info:
            await synthesize_via(manager)

        assert "closed" in str(exc_info.value).lower()


async def _drain(stream):
    return [chunk async for chunk in stream]
