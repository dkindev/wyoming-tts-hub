import asyncio
import unittest.mock

from src.tts.engine_cache import ExponentialDecayCache

CAPACITY = 3
HALF_LIFE_SECONDS = 60.0

# A half-life short enough that a short sleep produces measurable decay.
FAST_HALF_LIFE_SECONDS = 0.05
# Several half-lives of idle time, after which a score has decayed well below fresh entries.
DECAY_WAIT_SECONDS = 0.15


def make_cache(
    capacity=CAPACITY,
    half_life_seconds=HALF_LIFE_SECONDS,
    on_evict=None,
):
    return ExponentialDecayCache(
        capacity=capacity,
        half_life_seconds=half_life_seconds,
        on_evict=on_evict,
    )


class TestStorageAndRetrieval:
    async def test_put_then_get_returns_value(self):
        cache = make_cache()

        cache.put("a", 1)
        assert cache.get("a") == 1

    async def test_get_missing_key_returns_none(self):
        cache = make_cache()

        assert cache.get("missing") is None

    async def test_put_overwrites_existing_value(self):
        cache = make_cache()

        cache.put("a", 1)
        cache.put("a", 2)

        assert cache.get("a") == 2
        assert len(cache) == 1

    async def test_zero_capacity_does_not_store(self):
        cache = make_cache(capacity=0)

        cache.put("a", 1)

        assert cache.get("a") is None
        assert len(cache) == 0

    async def test_length_reports_stored_entries(self):
        cache = make_cache()

        assert len(cache) == 0
        cache.put("a", 1)
        cache.put("b", 2)
        assert len(cache) == 2

    async def test_length_never_exceeds_capacity(self):
        cache = make_cache()

        for index in range(CAPACITY + 1):
            cache.put(index, index)

        assert len(cache) == CAPACITY

    async def test_clear_removes_every_entry(self):
        cache = make_cache()
        cache.put("a", 1)
        cache.put("b", 2)

        cache.clear()

        assert len(cache) == 0
        assert cache.get("a") is None
        assert cache.get("b") is None
        assert "a" not in cache
        assert "b" not in cache


class TestScoreEviction:
    async def test_time_decay_reorders_which_entry_is_evicted(self):
        cache = make_cache(capacity=2, half_life_seconds=FAST_HALF_LIFE_SECONDS)

        # Build "a" a higher raw score than "b" will have, then let it decay idle.
        cache.put("a", 1)
        cache.put("a", 1)
        await asyncio.sleep(DECAY_WAIT_SECONDS)

        cache.put("b", 2)
        # Full cache: "a" has decayed below "b"'s fresh score, so "a" loses.
        cache.put("c", 3)

        assert len(cache) == 2
        assert cache.get("a") is None
        assert cache.get("b") == 2
        assert cache.get("c") == 3


class TestEvictionCallback:
    async def test_eviction_callback_receives_key_and_value(self):
        on_evict = unittest.mock.MagicMock()
        cache = make_cache(capacity=1, on_evict=on_evict)
        cache.put("a", 1)

        cache.put("b", 2)

        on_evict.assert_called_once_with("a", 1)

    async def test_clear_callback_receives_each_key_and_value(self):
        on_evict = unittest.mock.MagicMock()
        cache = make_cache(on_evict=on_evict)
        cache.put("a", 1)
        cache.put("b", 2)

        cache.clear()

        assert on_evict.call_count == 2
        on_evict.assert_has_calls(
            [unittest.mock.call("a", 1), unittest.mock.call("b", 2)],
            any_order=True,
        )


class TestDelete:
    async def test_delete_removes_entry_and_reports_success(self):
        cache = make_cache()
        cache.put("a", 1)

        assert cache.delete("a") is True
        assert cache.get("a") is None
        assert "a" not in cache
        assert len(cache) == 0

    async def test_delete_fires_callback_with_key_and_value(self):
        on_evict = unittest.mock.MagicMock()
        cache = make_cache(on_evict=on_evict)
        cache.put("a", 1)

        cache.delete("a")

        on_evict.assert_called_once_with("a", 1)

    async def test_delete_missing_key_reports_failure_and_fires_nothing(self):
        on_evict = unittest.mock.MagicMock()
        cache = make_cache(on_evict=on_evict)
        cache.put("a", 1)

        assert cache.delete("missing") is False
        on_evict.assert_not_called()
        assert len(cache) == 1
        assert cache.get("a") == 1

    async def test_delete_on_empty_cache_reports_failure_and_fires_nothing(self):
        on_evict = unittest.mock.MagicMock()
        cache = make_cache(on_evict=on_evict)

        assert cache.delete("a") is False
        on_evict.assert_not_called()
        assert len(cache) == 0
