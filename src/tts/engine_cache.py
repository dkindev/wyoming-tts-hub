import asyncio
import math
from collections.abc import Callable
from typing import Any, Generic, TypedDict, TypeVar

K = TypeVar("K")
V = TypeVar("V")


class _EntryMeta(TypedDict):
    score: float
    last_updated: float


class ExponentialDecayCache(Generic[K, V]):
    """In-memory cache with exponential time-decay eviction policy (score * e^(-lambda * delta_t))."""

    def __init__(
        self,
        capacity: int,
        half_life_seconds: float = 5.0,
        on_evict: Callable[[K, V], None] | None = None,
    ):
        if capacity < 0:
            raise ValueError("capacity must be non-negative")

        self._capacity = capacity

        # Half-life: During this period of inactivity, the RPS of the element will decrease by half
        # Lambda for the exponential decay formula
        lambda_decay = math.log(2) / half_life_seconds
        if lambda_decay < 0:
            raise ValueError("lambda_decay must be non-negative")

        self._lambda_decay = lambda_decay
        self._on_evict = on_evict
        self._cache: dict[K, V] = {}
        self._meta: dict[K, _EntryMeta] = {}

    def __len__(self) -> int:
        return len(self._cache)

    def __contains__(self, key: K) -> bool:
        return key in self._cache

    def _decay_score(self, key: str, current_time: float) -> float:
        """Recalculates the current RPS rating of an element taking into account the elapsed time."""
        key_metadata = self._meta[key]
        delta_t = current_time - key_metadata["last_updated"]

        if delta_t <= 0:
            return key_metadata["score"]

        # Attenuation formula: score * e^(-lambda * delta_t)
        return key_metadata["score"] * math.exp(-self._lambda_decay * delta_t)

    def _update_score(self, key: str, current_time: float):
        """Updates the entry score and time."""
        current_score = self._decay_score(key, current_time)

        # Updating metadata: faded rating + 1 new request
        self._meta[key] = {"score": current_score + 1.0, "last_updated": current_time}

    def _evict_lowest_element(self, current_time: float) -> float:
        """Evicts the entry with the lowest decayed score and returns its score."""
        min_score = float("inf")
        key_to_evict = None

        for k in self._cache.keys():
            score_now = self._decay_score(k, current_time)
            if score_now < min_score:
                min_score = score_now
                key_to_evict = k

        if key_to_evict is None:
            return 0.0

        evicted_value = self._cache.pop(key_to_evict)
        del self._meta[key_to_evict]

        if self._on_evict is not None:
            self._on_evict(key_to_evict, evicted_value)

        return min_score

    def get(self, key):
        """Returns cached value and updates its decayed score, or None if not found."""
        if key not in self._cache:
            return None

        current_time = asyncio.get_running_loop().time()
        self._update_score(key, current_time)
        return self._cache[key]

    def put(self, key: Any, value: Any) -> None:
        """Adds or updates an element in the cache, evicting the lowest-scored entry if full."""
        if self._capacity <= 0:
            return

        current_time = asyncio.get_running_loop().time()

        if key in self._cache:
            self._cache[key] = value
            self._update_score(key, current_time)
            return

        evicted_score = 0.0
        if len(self._cache) >= self._capacity:
            evicted_score = self._evict_lowest_element(current_time)

        self._cache[key] = value
        # Start with evicted_score + 1.0 (Dynamic Aging) to prevent immediate thrashing of new items
        self._meta[key] = {"score": evicted_score + 1.0, "last_updated": current_time}

    def delete(self, key: K) -> bool:
        """Removes an element by key and triggers on_evict callback. Returns True if removed."""
        if key not in self._cache:
            return False

        value = self._cache.pop(key)
        del self._meta[key]

        if self._on_evict is not None:
            self._on_evict(key, value)

        return True

    def clear(self) -> None:
        """Evicts all elements from the cache, triggering on_evict for each."""
        if not self._cache:
            return

        items = list(self._cache.items())
        self._cache.clear()
        self._meta.clear()

        if self._on_evict is not None:
            for key, value in items:
                self._on_evict(key, value)
