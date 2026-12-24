"""Limits on how often, and how many at once. Each process counts for itself."""

import math
import time
from collections import OrderedDict
from collections.abc import Callable
from threading import BoundedSemaphore, Lock

MAX_KEYS = 10_000  # so that many addresses cannot grow memory without bound


class RateLimiter:
    """A token bucket per key: `per_minute` on average, and as many in one burst."""

    def __init__(self, per_minute: int, clock: Callable[[], float] = time.monotonic) -> None:
        self._capacity = per_minute  # 0 turns the limit off
        self._clock = clock
        self._lock = Lock()
        self._buckets: OrderedDict[str, tuple[float, float]] = OrderedDict()  # (tokens, seen)

    def wait(self, key: str, take: bool = True) -> int:
        """0 if the key may go on, and otherwise the seconds until it may."""
        if not self._capacity:
            return 0
        rate = self._capacity / 60
        with self._lock:
            now = self._clock()
            tokens, seen = self._buckets.pop(key, (self._capacity, now))
            tokens = min(self._capacity, tokens + (now - seen) * rate)
            allowed = tokens >= 1
            self._buckets[key] = (tokens - 1 if allowed and take else tokens, now)
            if len(self._buckets) > MAX_KEYS:
                self._buckets.popitem(last=False)
        return 0 if allowed else math.ceil((1 - tokens) / rate)


class Limits:
    def __init__(self, per_minute: int, auth_failures_per_minute: int, concurrent: int) -> None:
        self.requests = RateLimiter(per_minute)
        self.auth_failures = RateLimiter(auth_failures_per_minute)
        self.slots = BoundedSemaphore(concurrent)
