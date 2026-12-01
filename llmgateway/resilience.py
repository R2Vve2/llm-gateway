"""Reliability building blocks: token-bucket rate limiting, circuit breaker, retry with backoff."""

from __future__ import annotations

import random
import threading
import time


class TokenBucket:
    """Allows bursts up to `capacity`, refills at `rate` tokens/second (rpm / 60)."""

    def __init__(self, rate_per_min: float, capacity: float | None = None, clock=time.monotonic):
        self.rate = rate_per_min / 60.0
        self.capacity = capacity or max(1.0, rate_per_min)
        self.tokens = self.capacity
        self.clock = clock
        self.updated = clock()
        self.lock = threading.Lock()

    def try_acquire(self, n: float = 1.0) -> tuple[bool, float]:
        """Returns (allowed, seconds_until_allowed)."""
        with self.lock:
            now = self.clock()
            self.tokens = min(self.capacity, self.tokens + (now - self.updated) * self.rate)
            self.updated = now
            if self.tokens >= n:
                self.tokens -= n
                return True, 0.0
            return False, (n - self.tokens) / self.rate if self.rate else float("inf")


class CircuitBreaker:
    """closed -> (N consecutive failures) -> open -> (cooldown) -> half-open -> success closes / failure reopens.
    While open, requests skip this upstream immediately instead of waiting for it to time out."""

    def __init__(self, failure_threshold: int = 3, cooldown_s: float = 30.0, clock=time.monotonic):
        self.failure_threshold, self.cooldown_s, self.clock = failure_threshold, cooldown_s, clock
        self.failures = 0
        self.opened_at: float | None = None
        self.lock = threading.Lock()

    @property
    def state(self) -> str:
        if self.opened_at is None:
            return "closed"
        return "half-open" if self.clock() - self.opened_at >= self.cooldown_s else "open"

    def allow(self) -> bool:
        return self.state != "open"

    def record_success(self) -> None:
        with self.lock:
            self.failures, self.opened_at = 0, None

    def record_failure(self) -> None:
        with self.lock:
            self.failures += 1
            if self.state == "half-open" or self.failures >= self.failure_threshold:
                self.opened_at = self.clock()


def backoff_delays(retries: int, base: float = 0.25, cap: float = 4.0, rng=random.random) -> list[float]:
    """Exponential backoff with full jitter (AWS architecture blog): sleep U(0, min(cap, base*2^i))."""
    return [rng() * min(cap, base * 2 ** i) for i in range(retries)]
