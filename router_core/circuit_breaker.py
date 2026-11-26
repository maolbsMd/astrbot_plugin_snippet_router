"""Failure circuit breaker and bounded per-session last-agent LRU cache."""

from __future__ import annotations

import time
from collections import OrderedDict
from collections.abc import Callable

from .constants import FAIL_COOLDOWN_SEC, FAIL_THRESHOLD, MAX_LAST_AGENT


class CircuitBreaker:
    """Trips open after consecutive failures and auto-resets after cooldown."""

    def __init__(
        self,
        threshold: int = FAIL_THRESHOLD,
        cooldown_sec: float = FAIL_COOLDOWN_SEC,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._threshold = max(1, int(threshold))
        self._cooldown_sec = max(0.0, float(cooldown_sec))
        self._clock = clock
        self._fail_count: int = 0
        self._fail_until: float | None = None

    @property
    def fail_count(self) -> int:
        return self._fail_count

    def is_open(self) -> bool:
        if self._fail_until is None:
            return False
        if self._clock() < self._fail_until:
            return True
        self._fail_until = None
        return False

    def record_success(self) -> None:
        self._fail_count = 0
        self._fail_until = None

    def record_failure(self) -> None:
        if self.is_open():
            return
        self._fail_count += 1
        if self._fail_count >= self._threshold:
            self._fail_until = self._clock() + self._cooldown_sec
            self._fail_count = 0

    def reset(self) -> None:
        self._fail_count = 0
        self._fail_until = None


class LastAgentLRU:
    """Bounded LRU mapping from session UMO to last routed agent name."""

    def __init__(self, max_entries: int = MAX_LAST_AGENT) -> None:
        self._max_entries = max(1, int(max_entries))
        self._data: OrderedDict[str, str] = OrderedDict()

    def get(self, umo: str) -> str | None:
        if not umo:
            return None
        value = self._data.get(umo)
        if value is not None:
            self._data.move_to_end(umo)
        return value

    def set(self, umo: str, agent_name: str) -> None:
        if not umo or not agent_name:
            return
        self._data[umo] = agent_name
        self._data.move_to_end(umo)
        while len(self._data) > self._max_entries:
            self._data.popitem(last=False)

    def pop(self, umo: str) -> str | None:
        if not umo:
            return None
        return self._data.pop(umo, None)

    def __len__(self) -> int:
        return len(self._data)
