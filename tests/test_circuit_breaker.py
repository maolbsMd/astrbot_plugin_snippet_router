"""Unit tests for CircuitBreaker and LastAgentLRU."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

if __package__ is None:
    _repo_root = Path(__file__).resolve().parent.parent
    if str(_repo_root) not in sys.path:
        sys.path.insert(0, str(_repo_root))

import tests  # noqa: F401, E402

from router_core import CircuitBreaker, LastAgentLRU  # noqa: E402


class FakeClock:
    def __init__(self, initial: float = 0.0) -> None:
        self.now = initial

    def __call__(self) -> float:
        return self.now

    def advance(self, delta: float) -> None:
        self.now += delta


class TestCircuitBreaker(unittest.TestCase):
    def test_starts_closed_even_at_zero_or_negative_clock(self) -> None:
        for start in (0.0, -50.0, 100.0):
            clock = FakeClock(start)
            cb = CircuitBreaker(threshold=3, cooldown_sec=60.0, clock=clock)
            self.assertFalse(cb.is_open())
            self.assertEqual(cb.fail_count, 0)

    def test_threshold_boundary_and_cooldown_expiry(self) -> None:
        clock = FakeClock(0.0)
        cb = CircuitBreaker(threshold=3, cooldown_sec=60.0, clock=clock)

        cb.record_failure()
        self.assertFalse(cb.is_open())
        self.assertEqual(cb.fail_count, 1)

        cb.record_failure()
        self.assertFalse(cb.is_open())
        self.assertEqual(cb.fail_count, 2)

        # 3rd failure trips breaker
        cb.record_failure()
        self.assertTrue(cb.is_open())
        self.assertEqual(cb.fail_count, 0)

        clock.advance(59.9)
        self.assertTrue(cb.is_open())

        # Exactly at expiry -> closes
        clock.advance(0.1)
        self.assertFalse(cb.is_open())

        # Re-tripping requires a full threshold streak again
        cb.record_failure()
        cb.record_failure()
        self.assertFalse(cb.is_open())
        cb.record_failure()
        self.assertTrue(cb.is_open())

    def test_record_success_resets_streak(self) -> None:
        clock = FakeClock(10.0)
        cb = CircuitBreaker(threshold=3, cooldown_sec=30.0, clock=clock)

        cb.record_failure()
        cb.record_failure()
        cb.record_success()
        self.assertEqual(cb.fail_count, 0)
        self.assertFalse(cb.is_open())

        cb.record_failure()
        cb.record_failure()
        self.assertFalse(cb.is_open())

    def test_reset_clears_open_breaker_and_count(self) -> None:
        clock = FakeClock(0.0)
        cb = CircuitBreaker(threshold=2, cooldown_sec=60.0, clock=clock)

        cb.record_failure()
        cb.record_failure()
        self.assertTrue(cb.is_open())

        cb.reset()
        self.assertFalse(cb.is_open())
        self.assertEqual(cb.fail_count, 0)

        cb.record_failure()
        self.assertFalse(cb.is_open())

    def test_record_failure_while_open_does_not_leak_fail_count_past_cooldown(self) -> None:
        clock = FakeClock(100.0)
        cb = CircuitBreaker(threshold=3, cooldown_sec=60.0, clock=clock)

        for _ in range(3):
            cb.record_failure()
        self.assertTrue(cb.is_open())
        self.assertEqual(cb.fail_count, 0)

        # Simulated concurrent in-flight failures completing while already open
        cb.record_failure()
        clock.advance(30.0)
        cb.record_failure()
        cb.record_failure()
        cb.record_failure()
        self.assertTrue(cb.is_open())
        self.assertEqual(cb.fail_count, 0)

        # Cooldown was NOT extended beyond original 100.0 + 60.0 = 160.0
        clock.advance(29.9)
        self.assertTrue(cb.is_open())
        clock.advance(0.1)
        self.assertFalse(cb.is_open())
        self.assertEqual(cb.fail_count, 0)

        # Full threshold of 3 failures is still required to re-trip
        cb.record_failure()
        self.assertFalse(cb.is_open())
        self.assertEqual(cb.fail_count, 1)
        cb.record_failure()
        self.assertFalse(cb.is_open())
        self.assertEqual(cb.fail_count, 2)
        cb.record_failure()
        self.assertTrue(cb.is_open())
        self.assertEqual(cb.fail_count, 0)


class TestLastAgentLRU(unittest.TestCase):
    def test_get_set_pop_and_empty_handling(self) -> None:
        lru = LastAgentLRU(max_entries=3)
        self.assertEqual(len(lru), 0)
        self.assertIsNone(lru.get("s1"))

        # Empty keys/values ignored
        lru.set("", "coder")
        lru.set("s1", "")
        self.assertEqual(len(lru), 0)
        self.assertIsNone(lru.get(""))
        self.assertIsNone(lru.pop(""))

        lru.set("s1", "coder")
        self.assertEqual(lru.get("s1"), "coder")
        self.assertEqual(len(lru), 1)
        self.assertEqual(lru.pop("s1"), "coder")
        self.assertIsNone(lru.pop("s1"))
        self.assertEqual(len(lru), 0)

    def test_lru_eviction_order_and_recency_refresh(self) -> None:
        lru = LastAgentLRU(max_entries=3)
        lru.set("u1", "a1")
        lru.set("u2", "a2")
        lru.set("u3", "a3")

        # Refresh u1 via get() -> u2 becomes oldest
        self.assertEqual(lru.get("u1"), "a1")
        lru.set("u4", "a4")
        self.assertIsNone(lru.get("u2"))
        self.assertEqual(lru.get("u1"), "a1")
        self.assertEqual(lru.get("u3"), "a3")
        self.assertEqual(lru.get("u4"), "a4")

        # Refresh u1 via set() -> u3 becomes oldest
        lru.set("u1", "a1_updated")
        lru.set("u5", "a5")
        self.assertIsNone(lru.get("u3"))
        self.assertEqual(lru.get("u1"), "a1_updated")
        self.assertEqual(lru.get("u4"), "a4")
        self.assertEqual(lru.get("u5"), "a5")
        self.assertEqual(len(lru), 3)


if __name__ == "__main__":
    unittest.main()
