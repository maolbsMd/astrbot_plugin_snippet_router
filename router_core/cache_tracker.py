"""Session-isolated provider cache TTL tracker and recent route history."""

from __future__ import annotations

import json
import time
from collections import OrderedDict, deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from .constants import DEFAULT_RECENT_ROUTE_WINDOW, MAX_LAST_AGENT
from .models import AgentConfig


@dataclass(frozen=True)
class ProviderCacheSnapshot:
    """Computed cache liveness snapshot for a single provider in a session."""

    provider_id: str
    elapsed_sec: int | None
    max_cache_ttl_sec: int
    cache_alive: bool


@dataclass(frozen=True)
class RouteTraceEntry:
    """Recorded successful routing entry in a session's recent window."""

    route: str
    provider_id: str
    ts: float


@dataclass
class _SessionState:
    provider_last_used: dict[str, float] = field(default_factory=dict)
    recent_routes: deque[RouteTraceEntry] = field(default_factory=deque)


def format_cache_badge(snap: ProviderCacheSnapshot) -> str:
    """Format a compact cache status badge for single-line decision logs."""
    if snap.elapsed_sec is None:
        return "cold"
    state = "alive" if snap.cache_alive else "expired"
    return f"{state}({snap.elapsed_sec}s/{snap.max_cache_ttl_sec}s)"


class SessionCacheTracker:
    """Bounded per-session tracker for provider cache TTLs and recent route traces."""

    def __init__(
        self,
        *,
        max_sessions: int = MAX_LAST_AGENT,
        recent_window: int = DEFAULT_RECENT_ROUTE_WINDOW,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._max_sessions = max(1, int(max_sessions))
        self._recent_window = max(0, int(recent_window))
        self._clock = clock
        self._sessions: OrderedDict[str, _SessionState] = OrderedDict()

    def _get_or_create(self, umo: str) -> _SessionState:
        state = self._sessions.get(umo)
        if state is None:
            state = _SessionState(recent_routes=deque(maxlen=self._recent_window or None))
            self._sessions[umo] = state
        else:
            self._sessions.move_to_end(umo)
        while len(self._sessions) > self._max_sessions:
            self._sessions.popitem(last=False)
        return state

    def record_success(self, umo: str, route: str, provider_id: str) -> None:
        """Record a successful LLM response for cache TTL and recent route tracking."""
        clean_umo = str(umo or "").strip()
        if not clean_umo:
            return
        now = self._clock()
        state = self._get_or_create(clean_umo)
        clean_pid = str(provider_id or "").strip()
        clean_route = str(route or "").strip()
        if clean_pid:
            state.provider_last_used[clean_pid] = now
        if clean_route and self._recent_window > 0:
            state.recent_routes.append(
                RouteTraceEntry(route=clean_route, provider_id=clean_pid, ts=now)
            )

    def get_provider_state(
        self,
        umo: str,
        provider_id: str,
        ttl_lookup: Callable[[str], int],
    ) -> ProviderCacheSnapshot:
        """Compute exact elapsed time and cache_alive for *provider_id* in *umo*."""
        clean_pid = str(provider_id or "").strip()
        max_ttl = max(0, int(ttl_lookup(clean_pid))) if clean_pid else 0
        if not umo or not clean_pid:
            return ProviderCacheSnapshot(
                provider_id=clean_pid,
                elapsed_sec=None,
                max_cache_ttl_sec=max_ttl,
                cache_alive=False,
            )
        state = self._sessions.get(umo)
        last_ts = state.provider_last_used.get(clean_pid) if state is not None else None
        if last_ts is None:
            return ProviderCacheSnapshot(
                provider_id=clean_pid,
                elapsed_sec=None,
                max_cache_ttl_sec=max_ttl,
                cache_alive=False,
            )
        elapsed = max(0, int(self._clock() - last_ts))
        alive = max_ttl > 0 and elapsed < max_ttl
        return ProviderCacheSnapshot(
            provider_id=clean_pid,
            elapsed_sec=elapsed,
            max_cache_ttl_sec=max_ttl,
            cache_alive=alive,
        )

    def get_recent_routes(self, umo: str) -> list[dict[str, Any]]:
        """Return recent route history with negative turn offsets (-k .. -1)."""
        if not umo or self._recent_window <= 0:
            return []
        state = self._sessions.get(umo)
        if state is None or not state.recent_routes:
            return []
        entries = list(state.recent_routes)
        n = len(entries)
        return [
            {
                "turn_offset": -(n - idx),
                "route": entry.route,
                "provider": entry.provider_id,
            }
            for idx, entry in enumerate(entries)
        ]

    def format_runtime_snapshot(
        self,
        umo: str,
        agents: Sequence[AgentConfig],
        ttl_lookup: Callable[[str], int],
    ) -> str:
        """Format compact JSON runtime snapshot for decision backends, or '' on cold start."""
        del agents
        if not umo:
            return ""
        state = self._sessions.get(umo)
        if state is None or (not state.recent_routes and not state.provider_last_used):
            return ""

        provider_cache_state: dict[str, dict[str, Any]] = {}
        for pid in state.provider_last_used:
            if not pid:
                continue
            snap = self.get_provider_state(umo, pid, ttl_lookup)
            provider_cache_state[pid] = {
                "elapsed_sec": snap.elapsed_sec,
                "max_cache_ttl_sec": snap.max_cache_ttl_sec,
                "cache_alive": snap.cache_alive,
            }

        payload = {
            "recent_routes": self.get_recent_routes(umo),
            "provider_cache_state": provider_cache_state,
        }
        return "缓存与路由状态（代码实时计算）:\n" + json.dumps(payload, ensure_ascii=False)

    @property
    def session_count(self) -> int:
        return len(self._sessions)

    def __len__(self) -> int:
        return len(self._sessions)
