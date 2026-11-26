"""Typed data models for router configuration, decisions, and media blocks."""

from __future__ import annotations

from dataclasses import dataclass

from .constants import (
    DEFAULT_BACKEND,
    DEFAULT_CACHE_TTL_SEC,
    DEFAULT_GEMINI_MODEL,
    DEFAULT_GEMINI_URL,
    DEFAULT_HISTORY_ROUNDS,
    DEFAULT_JEV_MODEL,
    DEFAULT_JEV_TIMEOUT,
    DEFAULT_JEV_URL,
    DEFAULT_MAX_CONCURRENCY,
    DEFAULT_MEDIA_MAX_MB,
    DEFAULT_MIN_CONFIDENCE,
    DEFAULT_RECENT_ROUTE_WINDOW,
    DEFAULT_TOOL_FILTER_MODE,
)


@dataclass(frozen=True)
class AgentConfig:
    """Configuration for a single sub-agent route target."""

    name: str
    desc: str = ""
    persona_id: str = ""
    replace_global_persona: bool = False
    provider_id: str = ""
    fallback_provider_ids: tuple[str, ...] = ()
    system_prompt: str = ""
    tool_filter_mode: str = DEFAULT_TOOL_FILTER_MODE
    tools: tuple[str, ...] = ()
    raw_tools_configured: bool = False


@dataclass(frozen=True)
class RouterConfig:
    """Validated and normalized plugin configuration."""

    decision_backend: str = DEFAULT_BACKEND
    typesafe_api_key: str = ""
    api_url: str = DEFAULT_JEV_URL
    allow_insecure_http: bool = False
    jev_model: str = DEFAULT_JEV_MODEL
    gemini_api_key: str = ""
    gemini_model: str = DEFAULT_GEMINI_MODEL
    gemini_api_url: str = f"{DEFAULT_GEMINI_URL}/decisions"
    gemini_multimodal: bool = True
    media_max_mb: float = DEFAULT_MEDIA_MAX_MB
    jev_timeout: float = DEFAULT_JEV_TIMEOUT
    min_confidence: float = DEFAULT_MIN_CONFIDENCE
    share_context_with_jev: bool = False
    skip_commands: bool = True
    only_wake_in_group: bool = True
    history_rounds: int = DEFAULT_HISTORY_ROUNDS
    max_concurrency: int = DEFAULT_MAX_CONCURRENCY
    default_cache_ttl_sec: int = DEFAULT_CACHE_TTL_SEC
    provider_cache_ttl: tuple[tuple[str, int], ...] = ()
    recent_route_window: int = DEFAULT_RECENT_ROUTE_WINDOW
    custom_policies: tuple[str, ...] = ()
    agents: tuple[AgentConfig, ...] = ()

    @property
    def media_max_bytes(self) -> int:
        return int(self.media_max_mb * 1024 * 1024)

    def get_agent(self, name: str) -> AgentConfig | None:
        for agent in self.agents:
            if agent.name == name:
                return agent
        return None

    def get_provider_ttl(self, provider_id: str) -> int:
        pid = str(provider_id or "").strip()
        if pid:
            for k, ttl in self.provider_cache_ttl:
                if k == pid:
                    return ttl
        return self.default_cache_ttl_sec


@dataclass(frozen=True)
class RouteDecision:
    """Per-turn routing decision stored on event extras."""

    agent_name: str
    confidence: float
    provider_id: str = ""
    fallback_provider_ids: tuple[str, ...] = ()
    persona_id: str = ""
    replace_global_persona: bool = False
    system_prompt: str = ""
    tool_filter_mode: str = DEFAULT_TOOL_FILTER_MODE
    tools: tuple[str, ...] = ()


@dataclass(frozen=True)
class MediaBlock:
    """Encoded multimodal attachment passed to decision backends."""

    mime_type: str
    data_b64: str
    size_bytes: int
