"""Configuration parsing, validation, clamping, and URL normalization."""

from __future__ import annotations

import ipaddress
import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any
from urllib.parse import urlsplit, urlunsplit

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
    LOOPBACK_HOSTS,
    MAX_CACHE_TTL_SEC,
    MAX_CONFIDENCE,
    MAX_HISTORY_ROUNDS,
    MAX_JEV_TIMEOUT,
    MAX_MAX_CONCURRENCY,
    MAX_MEDIA_MAX_MB,
    MAX_RECENT_ROUTE_WINDOW,
    MIN_CACHE_TTL_SEC,
    MIN_CONFIDENCE,
    MIN_JEV_TIMEOUT,
    MIN_MAX_CONCURRENCY,
    MIN_MEDIA_MAX_MB,
    MIN_RECENT_ROUTE_WINDOW,
    VALID_BACKENDS,
    VALID_TOOL_FILTER_MODES,
)
from .models import AgentConfig, RouterConfig


def _parse_int(raw: Mapping[str, Any], key: str, default: int, lo: int, hi: int) -> int:
    val = raw.get(key, default)
    if val is None or isinstance(val, bool):
        return default
    if isinstance(val, float) and not math.isfinite(val):
        return default
    try:
        n = int(val)
    except (TypeError, ValueError, OverflowError):
        return default
    return min(max(n, lo), hi)


def _parse_float(
    raw: Mapping[str, Any], key: str, default: float, lo: float, hi: float
) -> float:
    val = raw.get(key, default)
    if val is None or isinstance(val, bool):
        return default
    try:
        v = float(val)
    except (TypeError, ValueError, OverflowError):
        return default
    if not math.isfinite(v):
        return default
    return min(max(v, lo), hi)


def _parse_bool(raw: Mapping[str, Any], key: str, default: bool) -> bool:
    val = raw.get(key, default)
    if val is None:
        return default
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        lowered = val.strip().lower()
        if lowered in ("true", "1", "yes", "on"):
            return True
        if lowered in ("false", "0", "no", "off"):
            return False
        return default
    return bool(val)


def _parse_history_rounds(raw: Mapping[str, Any]) -> int:
    val = raw.get("history_rounds", DEFAULT_HISTORY_ROUNDS)
    if val is None or isinstance(val, bool):
        n = DEFAULT_HISTORY_ROUNDS
    elif isinstance(val, float) and not math.isfinite(val):
        n = DEFAULT_HISTORY_ROUNDS
    else:
        try:
            n = int(val)
        except (TypeError, ValueError, OverflowError):
            n = DEFAULT_HISTORY_ROUNDS
    if n < 0:
        return MAX_HISTORY_ROUNDS
    return min(n, MAX_HISTORY_ROUNDS)


def _parse_string_list(raw: Any, *, deduplicate: bool = False) -> tuple[str, ...]:
    items: list[str] = []
    if isinstance(raw, (list, tuple)):
        for entry in raw:
            if isinstance(entry, str):
                cleaned = entry.strip()
                if cleaned:
                    items.append(cleaned)
    elif isinstance(raw, str):
        for entry in raw.split(","):
            cleaned = entry.strip()
            if cleaned:
                items.append(cleaned)
    if not deduplicate:
        return tuple(items)
    deduped: list[str] = []
    seen: set[str] = set()
    for item in items:
        if item not in seen:
            seen.add(item)
            deduped.append(item)
    return tuple(deduped)


def _clamp_ttl(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, float) and not math.isfinite(val):
        return None
    try:
        n = int(val)
    except (TypeError, ValueError, OverflowError):
        return None
    return min(max(n, MIN_CACHE_TTL_SEC), MAX_CACHE_TTL_SEC)


def _parse_provider_cache_ttl(raw: Any) -> tuple[tuple[str, int], ...]:
    """Parse provider_cache_ttl from mapping, template_list, or 'id=ttl' entries."""
    entries: dict[str, int] = {}
    if isinstance(raw, Mapping):
        for k, v in raw.items():
            pid = str(k or "").strip()
            ttl = _clamp_ttl(v)
            if pid and ttl is not None:
                entries[pid] = ttl
    elif isinstance(raw, Sequence) and not isinstance(raw, (str, bytes, bytearray)):
        for item in raw:
            if isinstance(item, Mapping):
                inner = item.get("provider_ttl")
                item_map = inner if isinstance(inner, Mapping) else item
                pid = str(item_map.get("provider_id") or "").strip()
                ttl = _clamp_ttl(item_map.get("ttl_sec"))
                if pid and ttl is not None:
                    entries[pid] = ttl
            elif isinstance(item, str) and "=" in item:
                left, right = item.split("=", 1)
                pid = left.strip()
                ttl = _clamp_ttl(right.strip())
                if pid and ttl is not None:
                    entries[pid] = ttl
    return tuple(entries.items())


def _parse_custom_policies(raw: Any) -> tuple[str, ...]:
    if isinstance(raw, str):
        cleaned = raw.strip()
        return (cleaned,) if cleaned else ()
    if isinstance(raw, Sequence) and not isinstance(raw, (bytes, bytearray)):
        return tuple(
            entry.strip()
            for entry in raw
            if isinstance(entry, str) and entry.strip()
        )
    return ()


def _parse_agents(raw_agents: Any) -> tuple[AgentConfig, ...]:
    if not isinstance(raw_agents, Sequence) or isinstance(raw_agents, (str, bytes)):
        return ()

    result: list[AgentConfig] = []
    seen: set[str] = set()
    for item in raw_agents:
        if not isinstance(item, Mapping):
            continue
        inner = item.get("agent")
        agent_map = inner if isinstance(inner, Mapping) else item

        name = str(agent_map.get("name") or "").strip()
        if not name or name in seen:
            continue
        seen.add(name)

        raw_tools_configured = "tools" in agent_map and agent_map["tools"] is not None
        tools = _parse_string_list(agent_map.get("tools"), deduplicate=False)
        fallback_ids = _parse_string_list(
            agent_map.get("fallback_provider_ids"), deduplicate=True
        )
        replace_global_persona = _parse_bool(agent_map, "replace_global_persona", False)
        raw_mode = str(agent_map.get("tool_filter_mode") or DEFAULT_TOOL_FILTER_MODE).strip().lower()
        tool_filter_mode = (
            raw_mode if raw_mode in VALID_TOOL_FILTER_MODES else DEFAULT_TOOL_FILTER_MODE
        )

        result.append(
            AgentConfig(
                name=name,
                desc=str(agent_map.get("desc") or "").strip(),
                persona_id=str(agent_map.get("persona_id") or "").strip(),
                replace_global_persona=replace_global_persona,
                provider_id=str(agent_map.get("provider_id") or "").strip(),
                fallback_provider_ids=fallback_ids,
                system_prompt=str(agent_map.get("system_prompt") or "").strip(),
                tool_filter_mode=tool_filter_mode,
                tools=tools,
                raw_tools_configured=raw_tools_configured,
            )
        )
    return tuple(result)


_OPAQUE_SCHEMES = frozenset(
    {
        "javascript",
        "data",
        "mailto",
        "tel",
        "vbscript",
        "about",
        "blob",
        "file",
        "urn",
    }
)
_INVALID_AUTHORITY_CHARS = frozenset('\\<>"`^{}|')


def _is_valid_port(port_str: str) -> bool:
    if not port_str or not port_str.isascii() or not port_str.isdigit():
        return False
    port = int(port_str)
    return 1 <= port <= 65535


def force_https(
    url: str,
    allow_insecure_http: bool,
    warn_fn: Callable[[str], None] | None = None,
) -> str:
    """Normalize scheme and upgrade non-loopback HTTP URLs to HTTPS unless explicitly allowed."""
    raw = str(url or "").strip()
    if not raw:
        return ""
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in raw):
        return ""

    sep_idx = raw.find("://")
    had_scheme = sep_idx != -1 and not any(d in raw[:sep_idx] for d in ("/", "?", "#"))
    if had_scheme:
        scheme = raw[:sep_idx].lower()
        rest = raw[sep_idx + 3 :]
    else:
        scheme = "https"
        rest = raw

    if scheme not in ("http", "https") or not rest:
        return ""

    authority = rest.split("/", 1)[0].split("?", 1)[0].split("#", 1)[0]
    if not authority:
        return ""
    if any(ch.isspace() or ch in _INVALID_AUTHORITY_CHARS for ch in authority):
        return ""
    if authority.count("@") > 1:
        return ""

    if "@" in authority:
        userinfo, host_port = authority.split("@", 1)
        if not had_scheme and ":" in userinfo:
            return ""
    else:
        host_port = authority

    if not host_port:
        return ""

    if host_port.startswith("["):
        if "]" not in host_port:
            return ""
        bracket_end = host_port.index("]")
        ipv6_inner = host_port[1:bracket_end]
        after_bracket = host_port[bracket_end + 1 :]
        if not ipv6_inner:
            return ""
        try:
            ipaddress.IPv6Address(ipv6_inner.replace("%25", "%", 1))
        except ValueError:
            return ""
        if after_bracket:
            if not after_bracket.startswith(":") or not _is_valid_port(after_bracket[1:]):
                return ""
        host = ipv6_inner.lower()
    else:
        if "[" in host_port or "]" in host_port:
            return ""
        if ":" in host_port:
            if host_port.count(":") > 1:
                return ""
            host_part, port_str = host_port.split(":", 1)
            if not host_part or not _is_valid_port(port_str):
                return ""
            if not had_scheme and host_part.lower() in _OPAQUE_SCHEMES:
                return ""
            host = host_part.lower()
        else:
            host = host_port.lower()

    if not host:
        return ""

    if scheme == "http" and host not in LOOPBACK_HOSTS and not allow_insecure_http:
        if warn_fn is not None:
            warn_fn(
                "[SnippetRouter] 判定接口使用了明文 http，已按 https 处理；"
                "确需明文请开启 allow_insecure_http"
            )
        return f"https://{rest}"

    return f"{scheme}://{rest}"


def resolve_jev_url(
    raw_url: str,
    allow_insecure_http: bool,
    warn_fn: Callable[[str], None] | None = None,
) -> str:
    """Resolve and normalize the TypeSafe Jev SystemOne endpoint URL."""
    cleaned = str(raw_url or "").strip()
    normalized = force_https(cleaned, allow_insecure_http, warn_fn=warn_fn) if cleaned else ""
    if not normalized:
        return DEFAULT_JEV_URL
    parts = urlsplit(normalized)
    path = parts.path.rstrip("/")
    if path.endswith("/v1"):
        path = path + "/systemone"
    elif "/v1/" not in path and not path.endswith("/systemone"):
        path = path + "/v1/systemone"
    return urlunsplit((parts.scheme, parts.netloc, path, parts.query, ""))


def resolve_gemini_url(
    raw_url: str,
    allow_insecure_http: bool,
    warn_fn: Callable[[str], None] | None = None,
) -> str:
    """Resolve and normalize the Google Gemini Decisions endpoint URL."""
    cleaned = str(raw_url or "").strip()
    normalized = force_https(cleaned, allow_insecure_http, warn_fn=warn_fn) if cleaned else ""
    if not normalized:
        return f"{DEFAULT_GEMINI_URL}/decisions"
    parts = urlsplit(normalized)
    path = parts.path.rstrip("/")
    if path.endswith("/decisions"):
        pass
    elif path.endswith("/v1beta"):
        path = path + "/decisions"
    elif not path:
        path = "/v1beta/decisions"
    else:
        path = path + "/decisions"
    return urlunsplit((parts.scheme, parts.netloc, path, parts.query, ""))


def parse_config(
    raw: Mapping[str, Any] | None,
    warn_fn: Callable[[str], None] | None = None,
) -> RouterConfig:
    """Parse raw plugin config mapping into a validated, clamped RouterConfig."""
    data: Mapping[str, Any] = raw if isinstance(raw, Mapping) else {}

    raw_backend = data.get("decision_backend")
    backend = str(raw_backend if raw_backend is not None else DEFAULT_BACKEND).strip().lower()
    if not backend:
        backend = DEFAULT_BACKEND
    if backend not in VALID_BACKENDS:
        if warn_fn is not None:
            warn_fn(f"[SnippetRouter] 未知判定后端 {backend!r}，回退到 {DEFAULT_BACKEND}")
        backend = DEFAULT_BACKEND

    allow_insecure_http = _parse_bool(data, "allow_insecure_http", False)

    http_warned = False

    def _warn_http_once(msg: str) -> None:
        nonlocal http_warned
        if not http_warned:
            http_warned = True
            if warn_fn is not None:
                warn_fn(msg)

    raw_api_url = data.get("api_url")
    api_url = resolve_jev_url(
        str(raw_api_url) if raw_api_url is not None else DEFAULT_JEV_URL,
        allow_insecure_http,
        warn_fn=_warn_http_once,
    )

    raw_gemini_url = data.get("gemini_api_url")
    gemini_api_url = resolve_gemini_url(
        str(raw_gemini_url) if raw_gemini_url is not None else DEFAULT_GEMINI_URL,
        allow_insecure_http,
        warn_fn=_warn_http_once,
    )

    raw_jev_model = data.get("jev_model")
    jev_model = str(raw_jev_model if raw_jev_model is not None else DEFAULT_JEV_MODEL).strip()
    if not jev_model:
        jev_model = DEFAULT_JEV_MODEL

    raw_gemini_model = data.get("gemini_model")
    gemini_model = (
        str(raw_gemini_model if raw_gemini_model is not None else DEFAULT_GEMINI_MODEL)
        .strip()
        .removeprefix("models/")
    )
    if not gemini_model:
        gemini_model = DEFAULT_GEMINI_MODEL

    return RouterConfig(
        decision_backend=backend,
        typesafe_api_key=str(data.get("typesafe_api_key") or "").strip(),
        api_url=api_url,
        allow_insecure_http=allow_insecure_http,
        jev_model=jev_model,
        gemini_api_key=str(data.get("gemini_api_key") or "").strip(),
        gemini_model=gemini_model,
        gemini_api_url=gemini_api_url,
        gemini_multimodal=_parse_bool(data, "gemini_multimodal", True),
        media_max_mb=_parse_float(
            data, "media_max_mb", DEFAULT_MEDIA_MAX_MB, MIN_MEDIA_MAX_MB, MAX_MEDIA_MAX_MB
        ),
        jev_timeout=_parse_float(
            data, "jev_timeout", DEFAULT_JEV_TIMEOUT, MIN_JEV_TIMEOUT, MAX_JEV_TIMEOUT
        ),
        min_confidence=_parse_float(
            data,
            "min_confidence",
            DEFAULT_MIN_CONFIDENCE,
            MIN_CONFIDENCE,
            MAX_CONFIDENCE,
        ),
        share_context_with_jev=_parse_bool(data, "share_context_with_jev", False),
        skip_commands=_parse_bool(data, "skip_commands", True),
        only_wake_in_group=_parse_bool(data, "only_wake_in_group", True),
        history_rounds=_parse_history_rounds(data),
        max_concurrency=_parse_int(
            data,
            "max_concurrency",
            DEFAULT_MAX_CONCURRENCY,
            MIN_MAX_CONCURRENCY,
            MAX_MAX_CONCURRENCY,
        ),
        default_cache_ttl_sec=_parse_int(
            data,
            "default_cache_ttl_sec",
            DEFAULT_CACHE_TTL_SEC,
            MIN_CACHE_TTL_SEC,
            MAX_CACHE_TTL_SEC,
        ),
        provider_cache_ttl=_parse_provider_cache_ttl(data.get("provider_cache_ttl")),
        recent_route_window=_parse_int(
            data,
            "recent_route_window",
            DEFAULT_RECENT_ROUTE_WINDOW,
            MIN_RECENT_ROUTE_WINDOW,
            MAX_RECENT_ROUTE_WINDOW,
        ),
        custom_policies=_parse_custom_policies(data.get("custom_policies")),
        agents=_parse_agents(data.get("agents")),
    )
