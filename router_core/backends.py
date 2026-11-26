"""Dual decision backends (TypeSafe Jev & Google Gemini Decision) and HTTP router lifecycle."""

from __future__ import annotations

import asyncio
import json
import math
import re
from collections.abc import Awaitable, Callable, Collection, Mapping, Sequence
from typing import Any, Protocol, runtime_checkable

import aiohttp

from .circuit_breaker import CircuitBreaker
from .constants import (
    DEFAULT_GEMINI_MODEL,
    DEFAULT_JEV_MODEL,
    FAIL_COOLDOWN_SEC,
    FAIL_THRESHOLD,
    MAX_CRITERIA_DESC,
    MAX_GEMINI_OPTIONS,
    MAX_RESPONSE_BYTES,
)
from .models import AgentConfig, MediaBlock, RouterConfig

_DECISION_INSTRUCTIONS = "根据用户当前输入和近期对话，选择最匹配的处理的子代理。"


def _build_decision_instructions(policies: Sequence[str]) -> str:
    cleaned = [str(p or "").strip() for p in policies if str(p or "").strip()]
    if not cleaned:
        return _DECISION_INSTRUCTIONS
    lines = "\n".join(f"{idx}. {p}" for idx, p in enumerate(cleaned, 1))
    return (
        f"{_DECISION_INSTRUCTIONS}\n\n"
        f"自定义路由策略（结合 recent_routes 与 provider_cache_state 中的 cache_alive 权衡）：\n"
        f"{lines}"
    )
_QUERY_SECRET_RE = re.compile(
    r"([?&](?:key|api_key|token|access_token|secret)=)[^&\s]+",
    re.IGNORECASE,
)
_BEARER_SECRET_RE = re.compile(r"(Bearer\s+)\S+", re.IGNORECASE)

PostJsonFn = Callable[
    [str, dict[str, Any], dict[str, str], float, str],
    Awaitable[tuple[int | None, bytes, bool]],
]


@runtime_checkable
class DecisionBackend(Protocol):
    """Protocol implemented by decision router backends."""

    async def decide(
        self,
        state_text: str,
        agents: Sequence[AgentConfig],
        media: Sequence[MediaBlock] = (),
    ) -> tuple[str, float]: ...


def normalize_confidence(raw: Any) -> float:
    """Normalize confidence values into [0.0, 1.0], returning 0.0 on invalid inputs."""
    if raw is None or isinstance(raw, bool):
        return 0.0
    try:
        val = float(raw)
    except (TypeError, ValueError, OverflowError):
        return 0.0
    if not math.isfinite(val):
        return 0.0
    if 1.0 < val <= 100.0:
        return val / 100.0
    if val < 0.0 or val > 100.0:
        return 0.0
    return val


def is_safe_gemini_option_key(name: str) -> bool:
    """Return True if *name* matches Gemini Decisions option key constraints [A-Za-z0-9_-]{1,64}."""
    return (
        bool(name)
        and len(name) <= 64
        and all(ch.isascii() and (ch.isalnum() or ch in "_-") for ch in name)
    )


def sanitize_gemini_option_key(
    name: str,
    index: int = 0,
    used_keys: Collection[str] = frozenset(),
) -> str:
    """Return a valid, collision-free Gemini option key for an agent name."""
    if is_safe_gemini_option_key(name) and name not in used_keys:
        return name
    base = f"a{index}"[:64]
    if base not in used_keys:
        return base
    suffix = 1
    while True:
        tag = f"_{suffix}"
        candidate = f"{base[: 64 - len(tag)]}{tag}"
        if candidate not in used_keys:
            return candidate
        suffix += 1


def _extract_confidence(ans: Mapping[str, Any]) -> float:
    for key in ("confidence", "score", "probability"):
        val = ans.get(key)
        if val is not None:
            return normalize_confidence(val)
    return 1.0


def _redact_secrets(text: str, secrets: Sequence[str] = ()) -> str:
    redacted = text
    for secret in secrets:
        cleaned = str(secret or "").strip()
        if cleaned:
            redacted = redacted.replace(cleaned, "***")
    redacted = _QUERY_SECRET_RE.sub(r"\1***", redacted)
    redacted = _BEARER_SECRET_RE.sub(r"\1***", redacted)
    return redacted


async def _read_bounded(
    resp: aiohttp.ClientResponse,
    max_bytes: int = MAX_RESPONSE_BYTES,
) -> tuple[bytes, bool]:
    buf = bytearray()
    limit = max_bytes + 1
    chunk_size = min(8192, limit)
    async for chunk in resp.content.iter_chunked(chunk_size):
        if not chunk:
            continue
        remaining = limit - len(buf)
        buf.extend(chunk[:remaining])
        if len(buf) >= limit:
            return bytes(buf[:max_bytes]), True
    return bytes(buf), False


async def _oneshot_post_json(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str],
    timeout_sec: float,
    secrets: Sequence[str],
    circuit_breaker: CircuitBreaker,
    logger: Any = None,
) -> tuple[int | None, bytes, bool]:
    try:
        timeout = aiohttp.ClientTimeout(total=timeout_sec)
        async with aiohttp.ClientSession() as session:
            async with session.post(url, json=payload, headers=headers, timeout=timeout) as resp:
                raw, truncated = await _read_bounded(resp, MAX_RESPONSE_BYTES)
                return resp.status, raw, truncated
    except Exception as exc:
        circuit_breaker.record_failure()
        if logger is not None:
            safe_msg = _redact_secrets(str(exc), secrets)
            safe_url = _redact_secrets(url, secrets)
            logger.warning(f"[SnippetRouter] 请求判定接口失败 ({safe_url}): {safe_msg}")
        return None, b"", False


class JevBackend:
    """TypeSafe Jev (/v1/systemone) decision backend."""

    def __init__(
        self,
        config: RouterConfig,
        *,
        post_json: PostJsonFn | None = None,
        circuit_breaker: CircuitBreaker | None = None,
        logger: Any = None,
    ) -> None:
        self.config = config
        self._post_json = post_json
        self.circuit_breaker = circuit_breaker or CircuitBreaker(
            threshold=FAIL_THRESHOLD, cooldown_sec=FAIL_COOLDOWN_SEC
        )
        self.logger = logger

    def _secrets(self) -> tuple[str, ...]:
        return tuple(
            s
            for s in (self.config.typesafe_api_key, self.config.gemini_api_key)
            if s and s.strip()
        )

    async def decide(
        self,
        state_text: str,
        agents: Sequence[AgentConfig],
        media: Sequence[MediaBlock] = (),
    ) -> tuple[str, float]:
        del media  # Jev /v1/systemone is text-only
        api_key = self.config.typesafe_api_key.strip()
        if not api_key:
            return "", 0.0

        criteria: dict[str, str] = {}
        for agent in agents:
            name = agent.name.strip()
            if name and name not in criteria:
                desc = agent.desc.strip()
                criteria[name] = (desc or name)[:MAX_CRITERIA_DESC]

        if not criteria:
            return "", 0.0

        url = self.config.api_url
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        payload: dict[str, Any] = {
            "model": (self.config.jev_model or DEFAULT_JEV_MODEL).strip() or DEFAULT_JEV_MODEL,
            "state": state_text,
            "questions": {
                "agent": {
                    "type": "choice",
                    "instructions": _build_decision_instructions(self.config.custom_policies),
                    "criteria": criteria,
                }
            },
        }

        if self._post_json is not None:
            status, raw, truncated = await self._post_json(
                url, payload, headers, self.config.jev_timeout, api_key
            )
        else:
            status, raw, truncated = await _oneshot_post_json(
                url,
                payload,
                headers,
                self.config.jev_timeout,
                self._secrets(),
                self.circuit_breaker,
                self.logger,
            )

        if status is None:
            return "", 0.0

        secrets = self._secrets()
        if status != 200:
            body = _redact_secrets(raw[:200].decode("utf-8", "replace"), secrets)
            safe_url = _redact_secrets(url, secrets)
            if self.logger is not None:
                self.logger.warning(f"[SnippetRouter] Jev 返回非200 ({status}) {safe_url}: {body}")
            self.circuit_breaker.record_failure()
            return "", 0.0

        if truncated:
            safe_url = _redact_secrets(url, secrets)
            if self.logger is not None:
                self.logger.warning(
                    f"[SnippetRouter] Jev 响应超过 {MAX_RESPONSE_BYTES} 字节上限 ({safe_url})"
                )
            self.circuit_breaker.record_failure()
            return "", 0.0

        try:
            data = json.loads(raw)
        except Exception as exc:
            self.circuit_breaker.record_failure()
            if self.logger is not None:
                safe_msg = _redact_secrets(str(exc), secrets)
                self.logger.warning(f"[SnippetRouter] 解析 Jev JSON 失败: {safe_msg}")
            return "", 0.0

        if not isinstance(data, dict):
            self.circuit_breaker.record_failure()
            if self.logger is not None:
                self.logger.warning("[SnippetRouter] Jev 响应 JSON 非对象类型")
            return "", 0.0

        self.circuit_breaker.record_success()

        answers = data.get("answers")
        if not isinstance(answers, Mapping):
            return "", 0.0
        ans = answers.get("agent")
        if isinstance(ans, str):
            choice = ans.strip()
            return (choice, 1.0) if choice else ("", 0.0)
        if not isinstance(ans, Mapping):
            return "", 0.0

        raw_choice = ans.get("choice")
        if raw_choice is None or raw_choice == "":
            raw_choice = ans.get("value")
        choice = str(raw_choice or "").strip()
        if not choice:
            return "", 0.0
        return choice, _extract_confidence(ans)


class GeminiBackend:
    """Google Gemini Decision 1 (/v1beta/decisions) decision backend."""

    def __init__(
        self,
        config: RouterConfig,
        *,
        post_json: PostJsonFn | None = None,
        circuit_breaker: CircuitBreaker | None = None,
        logger: Any = None,
    ) -> None:
        self.config = config
        self._post_json = post_json
        self.circuit_breaker = circuit_breaker or CircuitBreaker(
            threshold=FAIL_THRESHOLD, cooldown_sec=FAIL_COOLDOWN_SEC
        )
        self.logger = logger

    def _secrets(self) -> tuple[str, ...]:
        return tuple(
            s
            for s in (self.config.gemini_api_key, self.config.typesafe_api_key)
            if s and s.strip()
        )

    def build_payload(
        self,
        state_text: str,
        agents: Sequence[AgentConfig],
        media: Sequence[MediaBlock] = (),
    ) -> tuple[dict[str, Any] | None, dict[str, str]]:
        """Build Gemini Decisions payload and option-key -> agent-name map."""
        capped = list(agents[:MAX_GEMINI_OPTIONS])
        if len(agents) > MAX_GEMINI_OPTIONS and self.logger is not None:
            self.logger.warning(
                f"[SnippetRouter] 代理数量超过 {MAX_GEMINI_OPTIONS}，"
                f"Gemini 后端只取前 {MAX_GEMINI_OPTIONS} 个"
            )

        criteria: dict[str, str] = {}
        key_map: dict[str, str] = {}
        for idx, agent in enumerate(capped):
            name = agent.name.strip()
            if not name:
                continue
            key = sanitize_gemini_option_key(name, idx, criteria)
            criteria[key] = (agent.desc.strip() or name)[:MAX_CRITERIA_DESC]
            key_map[key] = name

        if len(criteria) < 2:
            if self.logger is not None:
                self.logger.debug("[SnippetRouter] Gemini choice 至少需要 2 个候选代理，跳过判定")
            return None, {}

        input_value: Any = state_text
        if media:
            parts: list[dict[str, str]] = [{"type": "text", "text": state_text}]
            for block in media:
                btype = "audio" if block.mime_type.lower().startswith("audio/") else "image"
                parts.append(
                    {
                        "type": btype,
                        "mime_type": block.mime_type,
                        "data": block.data_b64,
                    }
                )
            input_value = parts

        model = (
            (self.config.gemini_model or DEFAULT_GEMINI_MODEL)
            .strip()
            .removeprefix("models/")
            .strip()
        ) or DEFAULT_GEMINI_MODEL

        payload: dict[str, Any] = {
            "model": model,
            "input": input_value,
            "questions": {
                "agent": {
                    "type": "choice",
                    "instructions": _build_decision_instructions(self.config.custom_policies),
                    "criteria": criteria,
                }
            },
        }
        return payload, key_map

    def parse_response(
        self,
        data: Mapping[str, Any],
        key_map: Mapping[str, str],
    ) -> tuple[str, float]:
        """Parse Gemini Decisions JSON payload and unmap option key back to agent name."""
        answers = data.get("answers")
        if not isinstance(answers, Mapping):
            return "", 0.0
        ans = answers.get("agent")
        if isinstance(ans, str):
            raw_choice = ans.strip()
            conf = 1.0
        elif isinstance(ans, Mapping):
            raw_choice_val = ans.get("choice")
            if raw_choice_val is None or raw_choice_val == "":
                raw_choice_val = ans.get("value")
            raw_choice = str(raw_choice_val or "").strip()
            conf = _extract_confidence(ans)
        else:
            return "", 0.0

        if not raw_choice:
            return "", 0.0

        choice = key_map.get(raw_choice)
        if choice is None and raw_choice in key_map.values():
            choice = raw_choice
        if not choice:
            return "", 0.0
        return choice, conf

    async def _send(
        self,
        url: str,
        payload: dict[str, Any],
        headers: dict[str, str],
        api_key: str,
    ) -> tuple[int | None, bytes, bool]:
        if self._post_json is not None:
            return await self._post_json(url, payload, headers, self.config.jev_timeout, api_key)
        return await _oneshot_post_json(
            url,
            payload,
            headers,
            self.config.jev_timeout,
            self._secrets(),
            self.circuit_breaker,
            self.logger,
        )

    async def decide(
        self,
        state_text: str,
        agents: Sequence[AgentConfig],
        media: Sequence[MediaBlock] = (),
    ) -> tuple[str, float]:
        api_key = self.config.gemini_api_key.strip()
        if not api_key:
            return "", 0.0

        payload, key_map = self.build_payload(state_text, agents, media)
        if payload is None:
            return "", 0.0

        url = self.config.gemini_api_url
        headers = {
            "x-goog-api-key": api_key,
            "Content-Type": "application/json",
        }
        status, raw, truncated = await self._send(url, payload, headers, api_key)

        if status == 400 and media:
            if self.logger is not None:
                self.logger.warning("[SnippetRouter] Gemini 拒绝了多模态输入(400)，改用纯文本重试")
            retry_payload, retry_key_map = self.build_payload(state_text, agents, ())
            if retry_payload is None:
                return "", 0.0
            key_map = retry_key_map
            status, raw, truncated = await self._send(url, retry_payload, headers, api_key)

        if status is None:
            return "", 0.0

        secrets = self._secrets()
        if status != 200:
            body = _redact_secrets(raw[:200].decode("utf-8", "replace"), secrets)
            safe_url = _redact_secrets(url, secrets)
            if self.logger is not None:
                self.logger.warning(
                    f"[SnippetRouter] Gemini Decisions 返回非200 ({status}) {safe_url}: {body}"
                )
            self.circuit_breaker.record_failure()
            return "", 0.0

        if truncated:
            safe_url = _redact_secrets(url, secrets)
            if self.logger is not None:
                self.logger.warning(
                    f"[SnippetRouter] Gemini 响应超过 {MAX_RESPONSE_BYTES} 字节上限 ({safe_url})"
                )
            self.circuit_breaker.record_failure()
            return "", 0.0

        try:
            data = json.loads(raw)
        except Exception as exc:
            self.circuit_breaker.record_failure()
            if self.logger is not None:
                safe_msg = _redact_secrets(str(exc), secrets)
                self.logger.warning(f"[SnippetRouter] 解析 Gemini JSON 失败: {safe_msg}")
            return "", 0.0

        if not isinstance(data, dict):
            self.circuit_breaker.record_failure()
            if self.logger is not None:
                self.logger.warning("[SnippetRouter] Gemini 响应 JSON 非对象类型")
            return "", 0.0

        self.circuit_breaker.record_success()

        prompt_feedback = data.get("prompt_feedback")
        if isinstance(prompt_feedback, Mapping):
            blocked = prompt_feedback.get("block_reason")
            if blocked:
                if self.logger is not None:
                    self.logger.warning(f"[SnippetRouter] Gemini 判定被拦截: {blocked}")
                return "", 0.0

        return self.parse_response(data, key_map)


class DecisionRouter:
    """High-level decision backend dispatcher with shared HTTP session, semaphore, and breaker."""

    def __init__(
        self,
        config: RouterConfig,
        *,
        circuit_breaker: CircuitBreaker | None = None,
        logger: Any = None,
    ) -> None:
        self.config = config
        self.circuit_breaker = circuit_breaker or CircuitBreaker(
            threshold=FAIL_THRESHOLD, cooldown_sec=FAIL_COOLDOWN_SEC
        )
        self.logger = logger

        self._session: aiohttp.ClientSession | None = None
        self._session_loop: asyncio.AbstractEventLoop | None = None
        self._session_lock: asyncio.Lock | None = None
        self._lock_loop: asyncio.AbstractEventLoop | None = None
        self._sem: asyncio.Semaphore | None = None
        self._sem_loop: asyncio.AbstractEventLoop | None = None

        self._jev_backend = JevBackend(
            config,
            post_json=self._post_json,
            circuit_breaker=self.circuit_breaker,
            logger=logger,
        )
        self._gemini_backend = GeminiBackend(
            config,
            post_json=self._post_json,
            circuit_breaker=self.circuit_breaker,
            logger=logger,
        )

    @property
    def breaker(self) -> CircuitBreaker:
        return self.circuit_breaker

    def _get_lock(self, loop: asyncio.AbstractEventLoop) -> asyncio.Lock:
        if self._session_lock is None or self._lock_loop is not loop:
            self._session_lock = asyncio.Lock()
            self._lock_loop = loop
        return self._session_lock

    def _get_semaphore(self, loop: asyncio.AbstractEventLoop) -> asyncio.Semaphore:
        if self._sem is None or self._sem_loop is not loop:
            self._sem = asyncio.Semaphore(self.config.max_concurrency)
            self._sem_loop = loop
        return self._sem

    async def _get_session(self, loop: asyncio.AbstractEventLoop) -> aiohttp.ClientSession:
        async with self._get_lock(loop):
            if (
                self._session is not None
                and not self._session.closed
                and self._session_loop is not loop
            ):
                try:
                    await self._session.close()
                except Exception:
                    pass
                self._session = None
                self._session_loop = None

            if self._session is None or self._session.closed:
                self._session = aiohttp.ClientSession()
                self._session_loop = loop
            return self._session

    async def close(self) -> None:
        """Close the underlying aiohttp ClientSession if open."""
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        if loop is not None:
            async with self._get_lock(loop):
                if self._session is not None and not self._session.closed:
                    await self._session.close()
                self._session = None
                self._session_loop = None
        elif self._session is not None and not self._session.closed:
            await self._session.close()
            self._session = None
            self._session_loop = None

    async def _post_json(
        self,
        url: str,
        payload: dict[str, Any],
        headers: dict[str, str],
        timeout_sec: float,
        api_key: str,
    ) -> tuple[int | None, bytes, bool]:
        loop = asyncio.get_running_loop()
        secrets = tuple(
            s
            for s in (api_key, self.config.typesafe_api_key, self.config.gemini_api_key)
            if s and s.strip()
        )
        try:
            async with self._get_semaphore(loop):
                session = await self._get_session(loop)
                timeout = aiohttp.ClientTimeout(total=timeout_sec)
                async with session.post(
                    url, json=payload, headers=headers, timeout=timeout
                ) as resp:
                    raw, truncated = await _read_bounded(resp, MAX_RESPONSE_BYTES)
                    return resp.status, raw, truncated
        except Exception as exc:
            self.circuit_breaker.record_failure()
            if self.logger is not None:
                safe_msg = _redact_secrets(str(exc), secrets)
                safe_url = _redact_secrets(url, secrets)
                self.logger.warning(f"[SnippetRouter] 请求判定接口失败 ({safe_url}): {safe_msg}")
            return None, b"", False

    async def decide(
        self,
        state_text: str,
        agents: Sequence[AgentConfig] | None = None,
        media: Sequence[MediaBlock] = (),
    ) -> tuple[str, float]:
        """Query the configured backend and return ``(agent_name, confidence)``."""
        target_agents = self.config.agents if agents is None else agents
        if not target_agents:
            return "", 0.0
        if self.circuit_breaker.is_open():
            return "", 0.0

        if self.config.decision_backend == "gemini":
            active_media = media if self.config.gemini_multimodal else ()
            return await self._gemini_backend.decide(state_text, target_agents, active_media)
        return await self._jev_backend.decide(state_text, target_agents, ())
