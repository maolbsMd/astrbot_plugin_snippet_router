"""Provider preflight selection, per-agent runtime failover, and history repair."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from .constants import (
    EXTRA_EFFECTIVE_PROVIDER,
    EXTRA_FAILOVER_TEXT,
    EXTRA_SELECTED_PROVIDER,
)
from .models import RouteDecision

def _get_text_part_cls() -> Any:
    try:
        from astrbot.core.agent.message import TextPart

        return TextPart
    except Exception:  # pragma: no cover
        return None


def provider_chain(primary: str, fallbacks: Sequence[str] = ()) -> list[str]:
    """Return deduplicated, order-preserving ``[primary, *fallbacks]`` provider ID chain."""
    chain: list[str] = []
    seen: set[str] = set()
    for raw in (primary, *fallbacks):
        pid = str(raw or "").strip()
        if pid and pid not in seen:
            seen.add(pid)
            chain.append(pid)
    return chain


def get_provider(context: Any, provider_id: str, logger: Any = None) -> Any:
    """Safely look up a provider instance by ID from AstrBot Context."""
    if not provider_id or context is None:
        return None
    try:
        return context.get_provider_by_id(provider_id)
    except Exception as exc:
        if logger is not None:
            logger.debug(f"[SnippetRouter] provider 解析失败 {provider_id}: {exc}")
        return None


def resolve_preflight_provider(
    context: Any,
    primary: str,
    fallbacks: Sequence[str] = (),
    logger: Any = None,
) -> str:
    """Select the first available provider ID in ``[primary, *fallbacks]``.

    Returns empty string when no configured provider is available (keep session default).
    """
    chain = provider_chain(primary, fallbacks)
    for pid in chain:
        if get_provider(context, pid, logger=logger) is not None:
            if chain[0] and pid != chain[0] and logger is not None:
                logger.info(f"[SnippetRouter] 首选 provider {chain[0]} 不可用，回退到 {pid}")
            return pid

    if chain and logger is not None:
        logger.warning(
            f"[SnippetRouter] 所有 provider 都不可用 ({', '.join(chain)})，本轮沿用当前会话模型"
        )
    return ""


async def attempt_failover(
    context: Any,
    event: Any,
    req: Any,
    resp: Any,
    decision: RouteDecision,
    *,
    logger: Any = None,
) -> str | None:
    """Retry remaining fallback providers when primary LLM response has ``role == 'err'``.

    Replaces *resp* in place on success and returns the recovered completion text.
    """
    if getattr(resp, "role", "") != "err":
        return None
    if event.get_extra(EXTRA_FAILOVER_TEXT):
        return None
    if req is None:
        return None

    current = str(
        event.get_extra(EXTRA_SELECTED_PROVIDER) or decision.provider_id or ""
    ).strip()
    chain = [
        pid
        for pid in provider_chain(decision.provider_id, decision.fallback_provider_ids)
        if pid != current
    ]
    if not chain:
        return None

    raw_prompt = getattr(req, "prompt", None)
    image_urls = getattr(req, "image_urls", None) or None
    audio_urls = getattr(req, "audio_urls", None) or None
    extra_parts = getattr(req, "extra_user_content_parts", None) or None
    if raw_prompt is not None:
        prompt_arg: str | None = raw_prompt
    elif image_urls or audio_urls or extra_parts:
        prompt_arg = ""
    else:
        prompt_arg = None

    for pid in chain:
        provider = get_provider(context, pid, logger=logger)
        if provider is None:
            continue
        try:
            call_kwargs: dict[str, Any] = {
                "prompt": prompt_arg,
                "contexts": getattr(req, "contexts", None),
                "system_prompt": getattr(req, "system_prompt", None) or None,
                "session_id": getattr(req, "session_id", None),
                "image_urls": image_urls,
                "audio_urls": audio_urls,
                "func_tool": None,
                "request_max_retries": 2,
            }
            if extra_parts:
                call_kwargs["extra_user_content_parts"] = list(extra_parts)
            fb = await provider.text_chat(**call_kwargs)
        except Exception as exc:
            if logger is not None:
                logger.warning(f"[SnippetRouter] 兜底 provider {pid} 调用失败: {exc}")
            continue

        text = str(getattr(fb, "completion_text", "") or "").strip()
        if getattr(fb, "role", "") == "err" or not text:
            continue

        resp.role = "assistant"
        resp.completion_text = text
        resp.tools_call_args = []
        resp.tools_call_name = []
        resp.tools_call_ids = []
        if hasattr(resp, "tools_call_extra_content"):
            resp.tools_call_extra_content = {}
        event.set_extra(EXTRA_FAILOVER_TEXT, text)
        event.set_extra(EXTRA_EFFECTIVE_PROVIDER, pid)
        if logger is not None:
            logger.info(
                f"[SnippetRouter] provider {current or '沿用'} 调用失败，已切换兜底 {pid}"
            )
        return text

    if logger is not None:
        logger.warning("[SnippetRouter] 首选与兜底 provider 均失败，保留原始错误")
    return None


def repair_history_after_failover(
    run_context: Any,
    failover_text: str,
    *,
    logger: Any = None,
) -> bool:
    """Replace the trailing assistant error message in ``run_context.messages`` after failover."""
    text = str(failover_text or "").strip()
    if not text or run_context is None:
        return False
    try:
        messages = getattr(run_context, "messages", None)
        if not messages:
            return False
        last = messages[-1]
        if getattr(last, "role", "") != "assistant":
            return False
        text_part_cls = _get_text_part_cls()
        if isinstance(getattr(last, "content", None), list) and text_part_cls is not None:
            last.content = [text_part_cls(text=text)]
        else:
            last.content = text
        if getattr(last, "tool_calls", None) is not None:
            last.tool_calls = None
        return True
    except Exception as exc:
        if logger is not None:
            logger.debug(f"[SnippetRouter] 修正对话历史失败: {exc}")
        return False
