"""Persona resolution and cache-friendly temporary trailing-fragment injection."""

from __future__ import annotations

import inspect
from collections.abc import Iterable, Mapping
from typing import Any

def _get_text_part_cls() -> Any:
    try:
        from astrbot.core.agent.message import TextPart

        return TextPart
    except Exception:  # pragma: no cover - fallback for isolated unit tests
        return None


def _extract_prompt_field(obj: Any) -> str:
    if isinstance(obj, Mapping):
        for key in ("prompt", "system_prompt"):
            val = obj.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
        return ""
    for attr in ("system_prompt", "prompt"):
        val = getattr(obj, attr, None)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return ""


async def resolve_persona_prompt(
    context: Any,
    persona_id: str,
    logger: Any = None,
) -> str:
    """Resolve persona prompt via AstrBot >=4.24 PersonaManager or legacy config fallback."""
    pid = str(persona_id or "").strip()
    if not pid or context is None:
        return ""

    pm = getattr(context, "persona_manager", None)
    if pm is not None:
        # 1. Preferred async API on AstrBot >=4.24 PersonaManager
        get_persona = getattr(pm, "get_persona", None)
        if callable(get_persona):
            try:
                res = get_persona(pid)
                if inspect.isawaitable(res):
                    res = await res
                prompt = _extract_prompt_field(res)
                if prompt:
                    return prompt
            except Exception as exc:
                if logger is not None:
                    logger.debug(f"[SnippetRouter] persona_manager.get_persona({pid!r}) 未命中: {exc}")

        # 2. Sync v3 helper
        get_v3 = getattr(pm, "get_persona_v3_by_id", None)
        if callable(get_v3):
            try:
                v3 = get_v3(pid)
                prompt = _extract_prompt_field(v3)
                if prompt:
                    return prompt
            except Exception as exc:
                if logger is not None:
                    logger.debug(f"[SnippetRouter] get_persona_v3_by_id({pid!r}) 失败: {exc}")

        # 3. Direct personas dict/list inspection
        try:
            personas = getattr(pm, "personas", None)
            if isinstance(personas, Mapping) and pid in personas:
                prompt = _extract_prompt_field(personas[pid])
                if prompt:
                    return prompt
            elif isinstance(personas, list):
                for item in personas:
                    item_id = getattr(item, "persona_id", None) or getattr(item, "name", None)
                    if item_id == pid:
                        prompt = _extract_prompt_field(item)
                        if prompt:
                            return prompt
        except Exception as exc:
            if logger is not None:
                logger.debug(f"[SnippetRouter] persona_manager.personas 遍历失败: {exc}")

    # 4. Legacy config list fallback
    get_config = getattr(context, "get_config", None)
    if callable(get_config):
        try:
            cfg = get_config() or {}
            for entry in cfg.get("persona", []) or []:
                if isinstance(entry, Mapping) and (
                    entry.get("name") == pid or entry.get("persona_id") == pid
                ):
                    prompt = _extract_prompt_field(entry)
                    if prompt:
                        return prompt
        except Exception as exc:
            if logger is not None:
                logger.debug(f"[SnippetRouter] 配置人设读取失败: {exc}")

    return ""


def build_temp_snippet_text(
    agent_name: str,
    persona_prompt: str,
    extra_prompt: str,
) -> str:
    """Format resolved persona prompt and/or agent instructions into a single snippet block."""
    blocks: list[str] = []
    clean_persona = str(persona_prompt or "").strip()
    clean_extra = str(extra_prompt or "").strip()

    if clean_persona:
        blocks.append(f"# Sub-Agent Persona [{agent_name}]\n{clean_persona}")
    if clean_extra:
        blocks.append(f"# Sub-Agent Instructions\n{clean_extra}")

    return "\n\n".join(blocks)


def inject_temp_snippet(
    req: Any,
    snippet_text: str,
    *,
    logger: Any = None,
) -> bool:
    """Append *snippet_text* to ``req.extra_user_content_parts`` as a temporary ``TextPart``.

    Never modifies ``req.system_prompt``.
    """
    text = str(snippet_text or "").strip()
    if not text or req is None:
        return False

    text_part_cls = _get_text_part_cls()
    if text_part_cls is None:
        if logger is not None:
            logger.warning("[SnippetRouter] TextPart 不可用，跳过临时分片注入")
        return False

    part = text_part_cls(text=text)
    mark_as_temp = getattr(part, "mark_as_temp", None)
    if not callable(mark_as_temp):
        if logger is not None:
            logger.warning(
                "[SnippetRouter] 当前 AstrBot 版本不支持 TextPart.mark_as_temp()，跳过临时分片注入"
            )
        return False
    mark_as_temp()

    parts = getattr(req, "extra_user_content_parts", None)
    if parts is None:
        req.extra_user_content_parts = [part]
    elif isinstance(parts, list):
        parts.append(part)
    elif isinstance(parts, Iterable) and not isinstance(parts, (str, bytes, bytearray)):
        req.extra_user_content_parts = [*parts, part]
    else:
        req.extra_user_content_parts = [part]
    return True


def resolve_active_persona_id(event: Any, req: Any = None) -> str:
    """Resolve the active global/session persona id for the current request."""
    get_extra = getattr(event, "get_extra", None) if event is not None else None
    if callable(get_extra):
        try:
            trace_pid = get_extra("_trace_persona_id")
            if isinstance(trace_pid, str) and trace_pid.strip():
                return trace_pid.strip()
        except Exception:
            pass
    conv = getattr(req, "conversation", None) if req is not None else None
    conv_pid = getattr(conv, "persona_id", None) if conv is not None else None
    if isinstance(conv_pid, str) and conv_pid.strip():
        return conv_pid.strip()
    return ""


def replace_global_persona_in_system_prompt(
    req: Any,
    target_persona_prompt: str,
    current_persona_prompt: str = "",
    *,
    logger: Any = None,
) -> bool:
    """Surgically replace only AstrBot's persona block inside ``req.system_prompt``.

    Preserves surrounding memory/skills instructions. Returns ``False`` when the
    current persona block cannot be safely located so callers can fall back to
    trailing temporary snippet injection.
    """
    target = str(target_persona_prompt or "").strip()
    if not target or req is None:
        return False

    sys_prompt = getattr(req, "system_prompt", None)
    sys_str = sys_prompt if isinstance(sys_prompt, str) else ""
    cur = str(current_persona_prompt or "").strip()

    if cur:
        old_block = f"\n# Persona Instructions\n\n{current_persona_prompt}\n"
        if old_block in sys_str:
            req.system_prompt = sys_str.replace(
                old_block, f"\n# Persona Instructions\n\n{target}\n", 1
            )
            return True

        old_stripped = f"# Persona Instructions\n\n{cur}"
        if old_stripped in sys_str:
            req.system_prompt = sys_str.replace(
                old_stripped, f"# Persona Instructions\n\n{target}", 1
            )
            return True

        if cur in sys_str:
            req.system_prompt = sys_str.replace(cur, target, 1)
            return True

    if not sys_str.strip():
        req.system_prompt = f"\n# Persona Instructions\n\n{target}\n"
        return True

    if logger is not None:
        logger.warning(
            "[SnippetRouter] 未能在 system_prompt 中定位当前全局人设段落，"
            "自动回退为句末临时分片追加以保护其他插件注入"
        )
    return False


async def apply_route_persona_and_snippet(
    context: Any,
    event: Any,
    req: Any,
    decision: Any,
    *,
    logger: Any = None,
) -> str:
    """Apply route persona (with auto-dedup / optional global replacement) and extra instructions."""
    active_pid = resolve_active_persona_id(event, req)
    target_pid = str(getattr(decision, "persona_id", "") or "").strip()
    persona_prompt = ""
    dedup_skipped = False

    if target_pid:
        if active_pid and target_pid == active_pid:
            dedup_skipped = True
            if logger is not None:
                logger.debug(
                    f"[SnippetRouter] 路由人设与当前会话全局人设相同 ({active_pid})，跳过重复注入"
                )
        else:
            persona_prompt = await resolve_persona_prompt(
                context, target_pid, logger=logger
            )

    replaced = False
    if persona_prompt and getattr(decision, "replace_global_persona", False):
        current_prompt = (
            await resolve_persona_prompt(context, active_pid, logger=logger)
            if active_pid
            else ""
        )
        if current_prompt and current_prompt.strip() == persona_prompt.strip():
            dedup_skipped = True
            persona_prompt = ""
        else:
            replaced = replace_global_persona_in_system_prompt(
                req, persona_prompt, current_prompt, logger=logger
            )
            if replaced:
                persona_prompt = ""

    snippet = build_temp_snippet_text(
        str(getattr(decision, "agent_name", "") or ""),
        persona_prompt,
        str(getattr(decision, "system_prompt", "") or ""),
    )
    injected = inject_temp_snippet(req, snippet, logger=logger) if snippet else False

    if replaced and injected:
        return "replaced_and_injected"
    if replaced:
        return "replaced"
    if injected:
        return "injected"
    if dedup_skipped:
        return "dedup_skipped"
    return "none"
