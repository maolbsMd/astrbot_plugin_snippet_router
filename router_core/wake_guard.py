"""Wake guard and routable-media checks for incoming message events."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

from .models import RouterConfig

_MEDIA_COMPONENT_NAMES = frozenset({"Image", "Record", "Audio"})


def _mro_names(obj: Any) -> tuple[str, ...]:
    cls = getattr(obj, "__class__", None)
    mro = getattr(cls, "__mro__", None)
    if mro is None:
        mro = type(obj).__mro__
    return tuple(c.__name__ for c in mro)


def _is_component_sequence(value: Any) -> bool:
    return isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray))


def _iter_event_components(event: Any) -> Sequence[Any] | None:
    msg_obj = getattr(event, "message_obj", None)
    comps = getattr(msg_obj, "message", None)
    if _is_component_sequence(comps):
        return comps
    get_messages = getattr(event, "get_messages", None)
    if callable(get_messages):
        try:
            fallback = get_messages()
        except Exception:
            return None
        if _is_component_sequence(fallback):
            return fallback
    return None


def _extract_message_str(event: Any) -> str:
    raw = getattr(event, "message_str", None)
    if isinstance(raw, str):
        return raw
    get_message_str = getattr(event, "get_message_str", None)
    if callable(get_message_str):
        try:
            fallback = get_message_str()
        except Exception:
            return ""
        if isinstance(fallback, str):
            return fallback
    return ""


def _normalize_wake_prefixes(wake_prefixes: Sequence[str] | str | None) -> tuple[str, ...]:
    if not wake_prefixes:
        return ()
    if isinstance(wake_prefixes, str):
        return (wake_prefixes,)
    if isinstance(wake_prefixes, (bytes, bytearray)) or not isinstance(wake_prefixes, Iterable):
        return ()
    return tuple(p for p in wake_prefixes if isinstance(p, str) and p)


def _extract_self_id(event: Any) -> str:
    get_self_id = getattr(event, "get_self_id", None)
    if callable(get_self_id):
        try:
            raw_id = get_self_id()
        except Exception:
            return ""
    else:
        raw_id = getattr(event, "self_id", None)
    if raw_id is None:
        return ""
    return str(raw_id).strip()


def _at_matches_self_or_all(comp: Any, self_id: str, *, allow_all: bool) -> bool:
    names = _mro_names(comp)
    if allow_all and "AtAll" in names:
        return True
    if "At" not in names:
        return False
    qq_val = getattr(comp, "qq", None)
    if qq_val is None:
        return False
    qq_str = str(qq_val).strip()
    if not qq_str:
        return False
    if allow_all and qq_str.lower() == "all":
        return True
    return bool(self_id) and qq_str == self_id


def has_routable_media(event: Any) -> bool:
    """Return True if the event or a 1-level Reply.chain contains Image, Record, or Audio."""
    comps = _iter_event_components(event)
    if comps is None:
        return False

    for comp in comps:
        names = _mro_names(comp)
        if any(name in _MEDIA_COMPONENT_NAMES for name in names):
            return True
        if "Reply" in names:
            chain = getattr(comp, "chain", None)
            if _is_component_sequence(chain):
                for sub in chain:
                    if any(name in _MEDIA_COMPONENT_NAMES for name in _mro_names(sub)):
                        return True
    return False


def addressed_to_bot(event: Any, wake_prefixes: Sequence[str] = ()) -> bool:
    """Return True if the event explicitly addresses the bot (@, @all, reply, or wake prefix)."""
    prefixes = _normalize_wake_prefixes(wake_prefixes)
    self_id = _extract_self_id(event)
    comps = _iter_event_components(event)

    plain_parts: list[str] = []
    if comps is not None:
        for comp in comps:
            if _at_matches_self_or_all(comp, self_id, allow_all=True):
                return True
            names = _mro_names(comp)
            if "Reply" in names:
                sender_id = getattr(comp, "sender_id", None)
                if self_id and sender_id is not None and str(sender_id).strip() == self_id:
                    return True
                chain = getattr(comp, "chain", None)
                if _is_component_sequence(chain):
                    for sub in chain:
                        if _at_matches_self_or_all(sub, self_id, allow_all=False):
                            return True
            if "Plain" in names:
                txt = getattr(comp, "text", None)
                if isinstance(txt, str) and txt:
                    plain_parts.append(txt)

    if not prefixes:
        return False

    text = "".join(plain_parts)
    if not text.strip():
        text = _extract_message_str(event)
    stripped = text.lstrip()
    return any(stripped.startswith(prefix) for prefix in prefixes)


def should_route(
    event: Any,
    config: RouterConfig,
    wake_prefixes: Sequence[str] = (),
) -> tuple[bool, str, bool]:
    """Determine whether an event should enter intent routing.

    Returns ``(should_route, user_msg, has_media)``.
    """
    user_msg = _extract_message_str(event).strip()
    has_media = has_routable_media(event)

    if not user_msg and not has_media:
        return False, user_msg, False

    if config.skip_commands and user_msg.startswith("/"):
        return False, user_msg, has_media

    is_private_fn = getattr(event, "is_private_chat", None)
    if callable(is_private_fn):
        try:
            if bool(is_private_fn()):
                return True, user_msg, has_media
        except Exception:
            return True, user_msg, has_media

    if not config.only_wake_in_group:
        return True, user_msg, has_media

    if not bool(getattr(event, "is_wake", False)):
        return False, user_msg, has_media

    if _iter_event_components(event) is None:
        return True, user_msg, has_media

    return addressed_to_bot(event, wake_prefixes), user_msg, has_media
