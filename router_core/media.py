"""Bounded, SSRF-safe multimodal media collector for routing decisions."""

from __future__ import annotations

import asyncio
import base64
import binascii
import inspect
import math
import mimetypes
import os
import stat
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit
from urllib.request import url2pathname

from .constants import MAX_MEDIA_BLOCKS, MAX_MEDIA_TOTAL_BYTES
from .models import MediaBlock
from .wake_guard import _is_component_sequence, _iter_event_components, _mro_names

_MEDIA_KIND_BY_NAME = {
    "Image": "image",
    "Record": "audio",
    "Audio": "audio",
}

_EXT_MIME_OVERRIDES: dict[str, str] = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".bmp": "image/bmp",
    ".wav": "audio/wav",
    ".mp3": "audio/mpeg",
    ".ogg": "audio/ogg",
    ".opus": "audio/opus",
    ".amr": "audio/amr",
    ".flac": "audio/flac",
    ".silk": "audio/silk",
    ".m4a": "audio/mp4",
    ".aac": "audio/aac",
}


def _default_mime(kind: str) -> str:
    return "image/jpeg" if kind == "image" else "audio/wav"


def _guess_mime(path_str: str, kind: str) -> str:
    prefix = f"{kind}/"
    ext = Path(path_str).suffix.lower()
    override = _EXT_MIME_OVERRIDES.get(ext)
    if override and override.startswith(prefix):
        return override
    guessed = mimetypes.guess_type(path_str)[0]
    if guessed and guessed.lower().startswith(prefix):
        return guessed.lower()
    return _default_mime(kind)


def _component_kind(comp: Any) -> str | None:
    for name in _mro_names(comp):
        kind = _MEDIA_KIND_BY_NAME.get(name)
        if kind is not None:
            return kind
    return None


def _is_http_url(ref: str) -> bool:
    lowered = ref.strip().lower()
    return lowered.startswith("http://") or lowered.startswith("https://")


def _file_uri_to_path(uri: str) -> str | None:
    try:
        parsed = urlsplit(uri)
    except Exception:
        return None
    if parsed.scheme.lower() != "file":
        return None
    if parsed.netloc and parsed.netloc.lower() != "localhost":
        return None
    if not parsed.path:
        return None
    try:
        return url2pathname(parsed.path)
    except Exception:
        return None


def _parse_data_uri(
    uri: str,
    kind: str,
    max_bytes: int,
    logger: Any = None,
) -> MediaBlock | None:
    header, sep, payload = uri.partition(",")
    if not sep or not header.lower().startswith("data:"):
        return None

    tokens = [tok.strip().lower() for tok in header[5:].split(";")]
    if "base64" not in tokens:
        if logger is not None:
            logger.debug("[SnippetRouter] data URI 缺少 ;base64 标记，跳过")
        return None

    b64_clean = "".join(payload.split())
    if not b64_clean:
        return None

    # Pre-check minimum possible decoded length before allocating decode buffer.
    min_decoded = (len(b64_clean) * 3) // 4 - 3
    if min_decoded > max_bytes:
        if logger is not None:
            logger.debug("[SnippetRouter] data URI 超过单文件上限，跳过")
        return None

    try:
        raw = base64.b64decode(b64_clean, validate=True)
    except (binascii.Error, ValueError):
        if logger is not None:
            logger.debug("[SnippetRouter] data URI base64 解码失败，跳过")
        return None

    size_bytes = len(raw)
    if size_bytes <= 0 or size_bytes > max_bytes:
        if logger is not None:
            logger.debug("[SnippetRouter] data URI 为空或超过单文件上限，跳过")
        return None

    raw_mime = tokens[0] if tokens else ""
    mime = raw_mime if raw_mime.startswith(f"{kind}/") else _default_mime(kind)
    canonical_b64 = base64.b64encode(raw).decode("ascii")
    return MediaBlock(mime_type=mime, data_b64=canonical_b64, size_bytes=size_bytes)


def _stat_and_read_sync(path_str: str, max_bytes: int) -> tuple[bytes | None, str]:
    p = Path(path_str)
    try:
        st = p.stat()
    except OSError as exc:
        return None, f"stat_error:{exc}"
    if not stat.S_ISREG(st.st_mode):
        return None, "not_regular"
    if st.st_size <= 0 or st.st_size > max_bytes:
        return None, "size_out_of_bounds"
    try:
        raw = p.read_bytes()
    except OSError as exc:
        return None, f"read_error:{exc}"
    if not raw or len(raw) > max_bytes:
        return None, "size_out_of_bounds"
    return raw, "ok"


async def _read_local_file(
    path_str: str,
    kind: str,
    max_bytes: int,
    logger: Any = None,
) -> MediaBlock | None:
    if not path_str:
        return None
    raw, status = await asyncio.to_thread(_stat_and_read_sync, path_str, max_bytes)
    if raw is None:
        if logger is not None:
            logger.debug(f"[SnippetRouter] 跳过本地媒体 ({status}): {path_str}")
        return None
    mime = _guess_mime(path_str, kind)
    data_b64 = base64.b64encode(raw).decode("ascii")
    return MediaBlock(mime_type=mime, data_b64=data_b64, size_bytes=len(raw))


async def _local_path_exists(path_str: str) -> bool:
    return await asyncio.to_thread(os.path.exists, path_str)


def _get_str_attr(comp: Any, name: str) -> str:
    val = getattr(comp, name, None)
    return val.strip() if isinstance(val, str) else ""


async def _resolve_component(
    comp: Any,
    kind: str,
    max_bytes: int,
    logger: Any = None,
) -> MediaBlock | None:
    url_ref = _get_str_attr(comp, "url")
    file_ref = _get_str_attr(comp, "file")
    path_ref = _get_str_attr(comp, "path")

    # 1. Inline data: URI (avoid writing temp files or invoking ffmpeg)
    for ref in (url_ref, file_ref, path_ref):
        if ref and ref.lower().startswith("data:"):
            return _parse_data_uri(ref, kind, max_bytes, logger)

    # 2. Existing local file or file:// URI (avoid ffmpeg/MediaResolver side effects)
    for ref in (path_ref, file_ref, url_ref):
        if not ref or _is_http_url(ref):
            continue
        candidate = _file_uri_to_path(ref) if ref.lower().startswith("file://") else ref
        if candidate and await _local_path_exists(candidate):
            return await _read_local_file(candidate, kind, max_bytes, logger)

    # 3. SSRF guard: never invoke convert_to_file_path() when remote HTTP(S) URLs are present
    non_empty_refs = [ref for ref in (url_ref, file_ref, path_ref) if ref]
    if non_empty_refs and all(_is_http_url(ref) for ref in non_empty_refs):
        if logger is not None:
            logger.debug("[SnippetRouter] 媒体仍是远程 URL，跳过多模态判定")
        return None
    if _is_http_url(url_ref) or _is_http_url(file_ref):
        if logger is not None:
            logger.debug("[SnippetRouter] 媒体包含远程 URL 且本地文件不存在，跳过多模态判定")
        return None

    # 4. Fallback to component.convert_to_file_path()
    convert = getattr(comp, "convert_to_file_path", None)
    if not callable(convert):
        return None
    try:
        converted = convert()
        if inspect.isawaitable(converted):
            converted = await converted
    except Exception as exc:
        if logger is not None:
            logger.debug(f"[SnippetRouter] 媒体转换失败(忽略): {exc}")
        return None

    resolved = str(converted or "").strip() if isinstance(converted, (str, os.PathLike)) else ""
    if not resolved:
        return None
    if _is_http_url(resolved):
        if logger is not None:
            logger.debug("[SnippetRouter] 媒体转换返回远程 URL，跳过多模态判定")
        return None
    if resolved.lower().startswith("data:"):
        return _parse_data_uri(resolved, kind, max_bytes, logger)
    if resolved.lower().startswith("file://"):
        local_path = _file_uri_to_path(resolved)
        if not local_path:
            return None
        return await _read_local_file(local_path, kind, max_bytes, logger)
    return await _read_local_file(resolved, kind, max_bytes, logger)


async def collect_media(
    event: Any,
    enabled: bool,
    max_mb: float,
    logger: Any = None,
) -> list[MediaBlock]:
    """Collect up to MAX_MEDIA_BLOCKS bounded MediaBlocks from an event and 1-level Reply.chain."""
    if not enabled or isinstance(max_mb, bool):
        return []
    try:
        max_mb_val = float(max_mb)
    except (TypeError, ValueError, OverflowError):
        return []
    if not math.isfinite(max_mb_val) or max_mb_val <= 0.0:
        return []

    max_bytes = int(max_mb_val * 1024 * 1024)
    if max_bytes <= 0:
        return []

    comps = _iter_event_components(event)
    if comps is None:
        return []

    expanded: list[Any] = []
    for comp in comps:
        expanded.append(comp)
        if "Reply" in _mro_names(comp):
            chain = getattr(comp, "chain", None)
            if _is_component_sequence(chain):
                expanded.extend(chain)

    blocks: list[MediaBlock] = []
    total_bytes = 0
    for comp in expanded:
        if len(blocks) >= MAX_MEDIA_BLOCKS:
            break
        kind = _component_kind(comp)
        if kind is None:
            continue
        block = await _resolve_component(comp, kind, max_bytes, logger)
        if block is None:
            continue
        if total_bytes + block.size_bytes > MAX_MEDIA_TOTAL_BYTES:
            if logger is not None:
                logger.debug("[SnippetRouter] 媒体总量超过上限，停止收集")
            break
        blocks.append(block)
        total_bytes += block.size_bytes

    if blocks and logger is not None:
        logger.debug(
            f"[SnippetRouter] 多模态判定附带 {len(blocks)} 个媒体块"
            f"（{total_bytes / 1024 / 1024:.1f}MB）"
        )
    return blocks
