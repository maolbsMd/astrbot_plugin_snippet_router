"""Pure-Python configuration normalization and saved profile store."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import threading
import uuid
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import _parse_bool, _parse_float, _parse_int, _parse_string_list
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

CONFIG_SCHEMA_KEYS: tuple[str, ...] = (
    "decision_backend",
    "typesafe_api_key",
    "api_url",
    "allow_insecure_http",
    "jev_model",
    "gemini_api_key",
    "gemini_model",
    "gemini_api_url",
    "gemini_multimodal",
    "media_max_mb",
    "jev_timeout",
    "min_confidence",
    "share_context_with_jev",
    "skip_commands",
    "only_wake_in_group",
    "history_rounds",
    "max_concurrency",
    "default_cache_ttl_sec",
    "provider_cache_ttl",
    "recent_route_window",
    "custom_policies",
    "agents",
)

SECRET_CONFIG_KEYS: tuple[str, ...] = (
    "typesafe_api_key",
    "gemini_api_key",
)

PROFILE_EXPORT_FORMAT = "snippet_router_profile_v1"


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _clean_text(value: Any, default: str = "") -> str:
    if value is None:
        return default
    return str(value).strip()


def normalize_agent_dict(item: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize a single agent entry into AstrBot template_list shape."""
    inner = item.get("agent")
    src: Mapping[str, Any] = inner if isinstance(inner, Mapping) else item

    mode = _clean_text(src.get("tool_filter_mode"), DEFAULT_TOOL_FILTER_MODE).lower()
    if mode not in VALID_TOOL_FILTER_MODES:
        mode = DEFAULT_TOOL_FILTER_MODE

    if "tools" in src and src.get("tools") is not None:
        tools = list(_parse_string_list(src.get("tools"), deduplicate=False))
    else:
        tools = ["*"]

    return {
        "__template_key": "agent",
        "name": _clean_text(src.get("name")),
        "desc": _clean_text(src.get("desc")),
        "persona_id": _clean_text(src.get("persona_id")),
        "replace_global_persona": _parse_bool(src, "replace_global_persona", False),
        "provider_id": _clean_text(src.get("provider_id")),
        "fallback_provider_ids": list(
            _parse_string_list(src.get("fallback_provider_ids"), deduplicate=True)
        ),
        "system_prompt": _clean_text(src.get("system_prompt")),
        "tool_filter_mode": mode,
        "tools": tools,
    }


def normalize_provider_ttl_dict(item: Mapping[str, Any]) -> dict[str, Any] | None:
    """Normalize a single provider_cache_ttl entry into AstrBot template_list shape."""
    inner = item.get("provider_ttl")
    src: Mapping[str, Any] = inner if isinstance(inner, Mapping) else item
    pid = _clean_text(src.get("provider_id"))
    if not pid:
        return None
    ttl = _parse_int(src, "ttl_sec", 14400, MIN_CACHE_TTL_SEC, MAX_CACHE_TTL_SEC)
    return {
        "__template_key": "provider_ttl",
        "provider_id": pid,
        "ttl_sec": int(ttl),
    }


def _normalize_provider_cache_ttl_list(raw: Any) -> list[dict[str, Any]]:
    entries: dict[str, dict[str, Any]] = {}
    if isinstance(raw, Mapping):
        for k, v in raw.items():
            pid = _clean_text(k)
            if not pid:
                continue
            ttl = _parse_int({"ttl_sec": v}, "ttl_sec", 14400, MIN_CACHE_TTL_SEC, MAX_CACHE_TTL_SEC)
            entries[pid] = {
                "__template_key": "provider_ttl",
                "provider_id": pid,
                "ttl_sec": int(ttl),
            }
    elif isinstance(raw, Sequence) and not isinstance(raw, (str, bytes, bytearray)):
        for item in raw:
            if isinstance(item, Mapping):
                norm = normalize_provider_ttl_dict(item)
                if norm is not None:
                    entries[norm["provider_id"]] = norm
            elif isinstance(item, str) and "=" in item:
                left, right = item.split("=", 1)
                pid = left.strip()
                if not pid:
                    continue
                ttl = _parse_int(
                    {"ttl_sec": right.strip()},
                    "ttl_sec",
                    14400,
                    MIN_CACHE_TTL_SEC,
                    MAX_CACHE_TTL_SEC,
                )
                entries[pid] = {
                    "__template_key": "provider_ttl",
                    "provider_id": pid,
                    "ttl_sec": int(ttl),
                }
    return list(entries.values())


def _normalize_history_rounds_value(data: Mapping[str, Any]) -> int:
    val = data.get("history_rounds", DEFAULT_HISTORY_ROUNDS)
    if val is None or isinstance(val, bool):
        return DEFAULT_HISTORY_ROUNDS
    try:
        n = int(val)
    except (TypeError, ValueError, OverflowError):
        return DEFAULT_HISTORY_ROUNDS
    if n < 0:
        return -1
    return min(n, MAX_HISTORY_ROUNDS)


def _normalize_custom_policies_list(raw: Any) -> list[str]:
    if isinstance(raw, str):
        cleaned = raw.strip()
        return [cleaned] if cleaned else []
    if isinstance(raw, Sequence) and not isinstance(raw, (bytes, bytearray)):
        return [
            entry.strip()
            for entry in raw
            if isinstance(entry, str) and entry.strip()
        ]
    return []


def _normalize_agents_list(raw: Any, *, strict_agents: bool) -> list[dict[str, Any]]:
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes, bytearray)):
        return []
    result: list[dict[str, Any]] = []
    seen: set[str] = set()
    for idx, item in enumerate(raw):
        if not isinstance(item, Mapping):
            continue
        norm = normalize_agent_dict(item)
        name = norm["name"]
        if not name:
            if strict_agents:
                raise ValueError(f"第 {idx + 1} 条路由的代理唯一标识（name）不能为空")
            continue
        if name in seen:
            if strict_agents:
                raise ValueError(f"代理唯一标识（name）重复: {name}")
            continue
        seen.add(name)
        result.append(norm)
    return result


def normalize_config_dict(
    raw: Mapping[str, Any] | None,
    *,
    include_secrets: bool = True,
    fallback_secrets: Mapping[str, Any] | None = None,
    strict_agents: bool = False,
) -> dict[str, Any]:
    """Normalize a raw plugin config dict into canonical AstrBot-compatible shape."""
    data: Mapping[str, Any] = raw if isinstance(raw, Mapping) else {}

    backend = _clean_text(data.get("decision_backend"), DEFAULT_BACKEND).lower()
    if backend not in VALID_BACKENDS:
        backend = DEFAULT_BACKEND

    api_url = _clean_text(data.get("api_url"), DEFAULT_JEV_URL) or DEFAULT_JEV_URL
    jev_model = _clean_text(data.get("jev_model"), DEFAULT_JEV_MODEL) or DEFAULT_JEV_MODEL
    gemini_api_url = (
        _clean_text(data.get("gemini_api_url"), DEFAULT_GEMINI_URL) or DEFAULT_GEMINI_URL
    )
    gemini_model = (
        _clean_text(data.get("gemini_model"), DEFAULT_GEMINI_MODEL).removeprefix("models/")
        or DEFAULT_GEMINI_MODEL
    )

    typesafe_key = ""
    gemini_key = ""
    if include_secrets:
        typesafe_key = _clean_text(data.get("typesafe_api_key"))
        gemini_key = _clean_text(data.get("gemini_api_key"))
        if isinstance(fallback_secrets, Mapping):
            if not typesafe_key:
                typesafe_key = _clean_text(fallback_secrets.get("typesafe_api_key"))
            if not gemini_key:
                gemini_key = _clean_text(fallback_secrets.get("gemini_api_key"))

    return {
        "decision_backend": backend,
        "typesafe_api_key": typesafe_key,
        "api_url": api_url,
        "allow_insecure_http": _parse_bool(data, "allow_insecure_http", False),
        "jev_model": jev_model,
        "gemini_api_key": gemini_key,
        "gemini_model": gemini_model,
        "gemini_api_url": gemini_api_url,
        "gemini_multimodal": _parse_bool(data, "gemini_multimodal", True),
        "media_max_mb": float(
            _parse_float(
                data, "media_max_mb", DEFAULT_MEDIA_MAX_MB, MIN_MEDIA_MAX_MB, MAX_MEDIA_MAX_MB
            )
        ),
        "jev_timeout": float(
            _parse_float(
                data, "jev_timeout", DEFAULT_JEV_TIMEOUT, MIN_JEV_TIMEOUT, MAX_JEV_TIMEOUT
            )
        ),
        "min_confidence": float(
            _parse_float(
                data, "min_confidence", DEFAULT_MIN_CONFIDENCE, MIN_CONFIDENCE, MAX_CONFIDENCE
            )
        ),
        "share_context_with_jev": _parse_bool(data, "share_context_with_jev", False),
        "skip_commands": _parse_bool(data, "skip_commands", True),
        "only_wake_in_group": _parse_bool(data, "only_wake_in_group", True),
        "history_rounds": int(_normalize_history_rounds_value(data)),
        "max_concurrency": int(
            _parse_int(
                data,
                "max_concurrency",
                DEFAULT_MAX_CONCURRENCY,
                MIN_MAX_CONCURRENCY,
                MAX_MAX_CONCURRENCY,
            )
        ),
        "default_cache_ttl_sec": int(
            _parse_int(
                data,
                "default_cache_ttl_sec",
                DEFAULT_CACHE_TTL_SEC,
                MIN_CACHE_TTL_SEC,
                MAX_CACHE_TTL_SEC,
            )
        ),
        "provider_cache_ttl": _normalize_provider_cache_ttl_list(
            data.get("provider_cache_ttl")
        ),
        "recent_route_window": int(
            _parse_int(
                data,
                "recent_route_window",
                DEFAULT_RECENT_ROUTE_WINDOW,
                MIN_RECENT_ROUTE_WINDOW,
                MAX_RECENT_ROUTE_WINDOW,
            )
        ),
        "custom_policies": _normalize_custom_policies_list(data.get("custom_policies")),
        "agents": _normalize_agents_list(data.get("agents"), strict_agents=strict_agents),
    }


def config_fingerprint(
    raw: Mapping[str, Any] | None,
    *,
    ignore_secrets: bool = True,
) -> str:
    """Compute a deterministic SHA-256 fingerprint for normalized plugin configuration."""
    normalized = normalize_config_dict(raw, include_secrets=not ignore_secrets)
    payload = json.dumps(normalized, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _profile_summary(record: Mapping[str, Any]) -> dict[str, Any]:
    cfg = record.get("config")
    cfg_map = cfg if isinstance(cfg, Mapping) else {}
    agents = cfg_map.get("agents")
    agent_count = len(agents) if isinstance(agents, list) else 0
    return {
        "id": str(record.get("id") or ""),
        "name": str(record.get("name") or ""),
        "description": str(record.get("description") or ""),
        "include_secrets": bool(record.get("include_secrets", False)),
        "created_at": str(record.get("created_at") or ""),
        "updated_at": str(record.get("updated_at") or ""),
        "agent_count": agent_count,
        "decision_backend": str(cfg_map.get("decision_backend") or DEFAULT_BACKEND),
        "config_fingerprint": config_fingerprint(cfg_map, ignore_secrets=True),
    }


class ProfileStore:
    """Thread-safe, atomically persisted store for named router configuration profiles."""

    def __init__(self, storage_path: str | Path) -> None:
        self._path = Path(storage_path)
        self._lock = threading.RLock()

    @property
    def path(self) -> Path:
        return self._path

    def _read_doc(self) -> dict[str, Any]:
        if not self._path.is_file():
            return {"version": 1, "active_profile_id": None, "profiles": []}
        try:
            raw = self._path.read_text(encoding="utf-8")
            doc = json.loads(raw)
        except Exception:
            return {"version": 1, "active_profile_id": None, "profiles": []}
        if not isinstance(doc, Mapping):
            return {"version": 1, "active_profile_id": None, "profiles": []}
        profiles_raw = doc.get("profiles")
        profiles: list[dict[str, Any]] = []
        if isinstance(profiles_raw, list):
            for entry in profiles_raw:
                if not isinstance(entry, Mapping):
                    continue
                pid = _clean_text(entry.get("id"))
                name = _clean_text(entry.get("name"))
                if not pid or not name:
                    continue
                inc_secrets = bool(entry.get("include_secrets", False))
                cfg = normalize_config_dict(
                    entry.get("config") if isinstance(entry.get("config"), Mapping) else {},
                    include_secrets=inc_secrets,
                )
                profiles.append(
                    {
                        "id": pid,
                        "name": name,
                        "description": _clean_text(entry.get("description")),
                        "include_secrets": inc_secrets,
                        "created_at": _clean_text(entry.get("created_at")) or _utc_now_iso(),
                        "updated_at": _clean_text(entry.get("updated_at")) or _utc_now_iso(),
                        "config": cfg,
                    }
                )
        active_id = _clean_text(doc.get("active_profile_id")) or None
        if active_id and not any(p["id"] == active_id for p in profiles):
            active_id = None
        return {"version": 1, "active_profile_id": active_id, "profiles": profiles}

    def _write_doc(self, doc: Mapping[str, Any]) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        fd, temp_path = tempfile.mkstemp(
            dir=str(self._path.parent),
            prefix=f".{self._path.name}.",
            suffix=".tmp",
        )
        replaced = False
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(doc, fh, indent=2, ensure_ascii=False)
                fh.write("\n")
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(temp_path, self._path)
            replaced = True
        finally:
            if not replaced:
                try:
                    os.unlink(temp_path)
                except OSError:
                    pass

    def list_profiles(self) -> tuple[str | None, list[dict[str, Any]]]:
        with self._lock:
            doc = self._read_doc()
            return doc["active_profile_id"], [_profile_summary(p) for p in doc["profiles"]]

    def get_profile(self, profile_id: str) -> dict[str, Any] | None:
        pid = _clean_text(profile_id)
        if not pid:
            return None
        with self._lock:
            doc = self._read_doc()
            for item in doc["profiles"]:
                if item["id"] == pid:
                    return dict(item)
        return None

    def save_profile(
        self,
        *,
        name: str,
        config: Mapping[str, Any],
        description: str = "",
        profile_id: str | None = None,
        include_secrets: bool = False,
        set_active: bool = True,
    ) -> dict[str, Any]:
        clean_name = _clean_text(name)
        if not clean_name:
            raise ValueError("配置方案名称不能为空")
        clean_desc = _clean_text(description)
        normalized = normalize_config_dict(
            config,
            include_secrets=bool(include_secrets),
            strict_agents=True,
        )
        now = _utc_now_iso()

        with self._lock:
            doc = self._read_doc()
            profiles: list[dict[str, Any]] = doc["profiles"]
            target_id = _clean_text(profile_id)
            target_idx: int | None = None
            if target_id:
                for idx, item in enumerate(profiles):
                    if item["id"] == target_id:
                        target_idx = idx
                        break

            if target_idx is not None:
                existing = profiles[target_idx]
                record = {
                    "id": existing["id"],
                    "name": clean_name,
                    "description": clean_desc,
                    "include_secrets": bool(include_secrets),
                    "created_at": existing["created_at"],
                    "updated_at": now,
                    "config": normalized,
                }
                profiles[target_idx] = record
            else:
                record = {
                    "id": f"prof_{uuid.uuid4().hex[:12]}",
                    "name": clean_name,
                    "description": clean_desc,
                    "include_secrets": bool(include_secrets),
                    "created_at": now,
                    "updated_at": now,
                    "config": normalized,
                }
                profiles.append(record)

            if set_active:
                doc["active_profile_id"] = record["id"]
            self._write_doc(doc)
            return dict(record)

    def rename_profile(
        self,
        profile_id: str,
        *,
        name: str,
        description: str = "",
    ) -> dict[str, Any]:
        pid = _clean_text(profile_id)
        clean_name = _clean_text(name)
        if not pid:
            raise ValueError("缺少配置方案 ID")
        if not clean_name:
            raise ValueError("配置方案名称不能为空")

        with self._lock:
            doc = self._read_doc()
            for item in doc["profiles"]:
                if item["id"] == pid:
                    item["name"] = clean_name
                    item["description"] = _clean_text(description)
                    item["updated_at"] = _utc_now_iso()
                    self._write_doc(doc)
                    return dict(item)
        raise KeyError(f"未找到配置方案: {pid}")

    def duplicate_profile(
        self,
        profile_id: str,
        *,
        new_name: str = "",
    ) -> dict[str, Any]:
        pid = _clean_text(profile_id)
        if not pid:
            raise ValueError("缺少配置方案 ID")

        with self._lock:
            doc = self._read_doc()
            source = next((p for p in doc["profiles"] if p["id"] == pid), None)
            if source is None:
                raise KeyError(f"未找到配置方案: {pid}")

            existing_names = {p["name"] for p in doc["profiles"]}
            candidate = _clean_text(new_name)
            if not candidate:
                base = f"{source['name']} 副本"
                candidate = base
                suffix = 2
                while candidate in existing_names:
                    candidate = f"{base} {suffix}"
                    suffix += 1

            now = _utc_now_iso()
            copy_record = {
                "id": f"prof_{uuid.uuid4().hex[:12]}",
                "name": candidate,
                "description": source["description"],
                "include_secrets": bool(source.get("include_secrets", False)),
                "created_at": now,
                "updated_at": now,
                "config": normalize_config_dict(
                    source["config"],
                    include_secrets=bool(source.get("include_secrets", False)),
                ),
            }
            doc["profiles"].append(copy_record)
            self._write_doc(doc)
            return dict(copy_record)

    def delete_profile(self, profile_id: str) -> bool:
        pid = _clean_text(profile_id)
        if not pid:
            return False
        with self._lock:
            doc = self._read_doc()
            before = len(doc["profiles"])
            doc["profiles"] = [p for p in doc["profiles"] if p["id"] != pid]
            if len(doc["profiles"]) == before:
                return False
            if doc["active_profile_id"] == pid:
                doc["active_profile_id"] = None
            self._write_doc(doc)
            return True

    def set_active_profile(self, profile_id: str | None) -> None:
        pid = _clean_text(profile_id) if profile_id is not None else ""
        with self._lock:
            doc = self._read_doc()
            if pid and not any(p["id"] == pid for p in doc["profiles"]):
                raise KeyError(f"未找到配置方案: {pid}")
            doc["active_profile_id"] = pid or None
            self._write_doc(doc)

    def build_export_payload(
        self,
        profile_id: str | None,
        live_config: Mapping[str, Any],
        *,
        include_secrets: bool = False,
    ) -> dict[str, Any]:
        pid = _clean_text(profile_id)
        if pid:
            profile = self.get_profile(pid)
            if profile is None:
                raise KeyError(f"未找到配置方案: {pid}")
            name = profile["name"]
            description = profile["description"]
            raw_cfg = profile["config"]
            cfg = normalize_config_dict(
                raw_cfg,
                include_secrets=bool(include_secrets),
                fallback_secrets=live_config if include_secrets else None,
            )
        else:
            name = "当前实时配置"
            description = ""
            cfg = normalize_config_dict(
                live_config,
                include_secrets=bool(include_secrets),
            )
        return {
            "format": PROFILE_EXPORT_FORMAT,
            "exported_at": _utc_now_iso(),
            "name": name,
            "description": description,
            "include_secrets": bool(include_secrets),
            "config": cfg,
        }

    def import_profile(
        self,
        payload: Mapping[str, Any],
        *,
        name_override: str = "",
        description_override: str = "",
        include_secrets: bool = False,
        set_active: bool = False,
    ) -> dict[str, Any]:
        if not isinstance(payload, Mapping) or not payload:
            raise ValueError("导入内容必须是非空 JSON 对象")

        if "config" in payload and isinstance(payload.get("config"), Mapping):
            raw_cfg = payload["config"]
            default_name = _clean_text(payload.get("name")) or "导入方案"
            default_desc = _clean_text(payload.get("description"))
        else:
            if not any(k in payload for k in CONFIG_SCHEMA_KEYS):
                raise ValueError("导入 JSON 缺少有效的路由配置字段")
            raw_cfg = payload
            default_name = "导入方案"
            default_desc = ""

        final_name = _clean_text(name_override) or default_name
        final_desc = _clean_text(description_override) or default_desc
        return self.save_profile(
            name=final_name,
            description=final_desc,
            config=raw_cfg,
            include_secrets=bool(include_secrets),
            set_active=bool(set_active),
        )
