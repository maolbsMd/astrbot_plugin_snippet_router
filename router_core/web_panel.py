"""Web panel controller, metadata collectors, and AstrBot web API handlers."""

from __future__ import annotations

import inspect
import tempfile
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from .profiles import (
    ProfileStore,
    config_fingerprint,
    normalize_config_dict,
)
from .tool_filter import collect_registered_tool_options

PLUGIN_NAME = "astrbot_plugin_snippet_router"
WEB_API_PREFIX = f"/{PLUGIN_NAME}"


def _clean_text(value: Any, default: str = "") -> str:
    if value is None:
        return default
    return str(value).strip()


def _parse_bool_flag(value: Any, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"1", "true", "yes", "on"}:
            return True
        if lowered in {"0", "false", "no", "off"}:
            return False
    return default


def resolve_plugin_data_dir(plugin_name: str = PLUGIN_NAME) -> Path:
    """Resolve AstrBot plugin data directory lazily with temp fallback for isolated tests."""
    try:
        from astrbot.api.star import StarTools

        return Path(StarTools.get_data_dir(plugin_name))
    except Exception:
        fallback = Path(tempfile.gettempdir()) / plugin_name
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback


def collect_provider_options(context: Any) -> list[dict[str, str]]:
    """Collect configured chat completion providers from AstrBot Context."""
    if context is None:
        return []
    providers: Any = None
    get_all = getattr(context, "get_all_providers", None)
    if callable(get_all):
        try:
            providers = get_all()
        except Exception:
            providers = None
    if providers is None:
        pm = getattr(context, "provider_manager", None)
        providers = getattr(pm, "provider_insts", None)
    if not isinstance(providers, Iterable) or isinstance(providers, (str, bytes, Mapping)):
        return []

    seen: set[str] = set()
    items: list[dict[str, str]] = []
    for prov in providers:
        pid = ""
        model = ""
        ptype = ""
        if isinstance(prov, Mapping):
            pid = _clean_text(prov.get("id") or prov.get("provider_id"))
            model = _clean_text(prov.get("model"))
            ptype = _clean_text(prov.get("type"))
        else:
            meta_fn = getattr(prov, "meta", None)
            if callable(meta_fn):
                try:
                    meta = meta_fn()
                    pid = _clean_text(getattr(meta, "id", ""))
                    model = _clean_text(getattr(meta, "model", ""))
                    ptype = _clean_text(getattr(meta, "type", ""))
                except Exception:
                    pass
            if not pid:
                cfg = getattr(prov, "provider_config", None)
                if isinstance(cfg, Mapping):
                    pid = _clean_text(cfg.get("id"))
                    model = model or _clean_text(cfg.get("model"))
                    ptype = ptype or _clean_text(cfg.get("type"))
            if not model:
                get_model = getattr(prov, "get_model", None)
                if callable(get_model):
                    try:
                        model = _clean_text(get_model())
                    except Exception:
                        pass
        if not pid or pid in seen:
            continue
        seen.add(pid)
        items.append({"id": pid, "model": model, "type": ptype})

    items.sort(key=lambda item: item["id"].lower())
    return items


def _extract_persona_record(entry: Any) -> dict[str, str] | None:
    if isinstance(entry, Mapping):
        pid = _clean_text(entry.get("persona_id") or entry.get("name"))
        prompt = _clean_text(entry.get("system_prompt") or entry.get("prompt"))
    else:
        pid = _clean_text(getattr(entry, "persona_id", None) or getattr(entry, "name", None))
        prompt = _clean_text(
            getattr(entry, "system_prompt", None) or getattr(entry, "prompt", None)
        )
    if not pid:
        return None
    preview = " ".join(prompt.split())
    if len(preview) > 80:
        preview = preview[:77] + "..."
    return {"id": pid, "name": pid, "preview": preview}


async def collect_persona_options(context: Any) -> list[dict[str, str]]:
    """Collect configured personas from AstrBot PersonaManager or legacy config."""
    if context is None:
        return []
    entries: list[Any] = []
    pm = getattr(context, "persona_manager", None)
    if pm is not None:
        get_all = getattr(pm, "get_all_personas", None)
        if callable(get_all):
            try:
                res = get_all()
                if inspect.isawaitable(res):
                    res = await res
                if isinstance(res, Iterable) and not isinstance(res, (str, bytes, Mapping)):
                    entries.extend(res)
            except Exception:
                pass
        if not entries:
            raw_personas = getattr(pm, "personas", None)
            if isinstance(raw_personas, Mapping):
                entries.extend(raw_personas.values())
            elif isinstance(raw_personas, Iterable) and not isinstance(
                raw_personas, (str, bytes)
            ):
                entries.extend(raw_personas)

    if not entries:
        get_cfg = getattr(context, "get_config", None)
        if callable(get_cfg):
            try:
                cfg = get_cfg() or {}
                raw_legacy = cfg.get("persona", []) if isinstance(cfg, Mapping) else []
                if isinstance(raw_legacy, Iterable) and not isinstance(
                    raw_legacy, (str, bytes, Mapping)
                ):
                    entries.extend(raw_legacy)
            except Exception:
                pass

    seen: set[str] = set()
    items: list[dict[str, str]] = []
    for entry in entries:
        parsed = _extract_persona_record(entry)
        if parsed is None or parsed["id"] in seen:
            continue
        seen.add(parsed["id"])
        items.append(parsed)

    items.sort(key=lambda item: item["id"].lower())
    return items


def collect_tool_catalog(
    context: Any,
    extra_selected: Iterable[str] = (),
) -> list[dict[str, str]]:
    """Return structured list of selectable tools from AstrBot's live tool registry."""
    options, labels = collect_registered_tool_options(
        context,
        extra_selected=extra_selected,
    )
    return [{"name": opt, "label": lbl} for opt, lbl in zip(options, labels)]


class PanelController:
    """Backs the embedded AstrBot native Plugin View configuration console."""

    def __init__(
        self,
        plugin: Any,
        *,
        storage_path: str | Path | None = None,
        logger: Any = None,
    ) -> None:
        self._plugin = plugin
        self._storage_path = Path(storage_path) if storage_path is not None else None
        self._store: ProfileStore | None = None
        self._logger = logger
        self._registered_routes: tuple[str, ...] = ()

    @property
    def store(self) -> ProfileStore:
        if self._store is None:
            path = self._storage_path or (resolve_plugin_data_dir() / "profiles.json")
            self._store = ProfileStore(path)
        return self._store

    def _current_raw_config(self) -> Mapping[str, Any]:
        cfg = getattr(self._plugin, "config", None)
        return cfg if isinstance(cfg, Mapping) else {}

    def _runtime_status(self) -> dict[str, Any]:
        get_status = getattr(self._plugin, "get_runtime_status", None)
        if callable(get_status):
            try:
                status = get_status()
                if isinstance(status, Mapping):
                    return dict(status)
            except Exception:
                pass
        cfg = getattr(self._plugin, "_cfg", None)
        router = getattr(self._plugin, "_router", None)
        breaker = getattr(router, "breaker", None)
        tracker = getattr(self._plugin, "_cache_tracker", None)
        return {
            "backend": getattr(cfg, "decision_backend", "jev"),
            "agent_count": len(getattr(cfg, "agents", ()) or ()),
            "breaker_open": bool(breaker.is_open()) if breaker is not None else False,
            "cache_sessions": int(getattr(tracker, "session_count", 0) or 0),
        }

    async def _apply_to_plugin(self, normalized_cfg: dict[str, Any]) -> None:
        apply_fn = getattr(self._plugin, "apply_live_config", None)
        if callable(apply_fn):
            res = apply_fn(normalized_cfg)
            if inspect.isawaitable(res):
                await res
            return
        raw = getattr(self._plugin, "config", None)
        if isinstance(raw, dict):
            raw.update(normalized_cfg)
            save_async = getattr(raw, "save_config_async", None)
            if callable(save_async):
                await save_async()
            else:
                save_sync = getattr(raw, "save_config", None)
                if callable(save_sync):
                    save_sync()

    async def handle_state(self) -> dict[str, Any]:
        live_cfg = normalize_config_dict(self._current_raw_config(), include_secrets=True)
        active_id, profiles = self.store.list_profiles()
        live_fp = config_fingerprint(live_cfg, ignore_secrets=True)
        active_fp = None
        for prof in profiles:
            if prof["id"] == active_id:
                active_fp = prof.get("config_fingerprint")
                break
        dirty = bool(active_id and active_fp and active_fp != live_fp)

        extra_tools: list[str] = []
        for agent in live_cfg.get("agents", []):
            if isinstance(agent, Mapping):
                extra_tools.extend(str(t) for t in agent.get("tools", []) if t)

        context = getattr(self._plugin, "context", None)
        providers = collect_provider_options(context)
        personas = await collect_persona_options(context)
        tools = collect_tool_catalog(context, extra_selected=extra_tools)

        return {
            "config": live_cfg,
            "active_profile_id": active_id,
            "dirty": dirty,
            "profiles": profiles,
            "options": {
                "providers": providers,
                "personas": personas,
                "tools": tools,
            },
            "runtime": self._runtime_status(),
        }

    async def handle_config_save(self, body: Mapping[str, Any]) -> dict[str, Any]:
        raw_cfg = body.get("config") if isinstance(body.get("config"), Mapping) else body
        if not isinstance(raw_cfg, Mapping):
            raise ValueError("缺少有效的 config 配置对象")
        live_raw = self._current_raw_config()
        normalized = normalize_config_dict(
            raw_cfg,
            include_secrets=True,
            fallback_secrets=live_raw,
            strict_agents=True,
        )
        await self._apply_to_plugin(normalized)

        if _parse_bool_flag(body.get("sync_active_profile"), False):
            active_id, _ = self.store.list_profiles()
            if active_id:
                existing = self.store.get_profile(active_id)
                if existing is not None:
                    self.store.save_profile(
                        profile_id=active_id,
                        name=existing["name"],
                        description=existing.get("description", ""),
                        config=normalized,
                        include_secrets=bool(existing.get("include_secrets", False)),
                        set_active=True,
                    )
        return await self.handle_state()

    async def handle_profiles_save(self, body: Mapping[str, Any]) -> dict[str, Any]:
        name = _clean_text(body.get("name"))
        description = _clean_text(body.get("description"))
        profile_id = _clean_text(body.get("id")) or None
        include_secrets = _parse_bool_flag(body.get("include_secrets"), False)
        apply_now = _parse_bool_flag(body.get("apply_now"), False)

        posted_cfg = body.get("config")
        live_raw = self._current_raw_config()
        if isinstance(posted_cfg, Mapping):
            merged_live = normalize_config_dict(
                posted_cfg,
                include_secrets=True,
                fallback_secrets=live_raw,
                strict_agents=True,
            )
            if apply_now:
                await self._apply_to_plugin(merged_live)
            source_cfg: Mapping[str, Any] = merged_live
        else:
            source_cfg = normalize_config_dict(live_raw, include_secrets=True)

        saved = self.store.save_profile(
            name=name,
            description=description,
            config=source_cfg,
            profile_id=profile_id,
            include_secrets=include_secrets,
            set_active=True,
        )
        state = await self.handle_state()
        return {"profile": saved, "state": state}

    async def handle_profiles_apply(self, body: Mapping[str, Any]) -> dict[str, Any]:
        profile_id = _clean_text(body.get("id"))
        if not profile_id:
            raise ValueError("缺少配置方案 ID")
        profile = self.store.get_profile(profile_id)
        if profile is None:
            raise KeyError(f"未找到配置方案: {profile_id}")

        live_raw = self._current_raw_config()
        applied = normalize_config_dict(
            profile["config"],
            include_secrets=True,
            fallback_secrets=live_raw if not profile.get("include_secrets") else None,
            strict_agents=False,
        )
        await self._apply_to_plugin(applied)
        self.store.set_active_profile(profile_id)
        return await self.handle_state()

    async def handle_profiles_rename(self, body: Mapping[str, Any]) -> dict[str, Any]:
        profile_id = _clean_text(body.get("id"))
        name = _clean_text(body.get("name"))
        description = _clean_text(body.get("description"))
        self.store.rename_profile(profile_id, name=name, description=description)
        return await self.handle_state()

    async def handle_profiles_duplicate(self, body: Mapping[str, Any]) -> dict[str, Any]:
        profile_id = _clean_text(body.get("id"))
        new_name = _clean_text(body.get("new_name"))
        copied = self.store.duplicate_profile(profile_id, new_name=new_name)
        return {"profile": copied, "state": await self.handle_state()}

    async def handle_profiles_delete(self, body: Mapping[str, Any]) -> dict[str, Any]:
        profile_id = _clean_text(body.get("id"))
        if not profile_id:
            raise ValueError("缺少配置方案 ID")
        if not self.store.delete_profile(profile_id):
            raise KeyError(f"未找到配置方案: {profile_id}")
        return await self.handle_state()

    async def handle_profiles_import(self, body: Mapping[str, Any]) -> dict[str, Any]:
        raw_payload = body.get("payload")
        if not isinstance(raw_payload, Mapping):
            raise ValueError("缺少导入 JSON 数据（payload）")
        name_override = _clean_text(body.get("name"))
        desc_override = _clean_text(body.get("description"))
        include_secrets = _parse_bool_flag(body.get("include_secrets"), False)
        apply_now = _parse_bool_flag(body.get("apply_now"), False)

        imported = self.store.import_profile(
            raw_payload,
            name_override=name_override,
            description_override=desc_override,
            include_secrets=include_secrets,
            set_active=apply_now,
        )
        if apply_now:
            live_raw = self._current_raw_config()
            applied = normalize_config_dict(
                imported["config"],
                include_secrets=True,
                fallback_secrets=live_raw if not include_secrets else None,
            )
            await self._apply_to_plugin(applied)
        return {"profile": imported, "state": await self.handle_state()}

    async def handle_profiles_export(
        self,
        profile_id: str | None = None,
        *,
        include_secrets: bool = False,
    ) -> dict[str, Any]:
        return self.store.build_export_payload(
            profile_id,
            self._current_raw_config(),
            include_secrets=include_secrets,
        )

    def _route_specs(self) -> list[tuple[str, Any, list[str], str]]:
        from astrbot.api.web import error_response, json_response, request as web_request

        async def _json_body() -> Mapping[str, Any]:
            data = await web_request.json(default={})
            return data if isinstance(data, Mapping) else {}

        def _ok(data: Any) -> Any:
            return json_response({"status": "ok", "data": data})

        def _err(exc: Exception, status_code: int = 400) -> Any:
            return error_response(str(exc), status_code=status_code)

        async def get_state() -> Any:
            try:
                return _ok(await self.handle_state())
            except Exception as exc:
                return _err(exc, 500)

        async def post_config_save() -> Any:
            try:
                return _ok(await self.handle_config_save(await _json_body()))
            except ValueError as exc:
                return _err(exc, 400)
            except Exception as exc:
                return _err(exc, 500)

        async def post_profiles_save() -> Any:
            try:
                return _ok(await self.handle_profiles_save(await _json_body()))
            except ValueError as exc:
                return _err(exc, 400)
            except Exception as exc:
                return _err(exc, 500)

        async def post_profiles_apply() -> Any:
            try:
                return _ok(await self.handle_profiles_apply(await _json_body()))
            except KeyError as exc:
                return _err(exc, 404)
            except ValueError as exc:
                return _err(exc, 400)
            except Exception as exc:
                return _err(exc, 500)

        async def post_profiles_rename() -> Any:
            try:
                return _ok(await self.handle_profiles_rename(await _json_body()))
            except KeyError as exc:
                return _err(exc, 404)
            except ValueError as exc:
                return _err(exc, 400)
            except Exception as exc:
                return _err(exc, 500)

        async def post_profiles_duplicate() -> Any:
            try:
                return _ok(await self.handle_profiles_duplicate(await _json_body()))
            except KeyError as exc:
                return _err(exc, 404)
            except ValueError as exc:
                return _err(exc, 400)
            except Exception as exc:
                return _err(exc, 500)

        async def post_profiles_delete() -> Any:
            try:
                return _ok(await self.handle_profiles_delete(await _json_body()))
            except KeyError as exc:
                return _err(exc, 404)
            except ValueError as exc:
                return _err(exc, 400)
            except Exception as exc:
                return _err(exc, 500)

        async def post_profiles_import() -> Any:
            try:
                return _ok(await self.handle_profiles_import(await _json_body()))
            except ValueError as exc:
                return _err(exc, 400)
            except Exception as exc:
                return _err(exc, 500)

        async def get_profiles_export() -> Any:
            try:
                pid = web_request.query.get("id", "")
                inc = _parse_bool_flag(web_request.query.get("include_secrets", "false"), False)
                return _ok(await self.handle_profiles_export(pid or None, include_secrets=inc))
            except KeyError as exc:
                return _err(exc, 404)
            except Exception as exc:
                return _err(exc, 500)

        return [
            (f"{WEB_API_PREFIX}/state", get_state, ["GET"], "SnippetRouter state"),
            (f"{WEB_API_PREFIX}/config/save", post_config_save, ["POST"], "Save live config"),
            (f"{WEB_API_PREFIX}/profiles/save", post_profiles_save, ["POST"], "Save profile"),
            (f"{WEB_API_PREFIX}/profiles/apply", post_profiles_apply, ["POST"], "Apply profile"),
            (f"{WEB_API_PREFIX}/profiles/rename", post_profiles_rename, ["POST"], "Rename profile"),
            (
                f"{WEB_API_PREFIX}/profiles/duplicate",
                post_profiles_duplicate,
                ["POST"],
                "Duplicate profile",
            ),
            (f"{WEB_API_PREFIX}/profiles/delete", post_profiles_delete, ["POST"], "Delete profile"),
            (f"{WEB_API_PREFIX}/profiles/import", post_profiles_import, ["POST"], "Import profile"),
            (f"{WEB_API_PREFIX}/profiles/export", get_profiles_export, ["GET"], "Export profile"),
        ]

    def register_routes(self) -> bool:
        """Register panel Web API endpoints onto AstrBot's plugin extension router."""
        context = getattr(self._plugin, "context", None)
        reg_fn = getattr(context, "register_web_api", None)
        if not callable(reg_fn):
            return False
        try:
            specs = self._route_specs()
            for route, handler, methods, desc in specs:
                reg_fn(route, handler, methods, desc)
            self._registered_routes = tuple(route for route, _, _, _ in specs)
            return True
        except Exception as exc:
            if self._logger is not None:
                self._logger.warning(f"[SnippetRouter] 注册插件面板 Web API 失败: {exc}")
            return False

    def unregister_routes(self) -> None:
        """Remove registered panel Web API routes cleanly on unload."""
        if not self._registered_routes:
            return
        context = getattr(self._plugin, "context", None)
        apis = getattr(context, "registered_web_apis", None)
        if isinstance(apis, list):
            target_set = set(self._registered_routes)
            apis[:] = [entry for entry in apis if entry[0] not in target_set]
        self._registered_routes = ()
