"""Thin AstrBot Star entrypoint for astrbot_plugin_snippet_router."""

from __future__ import annotations

import time
from collections.abc import Mapping
from typing import Any

from astrbot.api.event import AstrMessageEvent, filter
from astrbot.api.star import Context, Star

if __package__:
    from . import router_core as _rc
else:
    import router_core as _rc


class SnippetRouterPlugin(Star):
    """Modular pass-through intent router with cache-aware routing and temporary snippet injection."""

    def __init__(self, context: Context, config: Mapping[str, Any] | None = None):
        super().__init__(context, config)
        self.config = config or {}
        self._cfg = _rc.parse_config(self.config, warn_fn=self.logger.warning)
        self._router = _rc.DecisionRouter(self._cfg, logger=self.logger)
        self._last_agent = _rc.LastAgentLRU()
        self._cache_tracker = _rc.SessionCacheTracker(
            recent_window=self._cfg.recent_route_window
        )
        self._warn_state: dict[str, bool] = {}
        self._last_tool_count = -1
        self._panel = _rc.PanelController(self, logger=self.logger)
        self._panel.register_routes()
        self._refresh_tool_options()

    async def initialize(self) -> None:
        self._panel.register_routes()
        self._refresh_tool_options(force=True)

    async def terminate(self) -> None:
        self._panel.unregister_routes()
        await self._router.close()

    async def apply_live_config(self, new_config: dict[str, Any]) -> None:
        if hasattr(self.config, "update"):
            self.config.update(new_config)
        save_async = getattr(self.config, "save_config_async", None)
        if callable(save_async):
            await save_async()
        elif callable(getattr(self.config, "save_config", None)):
            self.config.save_config()
        self._cfg = _rc.parse_config(self.config, warn_fn=self.logger.warning)
        old_router, self._router = self._router, _rc.DecisionRouter(self._cfg, logger=self.logger)
        await old_router.close()
        self._cache_tracker = _rc.SessionCacheTracker(recent_window=self._cfg.recent_route_window)
        self._refresh_tool_options(force=True)

    def get_runtime_status(self) -> dict[str, Any]:
        return {
            "backend": self._cfg.decision_backend,
            "agent_count": len(self._cfg.agents),
            "breaker_open": self._router.breaker.is_open(),
            "cache_sessions": self._cache_tracker.session_count,
        }

    def _live_tool_count(self) -> int:
        try:
            get_mgr = getattr(self.context, "get_llm_tool_manager", None)
            mgr = (
                get_mgr()
                if callable(get_mgr)
                else getattr(getattr(self.context, "provider_manager", None), "llm_tools", None)
            )
            raw = getattr(mgr, "func_list", None) if mgr is not None else None
            if raw is None and mgr is not None:
                raw = getattr(mgr, "tools", None)
            return len(raw) if raw is not None else 0
        except Exception:
            return -1

    def _refresh_tool_options(self, *, force: bool = False) -> None:
        try:
            count = self._live_tool_count()
            if not force and count >= 0 and count == self._last_tool_count:
                return
            if _rc.sync_tools_schema_options(self.config, self.context, logger=self.logger):
                self._last_tool_count = count
        except Exception as exc:
            self.logger.debug(f"[SnippetRouter] 同步可用工具选项失败(忽略): {exc}")

    def _wake_prefixes(self, umo: str | None = None) -> list[str]:
        try:
            try:
                cfg = self.context.get_config(umo=umo)
            except TypeError:
                cfg = self.context.get_config()
            raw = (cfg or {}).get("wake_prefix", []) or []
            if isinstance(raw, str):
                raw = [raw]
            return [str(p) for p in raw if str(p)]
        except Exception:
            return []

    async def _load_history(self, event: AstrMessageEvent) -> Any:
        if not self._cfg.share_context_with_jev:
            return None
        try:
            umo = event.unified_msg_origin
            cid = await self.context.conversation_manager.get_curr_conversation_id(umo)
            conv = await self.context.conversation_manager.get_conversation(umo, cid)
            return conv.history if conv and conv.history else None
        except Exception as exc:
            self.logger.debug(f"[SnippetRouter] 读取近期对话失败(忽略): {exc}")
            return None

    @filter.event_message_type(filter.EventMessageType.ALL, priority=100)
    async def on_message_route(self, event: AstrMessageEvent) -> None:
        self._refresh_tool_options()
        cfg = self._cfg
        if not cfg.agents or self._router.breaker.is_open():
            return

        umo = event.unified_msg_origin
        ok, user_msg, has_media = _rc.should_route(event, cfg, self._wake_prefixes(umo))
        if not ok:
            return

        media = (
            await _rc.collect_media(
                event,
                enabled=cfg.gemini_multimodal,
                max_mb=cfg.media_max_mb,
                logger=self.logger,
            )
            if cfg.decision_backend == "gemini"
            else []
        )
        history = await self._load_history(event)
        cache_state_text = self._cache_tracker.format_runtime_snapshot(
            umo, cfg.agents, cfg.get_provider_ttl
        )
        state = _rc.build_state_text(
            user_msg=user_msg,
            has_media=has_media,
            media_blocks=media,
            history=history,
            history_rounds=cfg.history_rounds,
            share_context=cfg.share_context_with_jev,
            last_agent=self._last_agent.get(umo),
            cache_state_text=cache_state_text,
        )

        t0 = time.monotonic()
        choice, conf = await self._router.decide(state, cfg.agents, media)
        latency_ms = int((time.monotonic() - t0) * 1000)

        if not choice or conf < cfg.min_confidence:
            self._last_agent.pop(umo)
            return

        target = cfg.get_agent(choice)
        if target is None:
            self._last_agent.pop(umo)
            return

        provider_id = _rc.resolve_preflight_provider(
            self.context, target.provider_id, target.fallback_provider_ids, logger=self.logger
        )
        cache_badge = (
            _rc.format_cache_badge(
                self._cache_tracker.get_provider_state(umo, provider_id, cfg.get_provider_ttl)
            )
            if provider_id
            else "cold"
        )
        decision = _rc.RouteDecision(
            agent_name=target.name,
            confidence=conf,
            provider_id=target.provider_id,
            fallback_provider_ids=target.fallback_provider_ids,
            persona_id=target.persona_id,
            replace_global_persona=target.replace_global_persona,
            system_prompt=target.system_prompt,
            tool_filter_mode=target.tool_filter_mode,
            tools=target.tools,
        )
        event.set_extra(_rc.EXTRA_ROUTE_DECISION, decision)
        self._last_agent.set(umo, target.name)
        if provider_id:
            event.set_extra(_rc.EXTRA_SELECTED_PROVIDER, provider_id)
        self.logger.info(
            f"[SnippetRouter] 命中意图路由 -> [{target.name}] "
            f"(置信度={conf:.2f}, 模型={provider_id or '沿用'}, 缓存={cache_badge}, 耗时={latency_ms}ms)"
        )

    @filter.on_llm_request(priority=100)
    async def on_llm_request_tools(self, event: AstrMessageEvent, req: Any) -> None:
        decision = event.get_extra(_rc.EXTRA_ROUTE_DECISION)
        if not isinstance(decision, _rc.RouteDecision):
            return
        req.func_tool = _rc.filter_toolset(
            getattr(req, "func_tool", None),
            decision.tools,
            mode=decision.tool_filter_mode,
            logger=self.logger,
            warn_state=self._warn_state,
        )

    @filter.on_llm_request(priority=-100)
    async def on_llm_request_snippet(self, event: AstrMessageEvent, req: Any) -> None:
        decision = event.get_extra(_rc.EXTRA_ROUTE_DECISION)
        if not isinstance(decision, _rc.RouteDecision):
            return
        await _rc.apply_route_persona_and_snippet(
            self.context, event, req, decision, logger=self.logger
        )

    @filter.on_llm_response()
    async def on_llm_response_failover(self, event: AstrMessageEvent, resp: Any) -> None:
        decision = event.get_extra(_rc.EXTRA_ROUTE_DECISION)
        if not isinstance(decision, _rc.RouteDecision):
            return
        req = event.get_extra("provider_request")
        await _rc.attempt_failover(
            self.context, event, req, resp, decision, logger=self.logger
        )
        if getattr(resp, "role", "") != "err":
            effective_pid = str(
                event.get_extra(_rc.EXTRA_EFFECTIVE_PROVIDER)
                or event.get_extra(_rc.EXTRA_SELECTED_PROVIDER)
                or decision.provider_id
                or ""
            ).strip()
            self._cache_tracker.record_success(
                event.unified_msg_origin, decision.agent_name, effective_pid
            )

    @filter.on_agent_done()
    async def on_agent_done_fix_history(
        self, event: AstrMessageEvent, run_context: Any, llm_response: Any
    ) -> None:
        del llm_response
        failover_text = event.get_extra(_rc.EXTRA_FAILOVER_TEXT)
        if failover_text:
            _rc.repair_history_after_failover(run_context, failover_text, logger=self.logger)
