"""Tests for V2 cache-aware routing: SessionCacheTracker, custom_policies, and failover tracking."""

from __future__ import annotations

import json
import logging
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

if __package__ is None:
    _repo_root = Path(__file__).resolve().parent.parent
    if str(_repo_root) not in sys.path:
        sys.path.insert(0, str(_repo_root))

import tests  # noqa: F401, E402
from tests.e2e.harness import (  # noqa: E402
    PluginHarness,
    build_event,
    build_provider_request,
    capture_astrbot_logs,
)

from astrbot.api.provider import LLMResponse  # noqa: E402

from router_core import (  # noqa: E402
    AgentConfig,
    GeminiBackend,
    JevBackend,
    ProviderCacheSnapshot,
    SessionCacheTracker,
    build_state_text,
    format_cache_badge,
    parse_config,
)


class _FakeClock:
    def __init__(self, now: float = 1000.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class TestCacheTrackerUnit(unittest.TestCase):
    def test_provider_cache_ttl_parsing_and_lookup(self) -> None:
        cfg_dict = parse_config(
            {
                "default_cache_ttl_sec": 300,
                "provider_cache_ttl": {"deepseek": 14400, "bad": "nan", "zero": -10},
                "recent_route_window": 6,
                "custom_policies": ["  keep coding cache alive  ", "", "switch on image"],
            }
        )
        self.assertEqual(cfg_dict.default_cache_ttl_sec, 300)
        self.assertEqual(cfg_dict.get_provider_ttl("deepseek"), 14400)
        self.assertEqual(cfg_dict.get_provider_ttl("zero"), 0)
        self.assertEqual(cfg_dict.get_provider_ttl("gemini"), 300)
        self.assertEqual(cfg_dict.recent_route_window, 6)
        self.assertEqual(
            cfg_dict.custom_policies, ("keep coding cache alive", "switch on image")
        )

        cfg_tpl = parse_config(
            {
                "provider_cache_ttl": [
                    {"provider_ttl": {"provider_id": "deepseek_v4", "ttl_sec": 999999}},
                    {"provider_id": "gemini_pro", "ttl_sec": 300},
                    "openai_gpt=600",
                ]
            }
        )
        self.assertEqual(cfg_tpl.get_provider_ttl("deepseek_v4"), 86400)
        self.assertEqual(cfg_tpl.get_provider_ttl("gemini_pro"), 300)
        self.assertEqual(cfg_tpl.get_provider_ttl("openai_gpt"), 600)

    def test_session_cache_tracker_ttl_window_and_lru(self) -> None:
        clock = _FakeClock(1000.0)
        tracker = SessionCacheTracker(max_sessions=2, recent_window=3, clock=clock)
        agents = [
            AgentConfig(name="casual", provider_id="deepseek"),
            AgentConfig(name="coder", provider_id="gemini"),
        ]
        ttls = {"deepseek": 14400, "gemini": 300}
        ttl_fn = lambda pid: ttls.get(pid, 300)

        # Cold start returns empty snapshot
        self.assertEqual(tracker.format_runtime_snapshot("u1", agents, ttl_fn), "")
        self.assertEqual(
            format_cache_badge(tracker.get_provider_state("u1", "gemini", ttl_fn)),
            "cold",
        )

        tracker.record_success("u1", "coder", "gemini")
        clock.advance(74)
        snap_gem = tracker.get_provider_state("u1", "gemini", ttl_fn)
        self.assertEqual(
            snap_gem,
            ProviderCacheSnapshot(
                provider_id="gemini",
                elapsed_sec=74,
                max_cache_ttl_sec=300,
                cache_alive=True,
            ),
        )
        self.assertEqual(format_cache_badge(snap_gem), "alive(74s/300s)")

        tracker.record_success("u1", "casual", "deepseek")
        clock.advance(400)  # gemini=474 (>=300 expired), deepseek=400 (<14400 alive)
        snap_gem_exp = tracker.get_provider_state("u1", "gemini", ttl_fn)
        snap_ds_alive = tracker.get_provider_state("u1", "deepseek", ttl_fn)
        self.assertFalse(snap_gem_exp.cache_alive)
        self.assertEqual(format_cache_badge(snap_gem_exp), "expired(474s/300s)")
        self.assertTrue(snap_ds_alive.cache_alive)

        snapshot_str = tracker.format_runtime_snapshot("u1", agents, ttl_fn)
        self.assertTrue(snapshot_str.startswith("缓存与路由状态（代码实时计算）:\n"))
        parsed = json.loads(snapshot_str.split("\n", 1)[1])
        self.assertFalse(parsed["provider_cache_state"]["gemini"]["cache_alive"])
        self.assertTrue(parsed["provider_cache_state"]["deepseek"]["cache_alive"])

        # Recent routes ordering and truncation
        tracker.record_success("u1", "coder", "gemini")
        tracker.record_success("u1", "coder", "gemini")
        recent = tracker.get_recent_routes("u1")
        self.assertEqual(
            recent,
            [
                {"turn_offset": -3, "route": "casual", "provider": "deepseek"},
                {"turn_offset": -2, "route": "coder", "provider": "gemini"},
                {"turn_offset": -1, "route": "coder", "provider": "gemini"},
            ],
        )

        snapshot_after = tracker.format_runtime_snapshot("u1", agents, ttl_fn)
        parsed_after = json.loads(snapshot_after.split("\n", 1)[1])
        self.assertEqual(parsed_after["recent_routes"], recent)

        # LRU eviction
        tracker.record_success("u2", "coder", "gemini")
        tracker.record_success("u3", "coder", "gemini")
        self.assertEqual(len(tracker), 2)
        self.assertEqual(tracker.format_runtime_snapshot("u1", agents, ttl_fn), "")

    def test_state_builder_and_custom_policies_injection(self) -> None:
        state = build_state_text(
            user_msg="为什么报错",
            has_media=False,
            media_blocks=(),
            history=None,
            history_rounds=0,
            share_context=False,
            last_agent="coder",
            cache_state_text='缓存与路由状态（代码实时计算）:\n{"recent_routes": []}',
        )
        self.assertIn("缓存与路由状态（代码实时计算）", state)
        self.assertLess(state.index("缓存与路由状态"), state.index("用户当前输入"))

        cfg = parse_config(
            {
                "decision_backend": "gemini",
                "gemini_api_key": "gk",
                "custom_policies": ["策略一：保护代码缓存", "策略二：图片直切"],
                "agents": [
                    {"name": "coder", "desc": "code"},
                    {"name": "chat", "desc": "chat"},
                ],
            }
        )
        gem = GeminiBackend(cfg)
        payload, _ = gem.build_payload(state, cfg.agents)
        instr = payload["questions"]["agent"]["instructions"]
        self.assertIn("策略一：保护代码缓存", instr)
        self.assertIn("策略二：图片直切", instr)


class TestCacheAwareRoutingE2E(unittest.IsolatedAsyncioTestCase):
    async def test_cache_state_recorded_only_on_success_and_logs_observability(self) -> None:
        harness = await PluginHarness.create(
            config_factory=lambda srv: {
                "decision_backend": "jev",
                "typesafe_api_key": "jev-k",
                "api_url": srv.jev_url,
                "default_cache_ttl_sec": 300,
                "provider_cache_ttl": [
                    {"provider_ttl": {"provider_id": "p_ds", "ttl_sec": 14400}}
                ],
                "recent_route_window": 4,
                "custom_policies": ["代码缓存存活时优先沿用原路由"],
                "agents": [
                    {
                        "name": "coder",
                        "desc": "code",
                        "provider_id": "p_main",
                        "fallback_provider_ids": ["p_ds"],
                    },
                    {"name": "chat", "desc": "chat", "provider_id": "p_ds"},
                ],
            }
        )
        try:
            harness.context.register_provider("p_main")
            harness.context.register_provider(
                "p_ds",
                [
                    LLMResponse(role="err", completion_text="fb failed"),
                    LLMResponse(role="assistant", completion_text="fb recovered"),
                ],
            )
            harness.server.set_default_jev("coder", 0.92)

            # Turn 1: primary + fallback both fail -> cache must remain cold
            ev1 = build_event(message_str="first fail", session_id="s_cache")
            req1 = build_provider_request(prompt="first fail")
            await harness.run_message_route(ev1)
            await harness.run_llm_request(ev1, req1)
            await harness.run_llm_response(ev1, LLMResponse(role="err", completion_text="boom"))
            self.assertEqual(
                harness.plugin._cache_tracker.format_runtime_snapshot(
                    ev1.unified_msg_origin,
                    harness.plugin._cfg.agents,
                    harness.plugin._cfg.get_provider_ttl,
                ),
                "",
            )

            # Turn 2: primary fails, fallback p_ds succeeds -> p_ds cache recorded
            ev2 = build_event(message_str="second recover", session_id="s_cache")
            req2 = build_provider_request(prompt="second recover")
            await harness.run_message_route(ev2)
            await harness.run_llm_request(ev2, req2)
            await harness.run_llm_response(ev2, LLMResponse(role="err", completion_text="boom"))

            # Turn 3: decision request sees recent_routes & cache_alive=true for p_ds, logs badge+ms
            with capture_astrbot_logs(logging.INFO) as logs:
                ev3 = build_event(message_str="还是不行", session_id="s_cache")
                await harness.run_message_route(ev3)

            last_req = harness.server.jev_requests[-1].json_body
            self.assertIn("代码缓存存活时优先沿用原路由", last_req["questions"]["agent"]["instructions"])
            self.assertIn("recent_routes", last_req["state"])
            self.assertIn("p_ds", last_req["state"])
            snap = json.loads(last_req["state"].split("缓存与路由状态（代码实时计算）:\n", 1)[1].split("\n\n用户当前输入", 1)[0])
            self.assertTrue(snap["provider_cache_state"]["p_ds"]["cache_alive"])
            self.assertEqual(snap["recent_routes"][-1]["provider"], "p_ds")

            info_text = "\n".join(r.getMessage() for r in logs)
            self.assertIn("缓存=", info_text)
            self.assertIn("耗时=", info_text)
        finally:
            await harness.close()


if __name__ == "__main__":
    unittest.main()
