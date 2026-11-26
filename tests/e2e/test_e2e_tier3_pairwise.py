"""Tier 3 Opaque-Box Cross-Feature Pairwise E2E Suite (16 pairwise tests).

Covers cross-feature combinations across F1-F13 strictly via public plugin
artifacts (``_conf_schema.json``, ``metadata.yaml``, ``main.py``), authentic
AstrBot 4.29.0 types/hooks, and real local ``aiohttp.web`` mock servers.

Zero imports of internal plugin modules are permitted anywhere in this module.
"""

from __future__ import annotations

import asyncio
import base64
import gc
import json
import logging
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import warnings

import aiohttp
from aiohttp import web

PLUGIN_ROOT: Path = Path(__file__).resolve().parents[2]
if str(PLUGIN_ROOT) not in sys.path:
    sys.path.insert(0, str(PLUGIN_ROOT))

# MUST import harness BEFORE any astrbot.* module so ASTRBOT_ROOT is isolated.
from tests.e2e.harness import (  # noqa: E402
    TINY_PNG_BYTES,
    TINY_WAV_BYTES,
    CapturedRequest,
    PluginHarness,
    PluginNotReadyError,
    TextPart,
    build_event,
    build_provider_request,
    build_run_context,
    build_toolset,
    capture_astrbot_logs,
    dump_messages_with_checkpoints,
    get_plugin_handlers,
    load_plugin_class,
    make_media_audio,
    make_media_image,
    make_media_record,
    registered_star_plugins,
)
from astrbot.api import AstrBotConfig  # noqa: E402
from astrbot.api.message_components import At, AtAll, Plain, Reply  # noqa: E402
from astrbot.api.provider import LLMResponse  # noqa: E402
from astrbot.core.astr_agent_hooks import MainAgentHooks  # noqa: E402
from astrbot.core.star.star_handler import EventType  # noqa: E402
from astrbot.dashboard.services.config_service import validate_config  # noqa: E402


def _extract_part_text(part: object) -> str:
    if isinstance(part, dict):
        return str(part.get("text", ""))
    return str(getattr(part, "text", ""))


def _extract_message_text(content: object) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(_extract_part_text(p) for p in content)
    return str(content or "")


def _validate_config_against_schema(cfg: dict) -> None:
    schema_path = PLUGIN_ROOT / "_conf_schema.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    errors, _ = validate_config(cfg, schema, is_core=False)
    if errors:
        raise AssertionError(f"Schema validation failed: {errors}")


class TestTier3CrossFeaturePairwise(unittest.IsolatedAsyncioTestCase):
    async def test_p01_pure_media_reply_to_bot_group_gemini_multimodal(self) -> None:
        """Pure-media + Reply to bot + only_wake_in_group=True + Gemini multimodal."""
        agents = [
            {"name": "vision", "desc": "analyze images", "provider_id": "p_vis"},
            {"name": "chat", "desc": "general chat", "provider_id": "p_chat"},
        ]
        harness = await PluginHarness.create(
            config_factory=lambda srv: {
                "decision_backend": "gemini",
                "gemini_api_key": "gem-p01-key",
                "gemini_api_url": srv.gemini_url,
                "gemini_multimodal": True,
                "only_wake_in_group": True,
                "agents": agents,
            }
        )
        try:
            harness.context.register_provider("p_vis")
            harness.context.register_provider("p_chat")
            harness.server.set_default_gemini("vision", 0.94)

            # Unaddressed group chatter (even with is_wake=True) must be skipped
            noise_ev = build_event(
                message_str="random chatter",
                is_private=False,
                is_wake=True,
                self_id="bot_1",
                components=[Plain(text="random chatter")],
            )
            await harness.run_message_route(noise_ev)
            self.assertEqual(len(harness.server.gemini_requests), 0)
            self.assertIsNone(noise_ev.get_extra("selected_provider"))

            # Pure-media (message_str="") + Image + Reply to bot_1 in group
            img_path = harness.make_temp_file("group_pure.png", TINY_PNG_BYTES)
            ev = build_event(
                message_str="",
                is_private=False,
                is_wake=True,
                self_id="bot_1",
                components=[
                    Reply(id="r_bot_1", sender_id="bot_1", chain=[]),
                    make_media_image(img_path),
                ],
            )
            await harness.run_message_route(ev)

            self.assertEqual(len(harness.server.gemini_requests), 1)
            cap = harness.server.gemini_requests[0]
            self.assertEqual(cap.header("x-goog-api-key"), "gem-p01-key")
            inp = cap.json_body["input"]
            self.assertIsInstance(inp, list)
            self.assertEqual(inp[0]["type"], "text")
            self.assertTrue(inp[0]["text"].strip())
            self.assertFalse(inp[0]["text"].rstrip().endswith(":"))
            img_blocks = [b for b in inp if b.get("type") == "image"]
            self.assertEqual(len(img_blocks), 1)
            self.assertEqual(
                img_blocks[0]["data"],
                base64.b64encode(TINY_PNG_BYTES).decode("ascii"),
            )
            self.assertEqual(ev.get_extra("selected_provider"), "p_vis")
            dec = ev.get_extra("snippet_router_decision")
            self.assertIsNotNone(dec)
            self.assertEqual(getattr(dec, "agent_name", None), "vision")
        finally:
            await harness.close()

    async def test_p02_pure_media_skip_commands_false_vs_command_with_image_skip_true(self) -> None:
        """Pure-media + skip_commands=False vs /command+Image + skip_commands=True."""
        agents = [{"name": "vision", "desc": "handle images", "provider_id": "p_vis"}]

        # Case A: skip_commands=True -> /command with attached Image MUST be skipped (0 HTTP calls)
        h_skip = await PluginHarness.create(
            config_factory=lambda srv: {
                "decision_backend": "jev",
                "typesafe_api_key": "k",
                "api_url": srv.jev_url,
                "skip_commands": True,
                "agents": agents,
            }
        )
        try:
            h_skip.context.register_provider("p_vis")
            h_skip.server.set_default_jev("vision", 0.95)
            orig_ts = build_toolset([("t1", "m.1")])
            ev_cmd = build_event(
                message_str="/help",
                is_private=True,
                components=[Plain(text="/help"), make_media_image()],
            )
            req_cmd = build_provider_request(
                prompt="/help", system_prompt="BASE_SYS", func_tool=orig_ts
            )
            resp, _ = await h_skip.run_full_turn(ev_cmd, req_cmd)
            self.assertEqual(len(h_skip.server.requests), 0)
            self.assertIsNone(ev_cmd.get_extra("selected_provider"))
            self.assertEqual(req_cmd.system_prompt, "BASE_SYS")
            self.assertIs(req_cmd.func_tool, orig_ts)
            self.assertEqual(req_cmd.extra_user_content_parts, [])
            self.assertEqual(resp.role, "assistant")
        finally:
            await h_skip.close()

        # Case B: skip_commands=False -> pure-media AND /command+Image both routed
        h_allow = await PluginHarness.create(
            config_factory=lambda srv: {
                "decision_backend": "jev",
                "typesafe_api_key": "k",
                "api_url": srv.jev_url,
                "skip_commands": False,
                "agents": agents,
            }
        )
        try:
            h_allow.context.register_provider("p_vis")
            h_allow.server.set_default_jev("vision", 0.91)

            ev_media = build_event(
                message_str="",
                is_private=True,
                components=[make_media_image()],
            )
            ev_cmd2 = build_event(
                message_str="/inspect",
                is_private=True,
                components=[Plain(text="/inspect"), make_media_image()],
            )
            await h_allow.run_message_route(ev_media)
            await h_allow.run_message_route(ev_cmd2)
            self.assertEqual(len(h_allow.server.jev_requests), 2)
            self.assertEqual(ev_media.get_extra("selected_provider"), "p_vis")
            self.assertEqual(ev_cmd2.get_extra("selected_provider"), "p_vis")
        finally:
            await h_allow.close()

    async def test_p03_gemini_400_multimodal_retry_placeholder_and_temp_fragment(self) -> None:
        """Gemini 400 multimodal rejection -> text-only retry + placeholder + temp fragment."""
        agents = [
            {
                "name": "vision",
                "desc": "analyze images",
                "provider_id": "p_vis",
                "persona_id": "analyst_p",
                "system_prompt": "Analyze media concisely.",
                "tools": ["plugin_vis"],
            },
            {"name": "chat", "desc": "chat", "provider_id": "p_chat", "tools": ["*"]},
        ]
        harness = await PluginHarness.create(
            config_factory=lambda srv: {
                "decision_backend": "gemini",
                "gemini_api_key": "gem-400-key",
                "gemini_api_url": srv.gemini_url,
                "gemini_multimodal": True,
                "agents": agents,
            }
        )
        try:
            harness.context.register_provider("p_vis")
            harness.context.register_provider("p_chat")
            harness.context.persona_manager.add_persona(
                "analyst_p", "You are a visual analyst."
            )

            async def _reject_multimodal(cap: CapturedRequest) -> web.Response:
                if isinstance(cap.json_body.get("input"), list):
                    return web.json_response({"error": "multimodal unsupported"}, status=400)
                return web.json_response(
                    {"answers": {"agent": {"choice": "vision", "confidence": 0.93}}}
                )

            harness.server.set_handler("/v1beta/decisions", _reject_multimodal)

            # Pure-media message_str="" triggers state_builder media placeholder in text-only retry
            ev = build_event(
                message_str="",
                is_private=True,
                components=[make_media_image()],
            )
            orig_ts = build_toolset([("img_ocr", "mod.vis"), ("calc", "mod.other")])
            orig_ids = id(orig_ts.tools)
            req = build_provider_request(
                prompt="", system_prompt="BASE_SYSTEM", func_tool=orig_ts
            )

            with registered_star_plugins({"mod.vis": "plugin_vis", "mod.other": "plugin_other"}):
                resp, run_ctx = await harness.run_full_turn(ev, req)

            self.assertEqual(len(harness.server.gemini_requests), 2)
            first_inp = harness.server.gemini_requests[0].json_body["input"]
            retry_inp = harness.server.gemini_requests[1].json_body["input"]
            self.assertIsInstance(first_inp, list)
            self.assertTrue(any(b.get("type") == "image" for b in first_inp))
            self.assertIsInstance(retry_inp, str)
            self.assertTrue(retry_inp.strip())
            self.assertFalse(retry_inp.rstrip().endswith(":"))

            self.assertEqual(ev.get_extra("selected_provider"), "p_vis")
            self.assertIsNot(req.func_tool, orig_ts)
            self.assertEqual(req.func_tool.names(), ["img_ocr"])
            self.assertEqual(id(orig_ts.tools), orig_ids)
            self.assertEqual(orig_ts.names(), ["img_ocr", "calc"])

            self.assertEqual(req.system_prompt, "BASE_SYSTEM")
            self.assertGreaterEqual(len(req.extra_user_content_parts), 1)
            part = req.extra_user_content_parts[-1]
            self.assertIsInstance(part, TextPart)
            self.assertTrue(getattr(part, "_no_save", False))
            self.assertTrue(part.model_dump_for_context().get("_no_save"))
            self.assertIn("You are a visual analyst.", part.text)
            self.assertIn("Analyze media concisely.", part.text)

            # Verify dump_messages_with_checkpoints strips temp parts
            temp_ctx = build_run_context(
                harness.context,
                ev,
                [("user", [TextPart(text="check image"), part])],
            )
            dumped = dump_messages_with_checkpoints(temp_ctx.messages)
            dumped_str = json.dumps(dumped, ensure_ascii=False)
            self.assertNotIn("Analyze media concisely.", dumped_str)
            self.assertNotIn("You are a visual analyst.", dumped_str)
            self.assertEqual(resp.role, "assistant")
            self.assertEqual(len(run_ctx.messages), 2)
        finally:
            await harness.close()

    async def test_p04_share_context_checkpoint_multimodal_folding_and_last_agent(self) -> None:
        """share_context_with_jev=True + _checkpoint/multimodal folding + _last_agent hint."""
        harness = await PluginHarness.create(
            config_factory=lambda srv: {
                "decision_backend": "jev",
                "typesafe_api_key": "k",
                "api_url": srv.jev_url,
                "share_context_with_jev": True,
                "history_rounds": 2,
                "agents": [
                    {"name": "coder", "desc": "write code", "provider_id": "p_code"},
                    {"name": "math", "desc": "solve math", "provider_id": "p_math"},
                ],
            }
        )
        try:
            harness.context.register_provider("p_code")
            harness.context.register_provider("p_math")

            # Turn 1: hit "coder" so _last_agent="coder" is recorded for sess_fold
            harness.server.enqueue_response(
                "/v1/systemone",
                status=200,
                json_body={"answers": {"agent": {"choice": "coder", "confidence": 0.91}}},
            )
            ev1 = build_event(message_str="write quicksort", session_id="sess_fold")
            await harness.run_message_route(ev1)
            self.assertEqual(ev1.get_extra("selected_provider"), "p_code")

            # Seed conversation history with 3 rounds + _checkpoint + multimodal list content
            harness.context.conversation_manager.seed_history(
                ev1.unified_msg_origin,
                [
                    {"role": "user", "content": "OLD_ROUND_1_U"},
                    {"role": "assistant", "content": "OLD_ROUND_1_A"},
                    {"role": "_checkpoint", "content": {"id": "ckpt_secret_99"}},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "see chart diagram"},
                            {
                                "type": "image_url",
                                "image_url": {"url": "data:image/png;base64,LEAK_B64_SECRET"},
                            },
                        ],
                    },
                    {"role": "assistant", "content": "chart analyzed"},
                    {"role": "user", "content": "write quicksort"},
                    {"role": "assistant", "content": "def qsort(): pass"},
                ],
            )

            # Turn 2: route to "math" and verify state contains folded history + _last_agent
            harness.server.enqueue_response(
                "/v1/systemone",
                status=200,
                json_body={"answers": {"agent": {"choice": "math", "confidence": 0.94}}},
            )
            ev2 = build_event(message_str="prove complexity O(n log n)", session_id="sess_fold")
            await harness.run_message_route(ev2)

            self.assertEqual(len(harness.server.jev_requests), 2)
            state2 = harness.server.jev_requests[1].json_body["state"]
            self.assertNotIn("OLD_ROUND_1_U", state2)
            self.assertNotIn("_checkpoint", state2)
            self.assertNotIn("ckpt_secret_99", state2)
            self.assertNotIn("LEAK_B64_SECRET", state2)
            self.assertIn("see chart diagram", state2)
            self.assertIn("write quicksort", state2)
            self.assertIn("coder", state2)
            self.assertIn("prove complexity O(n log n)", state2)
            self.assertEqual(ev2.get_extra("selected_provider"), "p_math")
        finally:
            await harness.close()

    async def test_p05_toolset_plugin_exact_non_mutation_persona_and_temp_prompt(self) -> None:
        """ToolSet plugin+exact filtering (non-mutation + deterministic order) + persona + temp."""
        harness = await PluginHarness.create(
            agents=[
                {
                    "name": "sec",
                    "desc": "security audit",
                    "provider_id": "p_sec",
                    "persona_id": "sec_persona",
                    "system_prompt": "SEC_STRICT_RULE",
                    "tools": ["plugin_sec", "exact_lookup"],
                }
            ]
        )
        try:
            harness.context.register_provider("p_sec")
            harness.context.persona_manager.add_persona(
                "sec_persona", "You are a paranoid security reviewer."
            )
            harness.server.set_default_jev("sec", 0.96)

            specs_a = [
                ("z_sec", "ext.sec"),
                ("blocked", "ext.other"),
                ("exact_lookup", "ext.other"),
                ("a_sec", "ext.sec"),
                ("mcp_unmapped", None),
            ]
            specs_b = list(reversed(specs_a))
            ts1 = build_toolset(specs_a)
            ts2 = build_toolset(specs_b)
            ts1_id, ts1_names = id(ts1.tools), list(ts1.names())
            ts2_id, ts2_names = id(ts2.tools), list(ts2.names())

            with registered_star_plugins({"ext.sec": "plugin_sec", "ext.other": "plugin_other"}):
                ev1 = build_event(message_str="audit repo 1", session_id="s1")
                req1 = build_provider_request(
                    prompt="audit repo 1", system_prompt="BASE_SYS", func_tool=ts1
                )
                resp1, run_ctx1 = await harness.run_full_turn(ev1, req1)

                ev2 = build_event(message_str="audit repo 2", session_id="s2")
                req2 = build_provider_request(
                    prompt="audit repo 2", system_prompt="BASE_SYS", func_tool=ts2
                )
                resp2, _ = await harness.run_full_turn(ev2, req2)

            for req, orig_ts, orig_id, orig_names in (
                (req1, ts1, ts1_id, ts1_names),
                (req2, ts2, ts2_id, ts2_names),
            ):
                self.assertIsNot(req.func_tool, orig_ts)
                self.assertEqual(req.func_tool.names(), ["a_sec", "exact_lookup", "z_sec"])
                self.assertEqual(id(orig_ts.tools), orig_id)
                self.assertEqual(orig_ts.names(), orig_names)
                self.assertEqual(req.system_prompt, "BASE_SYS")
                part = req.extra_user_content_parts[-1]
                self.assertIsInstance(part, TextPart)
                self.assertTrue(getattr(part, "_no_save", False))
                self.assertTrue(part.model_dump_for_context().get("_no_save"))
                self.assertIn("You are a paranoid security reviewer.", part.text)
                self.assertIn("SEC_STRICT_RULE", part.text)

            dumped = dump_messages_with_checkpoints(run_ctx1.messages)
            self.assertNotIn("SEC_STRICT_RULE", json.dumps(dumped, ensure_ascii=False))
            self.assertEqual(resp1.role, "assistant")
            self.assertEqual(resp2.role, "assistant")
        finally:
            await harness.close()

    async def test_p06_missing_primary_preflight_promote_runtime_failover_and_history_repair(self) -> None:
        """Missing provider_id promotes fb[0]; runtime err fails over to fb[1] + history repair."""
        harness = await PluginHarness.create(
            agents=[
                {
                    "name": "coder",
                    "desc": "write code",
                    "provider_id": "missing_p0",
                    "fallback_provider_ids": ["p_fb1", "p_fb2"],
                    "persona_id": "coder_p",
                    "system_prompt": "FAILOVER_TAIL",
                    "tools": ["safe_tool"],
                }
            ]
        )
        try:
            # Register ONLY p_fb1 and p_fb2 (missing_p0 is absent)
            fb1 = harness.context.register_provider(
                "p_fb1", [LLMResponse(role="err", completion_text="fb1 429")]
            )
            fb2 = harness.context.register_provider(
                "p_fb2", [LLMResponse(role="assistant", completion_text="Recovered by fb2")]
            )
            harness.context.persona_manager.add_persona("coder_p", "Senior engineer.")
            harness.server.set_default_jev("coder", 0.95)

            ev = build_event(message_str="fix production crash")
            orig_ts = build_toolset([("safe_tool", "m.s"), ("danger_tool", "m.d")])
            req = build_provider_request(
                prompt="fix production crash",
                system_prompt="BASE_SYS",
                func_tool=orig_ts,
            )

            await harness.run_message_route(ev)
            self.assertEqual(ev.get_extra("selected_provider"), "p_fb1")

            ev.set_extra("provider_request", req)
            await harness.run_llm_request(ev, req)
            self.assertEqual(req.func_tool.names(), ["safe_tool"])
            self.assertEqual(req.system_prompt, "BASE_SYS")
            part = req.extra_user_content_parts[-1]
            self.assertTrue(getattr(part, "_no_save", False))
            self.assertIn("Senior engineer.", part.text)
            self.assertIn("FAILOVER_TAIL", part.text)

            resp = LLMResponse(
                role="err",
                completion_text="primary err from p_fb1",
                tools_call_name=["stale_tool"],
                tools_call_ids=["call_1"],
                tools_call_args=[{"arg": 1}],
            )
            run_ctx = build_run_context(
                harness.context,
                ev,
                [("user", "fix production crash"), ("assistant", "primary err from p_fb1")],
            )
            await MainAgentHooks().on_agent_done(run_ctx, resp)

            # p_fb1 was already the promoted primary, so on_llm_response goes straight to p_fb2
            self.assertEqual(len(fb1.calls), 0)
            self.assertEqual(len(fb2.calls), 1)
            forwarded = fb2.calls[0]["extra_user_content_parts"] or []
            self.assertTrue(any("FAILOVER_TAIL" in _extract_part_text(p) for p in forwarded))
            self.assertEqual(resp.role, "assistant")
            self.assertEqual(resp.completion_text, "Recovered by fb2")
            self.assertEqual(resp.tools_call_name, [])
            self.assertEqual(resp.tools_call_ids, [])
            self.assertEqual(resp.tools_call_args, [])
            self.assertEqual(ev.get_extra("snippet_router_failover_text"), "Recovered by fb2")
            self.assertEqual(_extract_message_text(run_ctx.messages[-1].content), "Recovered by fb2")
        finally:
            await harness.close()

    async def test_p07_gemini_non_ascii_sanitization_and_low_confidence_fallback(self) -> None:
        """Gemini non-ASCII/dotted agent sanitization + low-confidence fallback passthrough."""
        harness = await PluginHarness.create(
            config_factory=lambda srv: {
                "decision_backend": "gemini",
                "gemini_api_key": "gem-san-key",
                "gemini_api_url": srv.gemini_url,
                "min_confidence": 0.55,
                "agents": [
                    {
                        "name": "代码助手.v2",
                        "desc": "WRITE_CODE_DESC",
                        "provider_id": "p_cn",
                        "system_prompt": "CN_AGENT_RULE",
                        "tools": ["t_cn"],
                    },
                    {
                        "name": "日常 闲聊",
                        "desc": "DAILY_CHAT_DESC",
                        "provider_id": "p_chat",
                        "tools": ["*"],
                    },
                ],
            }
        )
        try:
            harness.context.register_provider("p_cn")
            harness.context.register_provider("p_chat")

            async def _handler(cap: CapturedRequest) -> web.Response:
                criteria = cap.json_body["questions"]["agent"]["criteria"]
                code_key = next(k for k, v in criteria.items() if v == "WRITE_CODE_DESC")
                conf = 0.92 if "HIGH_CONF" in str(cap.json_body.get("input", "")) else 0.40
                return web.json_response(
                    {"answers": {"agent": {"choice": code_key, "confidence": conf}}}
                )

            harness.server.set_handler("/v1beta/decisions", _handler)

            orig_ts = build_toolset([("t_cn", "m.c"), ("t_other", "m.o")])

            # Turn 1: High confidence -> sanitized key mapped back to "代码助手.v2"
            ev_hi = build_event(message_str="HIGH_CONF write python", session_id="s_hi")
            req_hi = build_provider_request(
                prompt="HIGH_CONF write python", system_prompt="BASE_SYS", func_tool=orig_ts
            )
            await harness.run_full_turn(ev_hi, req_hi)

            criteria = harness.server.gemini_requests[0].json_body["questions"]["agent"]["criteria"]
            self.assertEqual(len(criteria), 2)
            for k in criteria:
                self.assertRegex(k, r"^[A-Za-z0-9_-]{1,64}$")
            self.assertEqual(ev_hi.get_extra("selected_provider"), "p_cn")
            self.assertIsNot(req_hi.func_tool, orig_ts)
            self.assertEqual(req_hi.func_tool.names(), ["t_cn"])
            self.assertEqual(req_hi.system_prompt, "BASE_SYS")
            self.assertIn("CN_AGENT_RULE", _extract_part_text(req_hi.extra_user_content_parts[-1]))

            # Turn 2: Low confidence (< 0.55) -> no selected_provider, no tool filter, no temp part
            ev_lo = build_event(message_str="LOW_CONF unclear", session_id="s_lo")
            req_lo = build_provider_request(
                prompt="LOW_CONF unclear", system_prompt="BASE_SYS", func_tool=orig_ts
            )
            await harness.run_full_turn(ev_lo, req_lo)

            self.assertIsNone(ev_lo.get_extra("selected_provider"))
            self.assertIs(req_lo.func_tool, orig_ts)
            self.assertEqual(req_lo.extra_user_content_parts, [])
            self.assertEqual(req_lo.system_prompt, "BASE_SYS")
        finally:
            await harness.close()

    async def test_p08_concurrent_semaphore_and_independent_event_extras_isolation(self) -> None:
        """max_concurrency semaphore + independent event extras (provider, decision, failover)."""
        harness = await PluginHarness.create(
            config_factory=lambda srv: {
                "decision_backend": "jev",
                "typesafe_api_key": "k",
                "api_url": srv.jev_url,
                "max_concurrency": 2,
                "min_confidence": 0.55,
                "agents": [
                    {
                        "name": "coder",
                        "desc": "code",
                        "provider_id": "p_code",
                        "system_prompt": "CODER_SYS",
                        "tools": ["t_code"],
                    },
                    {
                        "name": "writer",
                        "desc": "write",
                        "provider_id": "p_write",
                        "fallback_provider_ids": ["p_write_fb"],
                        "system_prompt": "WRITER_SYS",
                        "tools": ["t_write"],
                    },
                ],
            }
        )
        try:
            harness.context.register_provider("p_code")
            harness.context.register_provider("p_write")
            harness.context.register_provider(
                "p_write_fb",
                [
                    LLMResponse(role="assistant", completion_text="WRITER_FB_0"),
                    LLMResponse(role="assistant", completion_text="WRITER_FB_1"),
                ],
            )

            async def _dispatch(cap: CapturedRequest) -> web.Response:
                st = cap.json_body.get("state", "")
                await asyncio.sleep(0.05)
                if "TAG_CODE" in st:
                    return web.json_response(
                        {"answers": {"agent": {"choice": "coder", "confidence": 0.94}}}
                    )
                if "TAG_WRITE" in st:
                    return web.json_response(
                        {"answers": {"agent": {"choice": "writer", "confidence": 0.93}}}
                    )
                return web.json_response(
                    {"answers": {"agent": {"choice": "coder", "confidence": 0.15}}}
                )

            harness.server.set_handler("/v1/systemone", _dispatch)

            n_tasks = 6
            barrier = asyncio.Barrier(n_tasks)

            async def _run_case(idx: int):
                kind = idx % 3  # 0=coder hit, 1=writer failover, 2=low-conf miss
                tag = ("TAG_CODE", "TAG_WRITE", "TAG_MISS")[kind]
                ev = build_event(message_str=f"{tag}_{idx}", session_id="shared_group_sess")
                orig_ts = build_toolset([("t_code", "m.c"), ("t_write", "m.w")])
                req = build_provider_request(
                    prompt=f"{tag}_{idx}", system_prompt="BASE_SYS", func_tool=orig_ts
                )
                try:
                    await harness.run_message_route(ev)
                except BaseException:
                    await barrier.abort()
                    raise
                await asyncio.wait_for(barrier.wait(), timeout=5.0)
                await harness.run_llm_request(ev, req)
                primary_resp = (
                    LLMResponse(role="err", completion_text=f"err_{idx}")
                    if kind == 1
                    else LLMResponse(role="assistant", completion_text=f"ok_{idx}")
                )
                run_ctx = build_run_context(
                    harness.context,
                    ev,
                    [("user", f"{tag}_{idx}"), ("assistant", primary_resp.completion_text)],
                )
                await MainAgentHooks().on_agent_done(run_ctx, primary_resp)
                return kind, ev, req, orig_ts, primary_resp, run_ctx

            results = await asyncio.gather(*(_run_case(i) for i in range(n_tasks)))
            self.assertLessEqual(harness.server.max_observed_concurrent, 2)
            self.assertEqual(len(harness.server.jev_requests), 6)

            for kind, ev, req, orig_ts, resp, run_ctx in results:
                self.assertEqual(req.system_prompt, "BASE_SYS")
                if kind == 0:
                    self.assertEqual(ev.get_extra("selected_provider"), "p_code")
                    self.assertEqual(getattr(ev.get_extra("snippet_router_decision"), "agent_name", None), "coder")
                    self.assertIsNone(ev.get_extra("snippet_router_failover_text"))
                    self.assertEqual(req.func_tool.names(), ["t_code"])
                    self.assertIn("CODER_SYS", _extract_part_text(req.extra_user_content_parts[-1]))
                elif kind == 1:
                    self.assertEqual(ev.get_extra("selected_provider"), "p_write")
                    self.assertEqual(getattr(ev.get_extra("snippet_router_decision"), "agent_name", None), "writer")
                    fb_txt = ev.get_extra("snippet_router_failover_text")
                    self.assertIn(fb_txt, {"WRITER_FB_0", "WRITER_FB_1"})
                    self.assertEqual(resp.completion_text, fb_txt)
                    self.assertEqual(_extract_message_text(run_ctx.messages[-1].content), fb_txt)
                    self.assertEqual(req.func_tool.names(), ["t_write"])
                    self.assertIn("WRITER_SYS", _extract_part_text(req.extra_user_content_parts[-1]))
                else:
                    self.assertIsNone(ev.get_extra("selected_provider"))
                    self.assertIsNone(ev.get_extra("snippet_router_decision"))
                    self.assertIsNone(ev.get_extra("snippet_router_failover_text"))
                    self.assertIs(req.func_tool, orig_ts)
                    self.assertEqual(req.extra_user_content_parts, [])
        finally:
            await harness.close()

    async def test_p09_nonlocal_https_upgrade_circuit_breaker_trip_and_60s_recovery(self) -> None:
        """Non-local http:// -> https:// upgrade + CircuitBreaker 3-fail trip + 60s recovery."""
        script = f"""
import asyncio, logging, sys, time
from unittest.mock import patch
import aiohttp

sys.path.insert(0, {str(PLUGIN_ROOT)!r})
offset = 0.0
real_monotonic = time.monotonic

def fake_monotonic():
    return real_monotonic() + offset

with patch("time.monotonic", side_effect=fake_monotonic):
    from tests.e2e.harness import (
        PluginHarness,
        PluginNotReadyError,
        build_event,
        capture_astrbot_logs,
    )

    async def main():
        global offset
        orig_request = aiohttp.ClientSession._request
        observed_urls = []
        try:
            with capture_astrbot_logs(logging.WARNING) as logs:
                h = await PluginHarness.create(
                    config_factory=lambda srv: {{
                        "decision_backend": "jev",
                        "typesafe_api_key": "k-p09",
                        "api_url": f"http://gateway.example.test:{{srv.port}}/v1/systemone",
                        "allow_insecure_http": False,
                        "agents": [{{"name": "coder", "desc": "code", "provider_id": "p_coder"}}],
                    }}
                )
        except PluginNotReadyError as exc:
            print(str(exc), file=sys.stderr)
            raise SystemExit(42)

        async def _intercept_request(session, method, str_or_url, *args, **kwargs):
            url_str = str(str_or_url)
            observed_urls.append(url_str)
            prefix = f"https://gateway.example.test:{{h.server.port}}"
            if url_str.startswith(prefix):
                str_or_url = h.server.base_url + url_str[len(prefix):]
            return await orig_request(session, method, str_or_url, *args, **kwargs)

        try:
            h.context.register_provider("p_coder")
            for _ in range(3):
                h.server.enqueue_response("/v1/systemone", status=500, json_body={{"err": 1}})
            h.server.set_default_jev("coder", 0.95)

            warn_text = "\\n".join(r.getMessage() for r in logs)
            assert "https" in warn_text.lower(), f"Expected https upgrade warning, got: {{warn_text}}"

            with patch("aiohttp.ClientSession._request", new=_intercept_request):
                # 3 failures trip circuit breaker
                for idx in range(3):
                    ev = build_event(message_str=f"fail {{idx}}")
                    await h.run_message_route(ev)
                    assert ev.get_extra("selected_provider") is None
                assert len(observed_urls) == 3
                assert all(u.startswith(f"https://gateway.example.test:{{h.server.port}}/v1/systemone") for u in observed_urls)
                assert len(h.server.jev_requests) == 3

                # Breaker open at +10s -> 0 HTTP calls
                offset += 10.0
                ev_open = build_event(message_str="while open")
                await h.run_message_route(ev_open)
                assert len(observed_urls) == 3
                assert len(h.server.jev_requests) == 3
                assert ev_open.get_extra("selected_provider") is None

                # Advance past 60s cooldown -> automatic recovery
                offset += 61.0
                ev_rec = build_event(message_str="after cooldown")
                await h.run_message_route(ev_rec)
                assert len(observed_urls) == 4
                assert observed_urls[-1].startswith(f"https://gateway.example.test:{{h.server.port}}/v1/systemone")
                assert len(h.server.jev_requests) == 4
                assert ev_rec.get_extra("selected_provider") == "p_coder"
        finally:
            await h.close()

    asyncio.run(main())
"""
        proc = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            timeout=60,
        )
        if proc.returncode == 42:
            raise PluginNotReadyError(proc.stderr.strip() or "Plugin not ready")
        self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)

    async def test_p10_last_agent_lru_eviction_and_share_context_toggle(self) -> None:
        """_last_agent >500 LRU eviction paired with share_context_with_jev False vs True."""
        # Phase A: share_context_with_jev=False -> history omitted, LRU evicts u_0 after 505 sessions
        h_off = await PluginHarness.create(
            config_factory=lambda srv: {
                "decision_backend": "jev",
                "typesafe_api_key": "k",
                "api_url": srv.jev_url,
                "share_context_with_jev": False,
                "agents": [{"name": "coder", "desc": "code", "provider_id": "p_code"}],
            }
        )
        try:
            h_off.context.register_provider("p_code")
            h_off.server.set_default_jev("coder", 0.92)
            ev0 = build_event(message_str="init u0", session_id="u_0")
            h_off.context.conversation_manager.seed_history(
                ev0.unified_msg_origin,
                [{"role": "user", "content": "PRIVATE_HISTORY_SECRET"}],
            )
            await h_off.run_message_route(ev0)
            for idx in range(1, 505):
                await h_off.run_message_route(build_event(message_str="ping", session_id=f"u_{idx}"))

            h_off.server.clear_requests()
            # Probe oldest (evicted) BEFORE newest (retained) at low confidence
            h_off.server.set_default_jev("coder", 0.10)
            await h_off.run_message_route(build_event(message_str="probe 0", session_id="u_0"))
            await h_off.run_message_route(build_event(message_str="probe 504", session_id="u_504"))

            state_u0 = h_off.server.jev_requests[0].json_body["state"]
            state_u504 = h_off.server.jev_requests[1].json_body["state"]
            self.assertNotIn("PRIVATE_HISTORY_SECRET", state_u0)
            self.assertNotIn("coder", state_u0)
            self.assertIn("coder", state_u504)
        finally:
            await h_off.close()

        # Phase B: share_context_with_jev=True -> history included AND _last_agent cleared on miss
        h_on = await PluginHarness.create(
            config_factory=lambda srv: {
                "decision_backend": "jev",
                "typesafe_api_key": "k",
                "api_url": srv.jev_url,
                "share_context_with_jev": True,
                "history_rounds": 2,
                "agents": [{"name": "coder", "desc": "code", "provider_id": "p_code"}],
            }
        )
        try:
            h_on.context.register_provider("p_code")
            ev_s = build_event(message_str="t1", session_id="s_ctx")
            h_on.context.conversation_manager.seed_history(
                ev_s.unified_msg_origin,
                [{"role": "user", "content": "SHARED_HIST_TOK"}, {"role": "assistant", "content": "ok"}],
            )
            h_on.server.enqueue_response(
                "/v1/systemone",
                status=200,
                json_body={"answers": {"agent": {"choice": "coder", "confidence": 0.9}}},
            )
            h_on.server.enqueue_response(
                "/v1/systemone",
                status=200,
                json_body={"answers": {"agent": {"choice": "coder", "confidence": 0.1}}},
            )
            h_on.server.enqueue_response(
                "/v1/systemone",
                status=200,
                json_body={"answers": {"agent": {"choice": "coder", "confidence": 0.9}}},
            )
            await h_on.run_message_route(build_event(message_str="t1", session_id="s_ctx"))
            await h_on.run_message_route(build_event(message_str="t2", session_id="s_ctx"))
            await h_on.run_message_route(build_event(message_str="t3", session_id="s_ctx"))

            state_t2 = h_on.server.jev_requests[1].json_body["state"]
            state_t3 = h_on.server.jev_requests[2].json_body["state"]
            self.assertIn("SHARED_HIST_TOK", state_t2)
            self.assertIn("coder", state_t2)
            self.assertIn("SHARED_HIST_TOK", state_t3)
            self.assertNotIn("coder", state_t3)
        finally:
            await h_on.close()

    async def test_p11_duplicate_agent_names_with_gemini_min_criteria_skip_vs_active(self) -> None:
        """Duplicate agent names (keep first) + Gemini <2 skip vs >=2 active routing."""
        # Phase A: Duplicate collapses to 1 unique agent -> Gemini skips (<2 criteria)
        h_dup_only = await PluginHarness.create(
            config_factory=lambda srv: {
                "decision_backend": "gemini",
                "gemini_api_key": "gkey",
                "gemini_api_url": srv.gemini_url,
                "agents": [
                    {"name": "代码助手", "desc": "FIRST_DESC", "provider_id": "p1"},
                    {"name": "代码助手", "desc": "SECOND_DESC", "provider_id": "p2"},
                ],
            }
        )
        try:
            h_dup_only.context.register_provider("p1")
            h_dup_only.context.register_provider("p2")
            ev_skip = build_event(message_str="write code")
            await h_dup_only.run_message_route(ev_skip)
            self.assertEqual(len(h_dup_only.server.gemini_requests), 0)
            self.assertIsNone(ev_skip.get_extra("selected_provider"))
        finally:
            await h_dup_only.close()

        # Phase B: Duplicate pair + 1 distinct agent -> 2 unique criteria -> routes first ("p1")
        h_active = await PluginHarness.create(
            config_factory=lambda srv: {
                "decision_backend": "gemini",
                "gemini_api_key": "gkey",
                "gemini_api_url": srv.gemini_url,
                "agents": [
                    {"name": "代码助手", "desc": "FIRST_DESC", "provider_id": "p1"},
                    {"name": "代码助手", "desc": "SECOND_DESC", "provider_id": "p2"},
                    {"name": "chat", "desc": "CHAT_DESC", "provider_id": "p_chat"},
                ],
            }
        )
        try:
            h_active.context.register_provider("p1")
            h_active.context.register_provider("p2")
            h_active.context.register_provider("p_chat")

            async def _pick_first_desc(cap: CapturedRequest) -> web.Response:
                criteria = cap.json_body["questions"]["agent"]["criteria"]
                key = next(k for k, v in criteria.items() if v == "FIRST_DESC")
                return web.json_response(
                    {"answers": {"agent": {"choice": key, "confidence": 0.94}}}
                )

            h_active.server.set_handler("/v1beta/decisions", _pick_first_desc)
            ev_act = build_event(message_str="write code")
            await h_active.run_message_route(ev_act)
            self.assertEqual(len(h_active.server.gemini_requests), 1)
            criteria = h_active.server.gemini_requests[0].json_body["questions"]["agent"]["criteria"]
            self.assertEqual(set(criteria.values()), {"FIRST_DESC", "CHAT_DESC"})
            self.assertNotIn("SECOND_DESC", criteria.values())
            self.assertEqual(ev_act.get_extra("selected_provider"), "p1")
        finally:
            await h_active.close()

    async def test_p12_empty_tools_persona_lookup_failure_and_system_prompt_only_temp(self) -> None:
        """tools=[] (fail-closed) + missing persona_id graceful degradation + system_prompt temp."""
        harness = await PluginHarness.create(
            agents=[
                {
                    "name": "locked_sys",
                    "desc": "strict prompt only",
                    "provider_id": "p1",
                    "persona_id": "missing_persona_xyz",
                    "system_prompt": "SYS_ONLY_RULE",
                    "tools": [],
                },
                {
                    "name": "locked_bare",
                    "desc": "bare empty tools",
                    "provider_id": "p1",
                    "persona_id": "missing_persona_xyz",
                    "system_prompt": "",
                    "tools": [],
                },
            ]
        )
        try:
            harness.context.register_provider("p1")
            orig_ts = build_toolset([("t1", "m.1"), ("t2", "m.2")])

            # Case 1: missing persona_id + system_prompt present -> empty ToolSet + temp prompt
            harness.server.enqueue_response(
                "/v1/systemone",
                status=200,
                json_body={"answers": {"agent": {"choice": "locked_sys", "confidence": 0.95}}},
            )
            ev1 = build_event(message_str="run locked_sys", session_id="s1")
            req1 = build_provider_request(
                prompt="run locked_sys", system_prompt="BASE_SYS", func_tool=orig_ts
            )
            await harness.run_full_turn(ev1, req1)

            self.assertIsNot(req1.func_tool, orig_ts)
            self.assertTrue(req1.func_tool.empty())
            self.assertEqual(orig_ts.names(), ["t1", "t2"])
            self.assertEqual(req1.system_prompt, "BASE_SYS")
            self.assertEqual(len(req1.extra_user_content_parts), 1)
            part = req1.extra_user_content_parts[0]
            self.assertTrue(getattr(part, "_no_save", False))
            self.assertIn("SYS_ONLY_RULE", part.text)

            # Case 2: missing persona_id + empty system_prompt -> empty ToolSet + 0 extra parts
            harness.server.enqueue_response(
                "/v1/systemone",
                status=200,
                json_body={"answers": {"agent": {"choice": "locked_bare", "confidence": 0.95}}},
            )
            ev2 = build_event(message_str="run locked_bare", session_id="s2")
            req2 = build_provider_request(
                prompt="run locked_bare", system_prompt="BASE_SYS", func_tool=orig_ts
            )
            await harness.run_full_turn(ev2, req2)

            self.assertIsNot(req2.func_tool, orig_ts)
            self.assertTrue(req2.func_tool.empty())
            self.assertEqual(req2.system_prompt, "BASE_SYS")
            self.assertEqual(req2.extra_user_content_parts, [])
        finally:
            await harness.close()

    async def test_p13_at_self_in_reply_chain_bounded_media_and_gemini_routing(self) -> None:
        """At self inside Reply.chain + bounded media (>4 attachments & >14 MiB cap) + Gemini."""
        harness = await PluginHarness.create(
            config_factory=lambda srv: {
                "decision_backend": "gemini",
                "gemini_api_key": "gem-mm-key",
                "gemini_api_url": srv.gemini_url,
                "gemini_multimodal": True,
                "only_wake_in_group": True,
                "media_max_mb": 10.0,
                "agents": [
                    {"name": "vision", "desc": "inspect images", "provider_id": "p_vis"},
                    {"name": "audio", "desc": "inspect audio", "provider_id": "p_aud"},
                ],
            }
        )
        try:
            harness.context.register_provider("p_vis")
            harness.context.register_provider("p_aud")
            harness.server.set_default_gemini("vision", 0.94)

            # Case A: 6 images + Reply(chain=[At(bot_1)]) in group -> capped at <= 4 media blocks
            six_imgs = [
                make_media_image(harness.make_temp_file(f"p13_{i}.png", TINY_PNG_BYTES))
                for i in range(6)
            ]
            ev_count = build_event(
                message_str="",
                is_private=False,
                is_wake=True,
                self_id="bot_1",
                components=[
                    Reply(id="r1", sender_id="other_user", chain=[At(qq="bot_1")]),
                    *six_imgs,
                ],
            )
            await harness.run_message_route(ev_count)
            self.assertEqual(len(harness.server.gemini_requests), 1)
            inp_a = harness.server.gemini_requests[0].json_body["input"]
            self.assertIsInstance(inp_a, list)
            self.assertEqual(inp_a[0]["type"], "text")
            self.assertTrue(inp_a[0]["text"].strip())
            self.assertFalse(inp_a[0]["text"].rstrip().endswith(":"))
            media_a = [b for b in inp_a if b.get("type") in ("image", "audio")]
            self.assertEqual(len(media_a), 4)
            self.assertEqual(ev_count.get_extra("selected_provider"), "p_vis")

            # Case B: Two 8 MiB images + 1 audio via Reply(chain=[At(bot_1)]) -> <= 14 MiB total cap
            harness.server.clear_requests()
            harness.server.set_default_gemini("audio", 0.92)
            eight_mb_1 = b"\x89PNG\r\n\x1a\n" + (b"1" * (8 * 1024 * 1024))
            eight_mb_2 = b"\x89PNG\r\n\x1a\n" + (b"2" * (8 * 1024 * 1024))
            p_big1 = harness.make_temp_file("eight_1.png", eight_mb_1)
            p_big2 = harness.make_temp_file("eight_2.png", eight_mb_2)
            p_wav = harness.make_temp_file("tiny.wav", TINY_WAV_BYTES)
            reply_with_audio = Reply(
                id="r2",
                sender_id="other_user",
                chain=[At(qq="bot_1")],
            )
            reply_with_audio.chain.append(make_media_audio(convert_result=str(p_wav)))
            ev_bytes = build_event(
                message_str="check attachments",
                is_private=False,
                is_wake=True,
                self_id="bot_1",
                components=[
                    reply_with_audio,
                    make_media_image(p_big1),
                    make_media_image(p_big2),
                ],
            )
            await harness.run_message_route(ev_bytes)
            self.assertEqual(len(harness.server.gemini_requests), 1)
            inp_b = harness.server.gemini_requests[0].json_body["input"]
            media_b = [b for b in inp_b if b.get("type") in ("image", "audio")]
            total_decoded = sum(len(base64.b64decode(b["data"])) for b in media_b)
            self.assertLessEqual(total_decoded, 14 * 1024 * 1024)
            self.assertEqual(len([b for b in media_b if b.get("type") == "image"]), 1)
            audio_blocks = [b for b in media_b if b.get("type") == "audio"]
            self.assertEqual(len(audio_blocks), 1)
            self.assertEqual(base64.b64decode(audio_blocks[0]["data"]), TINY_WAV_BYTES)
            self.assertEqual(ev_bytes.get_extra("selected_provider"), "p_aud")
        finally:
            await harness.close()

    async def test_p14_multiturn_on_llm_request_priority_ordering_and_system_prompt_invariance(self) -> None:
        """Multi-turn on_llm_request priority=100 -> mid(0) -> priority=-100 & system_prompt invariance."""
        harness = await PluginHarness.create(
            agents=[
                {
                    "name": "mentor",
                    "desc": "mentoring",
                    "provider_id": "p_m",
                    "persona_id": "mentor_p",
                    "system_prompt": "MENTOR_TAIL",
                    "tools": ["t_keep"],
                }
            ]
        )
        try:
            harness.context.register_provider("p_m")
            harness.context.persona_manager.add_persona("mentor_p", "Patient mentor.")
            harness.server.set_default_jev("mentor", 0.96)

            orig_ts = build_toolset([("t_keep", "m.k"), ("t_drop", "m.d")])
            orig_names = list(orig_ts.names())
            observed_mid_snapshots: list[tuple[list[str], list[str]]] = []

            for turn in (1, 2):
                ev = build_event(message_str=f"turn {turn}", session_id="s_prio")
                req = build_provider_request(
                    prompt=f"turn {turn}",
                    system_prompt="IMMUTABLE_BASE",
                    func_tool=orig_ts,
                )

                async def _mid_hook(_ev, r, t=turn):
                    observed_mid_snapshots.append(
                        (
                            list(r.func_tool.names()),
                            [_extract_part_text(p) for p in r.extra_user_content_parts],
                        )
                    )
                    self.assertNotIn(
                        "MENTOR_TAIL",
                        "\n".join(_extract_part_text(p) for p in r.extra_user_content_parts),
                    )
                    r.extra_user_content_parts.append(TextPart(text=f"MEM_P0_T{t}"))

                resp, run_ctx = await harness.run_full_turn(
                    ev, req, mid_priority_hook=_mid_hook
                )
                self.assertEqual(resp.role, "assistant")
                self.assertEqual(req.system_prompt, "IMMUTABLE_BASE")
                self.assertEqual(req.func_tool.names(), ["t_keep"])
                self.assertEqual(orig_ts.names(), orig_names)
                self.assertEqual(len(req.extra_user_content_parts), 2)
                self.assertEqual(
                    _extract_part_text(req.extra_user_content_parts[0]), f"MEM_P0_T{turn}"
                )
                tail_part = req.extra_user_content_parts[1]
                self.assertTrue(getattr(tail_part, "_no_save", False))
                self.assertIn("Patient mentor.", tail_part.text)
                self.assertIn("MENTOR_TAIL", tail_part.text)

                dumped = dump_messages_with_checkpoints(
                    build_run_context(
                        harness.context,
                        ev,
                        [("user", [TextPart(text=f"turn {turn}"), tail_part])],
                    ).messages
                )
                self.assertNotIn("MENTOR_TAIL", json.dumps(dumped, ensure_ascii=False))
                self.assertEqual(len(run_ctx.messages), 2)

            self.assertEqual(observed_mid_snapshots, [(["t_keep"], []), (["t_keep"], [])])
        finally:
            await harness.close()

    async def test_p15_terminate_resource_cleanup_and_reload_on_updated_astrbot_config(self) -> None:
        """PluginHarness.close()/terminate() 0 ResourceWarning + reload_module=True jev->gemini."""
        with tempfile.TemporaryDirectory(prefix="astrbot_cfg_p15_") as cfg_dir:
            cfg_path = Path(cfg_dir) / "plugin_cfg.json"
            schema = json.loads((PLUGIN_ROOT / "_conf_schema.json").read_text(encoding="utf-8"))

            def _make_jev_cfg(srv) -> AstrBotConfig:
                raw = {
                    "decision_backend": "jev",
                    "typesafe_api_key": "jev-k-p15",
                    "api_url": srv.jev_url,
                    "agents": [
                        {
                            "__template_key": "agent",
                            "name": "coder",
                            "desc": "write code",
                            "provider_id": "p_jev",
                        }
                    ],
                }
                _validate_config_against_schema(raw)
                cfg_path.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
                return AstrBotConfig(config_path=str(cfg_path), schema=schema)

            gc.collect()
            h1: PluginHarness | None = None
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ResourceWarning)
                h1 = await PluginHarness.create(config_factory=_make_jev_cfg)
                try:
                    h1.context.register_provider("p_jev")
                    h1.server.set_default_jev("coder", 0.94)
                    ev1 = build_event(message_str="write python")
                    req1 = build_provider_request(prompt="write python")
                    await h1.run_full_turn(ev1, req1)
                    self.assertEqual(len(h1.server.jev_requests), 1)
                    self.assertEqual(ev1.get_extra("selected_provider"), "p_jev")
                    await h1.plugin.terminate()
                    await h1.plugin.terminate()  # Idempotent
                finally:
                    if h1 is not None:
                        await h1.close()
                        h1 = None
                gc.collect()
            res_warns = [w for w in caught if issubclass(w.category, ResourceWarning)]
            self.assertEqual(res_warns, [])

            # Fresh plugin reload on updated AstrBotConfig switching jev -> gemini
            load_plugin_class(reload_module=True)
            cfg_path2 = Path(cfg_dir) / "plugin_cfg_v2.json"

            def _make_gem_cfg(srv) -> AstrBotConfig:
                raw = {
                    "decision_backend": "gemini",
                    "gemini_api_key": "gem-k-p15",
                    "gemini_api_url": srv.gemini_base_url,
                    "agents": [
                        {
                            "__template_key": "agent",
                            "name": "coder",
                            "desc": "write code",
                            "provider_id": "p_gem",
                            "fallback_provider_ids": ["p_gem_fb"],
                            "system_prompt": "RELOADED_TAIL",
                            "tools": ["allowed_tool"],
                        },
                        {
                            "__template_key": "agent",
                            "name": "chat",
                            "desc": "general chat",
                            "provider_id": "p_chat",
                        },
                    ],
                }
                _validate_config_against_schema(raw)
                cfg_path2.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
                return AstrBotConfig(config_path=str(cfg_path2), schema=schema)

            h2 = await PluginHarness.create(config_factory=_make_gem_cfg)
            try:
                h2.context.register_provider("p_gem")
                fb2 = h2.context.register_provider(
                    "p_gem_fb",
                    [LLMResponse(role="assistant", completion_text="Reloaded fallback ok")],
                )
                h2.context.register_provider("p_chat")
                h2.server.set_default_gemini("coder", 0.93)

                handlers = get_plugin_handlers(h2.plugin)
                self.assertEqual(len(handlers.get(EventType.AdapterMessageEvent, [])), 1)
                self.assertEqual(len(handlers.get(EventType.OnLLMRequestEvent, [])), 2)
                self.assertEqual(len(handlers.get(EventType.OnLLMResponseEvent, [])), 1)
                self.assertEqual(len(handlers.get(EventType.OnAgentDoneEvent, [])), 1)

                orig_ts2 = build_toolset([("allowed_tool", "m.ok"), ("blocked_tool", "m.no")])
                ev2 = build_event(message_str="write python after reload")
                req2 = build_provider_request(
                    prompt="write python after reload",
                    system_prompt="RELOADED_BASE_SYS",
                    func_tool=orig_ts2,
                )
                resp2, run_ctx2 = await h2.run_full_turn(
                    ev2,
                    req2,
                    primary_response=LLMResponse(role="err", completion_text="primary err"),
                )

                self.assertEqual(len(h2.server.jev_requests), 0)
                self.assertEqual(len(h2.server.gemini_requests), 1)
                self.assertEqual(ev2.get_extra("selected_provider"), "p_gem")
                self.assertIsNot(req2.func_tool, orig_ts2)
                self.assertEqual(req2.func_tool.names(), ["allowed_tool"])
                self.assertEqual(orig_ts2.names(), ["allowed_tool", "blocked_tool"])
                self.assertEqual(req2.system_prompt, "RELOADED_BASE_SYS")
                self.assertTrue(getattr(req2.extra_user_content_parts[-1], "_no_save", False))
                self.assertIn("RELOADED_TAIL", req2.extra_user_content_parts[-1].text)
                self.assertEqual(len(fb2.calls), 1)
                self.assertEqual(resp2.role, "assistant")
                self.assertEqual(resp2.completion_text, "Reloaded fallback ok")
                self.assertEqual(
                    _extract_message_text(run_ctx2.messages[-1].content),
                    "Reloaded fallback ok",
                )
            finally:
                await h2.close()

    async def test_p16_allow_insecure_http_url_completion_secret_redaction_and_total_failover_err(self) -> None:
        """allow_insecure_http=True + bare URL completion + key redaction + all-failover error."""
        secret_gem = "GEM_SECRET_REDACT_123"
        orig_request = aiohttp.ClientSession._request
        observed_urls: list[str] = []

        harness = await PluginHarness.create(
            config_factory=lambda srv: {
                "decision_backend": "gemini",
                "gemini_api_key": secret_gem,
                "gemini_api_url": f"http://gateway.example.test:{srv.port}",
                "allow_insecure_http": True,
                "agents": [
                    {
                        "name": "coder",
                        "desc": "write code",
                        "provider_id": "p_main",
                        "fallback_provider_ids": ["p_fb1", "p_fb2"],
                    },
                    {"name": "chat", "desc": "chat", "provider_id": "p_chat"},
                ],
            }
        )
        try:
            harness.context.register_provider("p_main")
            harness.context.register_provider("p_fb1", [RuntimeError("fb1 socket err")])
            harness.context.register_provider(
                "p_fb2", [LLMResponse(role="err", completion_text="fb2 503")]
            )
            harness.context.register_provider("p_chat")

            async def _intercept(session, method, str_or_url, *args, **kwargs):
                url_str = str(str_or_url)
                observed_urls.append(url_str)
                prefix = f"http://gateway.example.test:{harness.server.port}"
                if url_str.startswith(prefix):
                    str_or_url = harness.server.base_url + url_str[len(prefix):]
                return await orig_request(session, method, str_or_url, *args, **kwargs)

            with patch("aiohttp.ClientSession._request", new=_intercept), capture_astrbot_logs(
                logging.WARNING
            ) as logs:
                # 1. Oversized 401 containing secret key must be redacted
                oversized = (f"denied key={secret_gem} " + ("Q" * (96 * 1024))).encode("utf-8")
                harness.server.enqueue_response("/v1beta/decisions", status=401, raw_body=oversized)
                ev_401 = build_event(message_str="first probe", session_id="s_401")
                await harness.run_message_route(ev_401)
                self.assertIsNone(ev_401.get_extra("selected_provider"))

                # 2. Successful route over plain http:// (not upgraded) -> all fallbacks fail
                harness.server.set_default_gemini("coder", 0.95)
                ev_ok = build_event(message_str="second try", session_id="s_fail")
                req_ok = build_provider_request(prompt="second try")
                resp, run_ctx = await harness.run_full_turn(
                    ev_ok,
                    req_ok,
                    primary_response=LLMResponse(role="err", completion_text="primary err C"),
                )

            log_text = "\n".join(r.getMessage() for r in logs)
            self.assertNotIn(secret_gem, log_text)
            self.assertEqual(len(observed_urls), 2)
            self.assertTrue(
                all(
                    u == f"http://gateway.example.test:{harness.server.port}/v1beta/decisions"
                    for u in observed_urls
                )
            )
            self.assertEqual(ev_ok.get_extra("selected_provider"), "p_main")
            self.assertEqual(resp.role, "err")
            self.assertEqual(_extract_message_text(run_ctx.messages[-1].content), "primary err C")
        finally:
            await harness.close()


if __name__ == "__main__":
    unittest.main()
