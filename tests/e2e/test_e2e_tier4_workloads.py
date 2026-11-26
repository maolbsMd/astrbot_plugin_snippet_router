"""Tier 4 Opaque-Box Real-World Application Workloads (W01-W08).

Drives multi-step end-to-end user workloads through full AstrBot lifecycle
pipelines (``on_message_route`` -> ``on_llm_request`` -> ``provider`` /
``on_llm_response`` -> ``on_agent_done``) against real ``aiohttp.web`` mock
servers.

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
import warnings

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


class TestTier4RealWorldWorkloads(unittest.IsolatedAsyncioTestCase):
    async def test_w01_multiturn_jev_coding_math_tutor_conversation(self) -> None:
        """W01: 4-turn private Jev coding/math conversation + miss clearing _last_agent."""
        harness = await PluginHarness.create(
            config_factory=lambda srv: {
                "decision_backend": "jev",
                "typesafe_api_key": "jev-w01-key",
                "api_url": srv.jev_url,
                "min_confidence": 0.55,
                "share_context_with_jev": True,
                "history_rounds": 2,
                "agents": [
                    {
                        "name": "coder",
                        "desc": "coding & implementation",
                        "persona_id": "p_dev_persona",
                        "provider_id": "p_coder",
                        "system_prompt": "CODER_RULES",
                        "tools": ["code_exec", "lint_check"],
                    },
                    {
                        "name": "math_tutor",
                        "desc": "math proofs & complexity",
                        "persona_id": "p_math_persona",
                        "provider_id": "p_math",
                        "system_prompt": "MATH_RULES",
                        "tools": ["sym_calc"],
                    },
                    {
                        "name": "casual",
                        "desc": "small talk",
                        "provider_id": "p_casual",
                        "tools": ["*"],
                    },
                ],
            }
        )
        try:
            harness.context.register_provider("p_coder")
            harness.context.register_provider("p_math")
            harness.context.register_provider("p_casual")
            harness.context.persona_manager.add_persona("p_dev_persona", "Pragmatic Python dev.")
            harness.context.persona_manager.add_persona("p_math_persona", "Rigorous math tutor.")

            base_tools = build_toolset(
                [("sym_calc", "m.math"), ("lint_check", "m.code"), ("code_exec", "m.code")]
            )
            base_tools_id = id(base_tools.tools)
            base_tools_names = list(base_tools.names())
            sess = "w01_private_sess"
            history_rows: list[dict[str, str]] = []

            # Turn 1 -> coder (0.93)
            harness.server.enqueue_response(
                "/v1/systemone",
                status=200,
                json_body={"answers": {"agent": {"choice": "coder", "confidence": 0.93}}},
            )
            ev1 = build_event(message_str="Write binary search in Python", session_id=sess)
            req1 = build_provider_request(
                prompt="Write binary search in Python",
                system_prompt="MAIN_PREFIX_SYS",
                func_tool=base_tools,
            )
            resp1, _ = await harness.run_full_turn(ev1, req1)
            self.assertEqual(resp1.role, "assistant")
            self.assertEqual(ev1.get_extra("selected_provider"), "p_coder")
            self.assertEqual(req1.func_tool.names(), ["code_exec", "lint_check"])
            self.assertEqual(req1.system_prompt, "MAIN_PREFIX_SYS")
            part1 = req1.extra_user_content_parts[-1]
            self.assertTrue(getattr(part1, "_no_save", False))
            self.assertIn("Pragmatic Python dev.", part1.text)
            self.assertIn("CODER_RULES", part1.text)

            history_rows.extend(
                [
                    {"role": "user", "content": "Write binary search in Python"},
                    {"role": "assistant", "content": "def binary_search(arr, x): ..."},
                ]
            )
            harness.context.conversation_manager.seed_history(ev1.unified_msg_origin, history_rows)

            # Turn 2 -> math_tutor (0.88), sees T1 history & coder hint
            harness.server.enqueue_response(
                "/v1/systemone",
                status=200,
                json_body={"answers": {"agent": {"choice": "math_tutor", "confidence": 0.88}}},
            )
            ev2 = build_event(message_str="Explain its time complexity", session_id=sess)
            req2 = build_provider_request(
                prompt="Explain its time complexity",
                system_prompt="MAIN_PREFIX_SYS",
                func_tool=base_tools,
            )
            await harness.run_full_turn(ev2, req2)
            state2 = harness.server.jev_requests[1].json_body["state"]
            self.assertIn("Write binary search in Python", state2)
            self.assertIn("coder", state2)
            self.assertEqual(ev2.get_extra("selected_provider"), "p_math")
            self.assertEqual(req2.func_tool.names(), ["sym_calc"])
            self.assertEqual(req2.system_prompt, "MAIN_PREFIX_SYS")
            part2 = req2.extra_user_content_parts[-1]
            self.assertTrue(getattr(part2, "_no_save", False))
            self.assertIn("Rigorous math tutor.", part2.text)
            self.assertIn("MATH_RULES", part2.text)

            history_rows.extend(
                [
                    {"role": "user", "content": "Explain its time complexity"},
                    {"role": "assistant", "content": "It runs in O(log n)."},
                ]
            )
            harness.context.conversation_manager.seed_history(ev2.unified_msg_origin, history_rows)

            # Turn 3 -> low-confidence miss (0.40 < 0.55) clears _last_agent
            harness.server.enqueue_response(
                "/v1/systemone",
                status=200,
                json_body={"answers": {"agent": {"choice": "casual", "confidence": 0.40}}},
            )
            ev3 = build_event(message_str="What is for dinner?", session_id=sess)
            req3 = build_provider_request(
                prompt="What is for dinner?",
                system_prompt="MAIN_PREFIX_SYS",
                func_tool=base_tools,
            )
            await harness.run_full_turn(ev3, req3)
            self.assertIsNone(ev3.get_extra("selected_provider"))
            self.assertIs(req3.func_tool, base_tools)
            self.assertEqual(req3.extra_user_content_parts, [])
            self.assertEqual(req3.system_prompt, "MAIN_PREFIX_SYS")

            # Turn 4 -> coder (0.90), state MUST NOT contain cleared math_tutor hint
            harness.server.enqueue_response(
                "/v1/systemone",
                status=200,
                json_body={"answers": {"agent": {"choice": "coder", "confidence": 0.90}}},
            )
            ev4 = build_event(message_str="Continue coding iterative version", session_id=sess)
            req4 = build_provider_request(
                prompt="Continue coding iterative version",
                system_prompt="MAIN_PREFIX_SYS",
                func_tool=base_tools,
            )
            await harness.run_full_turn(ev4, req4)
            state4 = harness.server.jev_requests[3].json_body["state"]
            self.assertNotIn("上一轮由代理[math_tutor]", state4)
            self.assertEqual(ev4.get_extra("selected_provider"), "p_coder")
            self.assertEqual(id(base_tools.tools), base_tools_id)
            self.assertEqual(base_tools.names(), base_tools_names)
        finally:
            await harness.close()

    async def test_w02_noisy_group_chat_triage(self) -> None:
        """W02: Group chat noise/command filtering vs AtAll image, Reply, At-in-Reply, wake_prefix."""
        harness = await PluginHarness.create(
            config_factory=lambda srv: {
                "decision_backend": "jev",
                "typesafe_api_key": "k",
                "api_url": srv.jev_url,
                "only_wake_in_group": True,
                "skip_commands": True,
                "agents": [
                    {
                        "name": "coder",
                        "desc": "coding & images",
                        "provider_id": "p_coder",
                        "system_prompt": "CODER_GROUP_TAIL",
                        "tools": ["t_code"],
                    },
                    {
                        "name": "search",
                        "desc": "search docs",
                        "provider_id": "p_search",
                        "system_prompt": "SEARCH_GROUP_TAIL",
                        "tools": ["t_search"],
                    },
                ],
            },
            wake_prefixes=["牧奈", "bot:"],
        )
        try:
            harness.context.register_provider("p_coder")
            harness.context.register_provider("p_search")

            async def _by_msg(cap: CapturedRequest) -> web.Response:
                st = cap.json_body.get("state", "")
                cur = st.rsplit("用户当前输入:", 1)[-1]
                choice = "search" if "search" in cur else "coder"
                return web.json_response(
                    {"answers": {"agent": {"choice": choice, "confidence": 0.94}}}
                )

            harness.server.set_handler("/v1/systemone", _by_msg)
            bot_id = "bot_1"
            orig_ts = build_toolset([("t_code", "m.c"), ("t_search", "m.s")])

            # 1-4: Noise / other-mention / /help command -> 0 HTTP calls
            skipped_cases = [
                ("chatter_not_wake", "", False, [Plain("casual chatter")], "casual chatter"),
                ("chatter_unaddressed", "", True, [Plain("anyone free?")], "anyone free?"),
                ("at_other", "", True, [At(qq="u_other"), Plain(" hi")], "hi"),
                ("slash_help", "", True, [At(qq=bot_id), Plain(" /help")], "/help"),
            ]
            for label, _p, wake_flag, comps, msg_str in skipped_cases:
                ev = build_event(
                    message_str=msg_str,
                    is_private=False,
                    is_wake=wake_flag,
                    self_id=bot_id,
                    components=comps,
                    session_id="grp_w02",
                )
                req = build_provider_request(
                    prompt=msg_str, system_prompt="GRP_SYS", func_tool=orig_ts
                )
                await harness.run_full_turn(ev, req)
                self.assertIsNone(ev.get_extra("selected_provider"), f"unexpected route on {label}")
                self.assertIs(req.func_tool, orig_ts)
                self.assertEqual(req.extra_user_content_parts, [])

            self.assertEqual(len(harness.server.jev_requests), 0)

            # 5-8: AtAll pure-image, Reply to bot, At self inside Reply.chain, wake_prefix text
            routed_cases = [
                (
                    "at_all_pure_image",
                    "",
                    [AtAll(), make_media_image()],
                    "p_coder",
                    ["t_code"],
                    "CODER_GROUP_TAIL",
                ),
                (
                    "reply_to_bot",
                    "retry code",
                    [Reply(id="r1", sender_id=bot_id, chain=[]), Plain(" retry code")],
                    "p_coder",
                    ["t_code"],
                    "CODER_GROUP_TAIL",
                ),
                (
                    "at_in_reply_chain",
                    "check search results",
                    [Reply(id="r2", sender_id="u_other", chain=[At(qq=bot_id)]), Plain(" check search results")],
                    "p_search",
                    ["t_search"],
                    "SEARCH_GROUP_TAIL",
                ),
                (
                    "wake_prefix_text",
                    "search docs",
                    [Plain("牧奈 search docs")],
                    "p_search",
                    ["t_search"],
                    "SEARCH_GROUP_TAIL",
                ),
            ]
            for label, msg_str, comps, exp_pid, exp_tools, exp_tail in routed_cases:
                ev = build_event(
                    message_str=msg_str,
                    is_private=False,
                    is_wake=True,
                    self_id=bot_id,
                    components=comps,
                    session_id="grp_w02",
                )
                req = build_provider_request(
                    prompt=msg_str, system_prompt="GRP_SYS", func_tool=orig_ts
                )
                await harness.run_full_turn(ev, req)
                self.assertEqual(ev.get_extra("selected_provider"), exp_pid, f"failed on {label}")
                self.assertEqual(req.func_tool.names(), exp_tools)
                self.assertEqual(req.system_prompt, "GRP_SYS")
                self.assertIn(exp_tail, _extract_part_text(req.extra_user_content_parts[-1]))

            self.assertEqual(len(harness.server.jev_requests), 4)
        finally:
            await harness.close()

    async def test_w03_multimodal_customer_support_gemini_and_400_fallback(self) -> None:
        """W03: Gemini voice/image triage, >14 MiB & per-file caps, SSRF skip, 400 text fallback."""
        harness = await PluginHarness.create(
            config_factory=lambda srv: {
                "decision_backend": "gemini",
                "gemini_api_key": "gem-w03-key",
                "gemini_api_url": srv.gemini_url,
                "gemini_multimodal": True,
                "media_max_mb": 5.0,
                "only_wake_in_group": True,
                "agents": [
                    {
                        "name": "vision",
                        "desc": "image diagnostics",
                        "persona_id": "vis_p",
                        "provider_id": "p_vis",
                    },
                    {
                        "name": "voice",
                        "desc": "voice transcription",
                        "provider_id": "p_aud",
                        "system_prompt": "Transcribe audio carefully.",
                    },
                    {"name": "general", "desc": "general support", "provider_id": "p_gen"},
                ],
            }
        )
        try:
            harness.context.register_provider("p_vis")
            harness.context.register_provider("p_aud")
            harness.context.register_provider("p_gen")
            harness.context.persona_manager.add_persona("vis_p", "Image diagnostics specialist.")

            # T1: Private pure-image (message_str="")
            harness.server.set_default_gemini("vision", 0.94)
            img_p = harness.make_temp_file("t1.png", TINY_PNG_BYTES)
            ev1 = build_event(message_str="", is_private=True, components=[make_media_image(img_p)])
            req1 = build_provider_request(prompt="", system_prompt="SUPPORT_SYS")
            await harness.run_full_turn(ev1, req1)
            inp1 = harness.server.gemini_requests[0].json_body["input"]
            self.assertIsInstance(inp1, list)
            self.assertTrue(any(b.get("type") == "image" for b in inp1))
            self.assertEqual(ev1.get_extra("selected_provider"), "p_vis")
            self.assertIn("Image diagnostics specialist.", req1.extra_user_content_parts[-1].text)

            # T2: Group @bot + Reply with Record WAV + 6MB skipped (>5MB) + 14MB total cap burst
            harness.server.clear_requests()
            harness.server.set_default_gemini("voice", 0.92)
            wav_p = harness.make_temp_file("reply_voice.wav", TINY_WAV_BYTES)
            over_6mb = b"\x89PNG\r\n\x1a\n" + (b"X" * (6 * 1024 * 1024))
            four_mb = b"\x89PNG\r\n\x1a\n" + (b"Y" * (4 * 1024 * 1024))
            p_6mb = harness.make_temp_file("six_mb.png", over_6mb)
            p_4a = harness.make_temp_file("four_a.png", four_mb)
            p_4b = harness.make_temp_file("four_b.png", four_mb)
            p_4c = harness.make_temp_file("four_c.png", four_mb)
            p_4d = harness.make_temp_file("four_d.png", four_mb)

            ev2 = build_event(
                message_str="",
                is_private=False,
                is_wake=True,
                self_id="bot_1",
                components=[
                    At(qq="bot_1"),
                    Reply(id="r_v", sender_id="u1", chain=[make_media_record(wav_p)]),
                    make_media_image(p_6mb),
                    make_media_image(p_4a),
                    make_media_image(p_4b),
                    make_media_image(p_4c),
                    make_media_image(p_4d),
                ],
            )
            req2 = build_provider_request(prompt="", system_prompt="SUPPORT_SYS")
            await harness.run_full_turn(ev2, req2)
            inp2 = harness.server.gemini_requests[0].json_body["input"]
            self.assertIsInstance(inp2, list)
            media2 = [b for b in inp2 if b.get("type") in ("image", "audio")]
            total_bytes2 = sum(len(base64.b64decode(b["data"])) for b in media2)
            self.assertLessEqual(total_bytes2, 14 * 1024 * 1024)
            self.assertLessEqual(len(media2), 4)
            self.assertTrue(any(b.get("type") == "audio" for b in media2))
            self.assertEqual(ev2.get_extra("selected_provider"), "p_aud")
            self.assertIn("Transcribe audio carefully.", req2.extra_user_content_parts[-1].text)

            # T3: Image + SSRF https://169.254.169.254 skipped + transient 400 -> text-only retry
            harness.server.clear_requests()

            async def _reject_mm_then_ok(cap: CapturedRequest) -> web.Response:
                if isinstance(cap.json_body.get("input"), list):
                    return web.json_response({"error": "bad multimodal"}, status=400)
                return web.json_response(
                    {"answers": {"agent": {"choice": "vision", "confidence": 0.91}}}
                )

            harness.server.set_handler("/v1beta/decisions", _reject_mm_then_ok)
            ev3 = build_event(
                message_str="check screenshot error",
                is_private=True,
                components=[
                    Plain(text="check screenshot error"),
                    make_media_image(img_p),
                    make_media_image(convert_result="https://169.254.169.254/latest/meta-data"),
                ],
            )
            req3 = build_provider_request(
                prompt="check screenshot error", system_prompt="SUPPORT_SYS"
            )
            await harness.run_full_turn(ev3, req3)

            self.assertEqual(len(harness.server.gemini_requests), 2)
            first_inp3 = harness.server.gemini_requests[0].json_body["input"]
            retry_inp3 = harness.server.gemini_requests[1].json_body["input"]
            self.assertIsInstance(first_inp3, list)
            self.assertEqual(len([b for b in first_inp3 if b.get("type") == "image"]), 1)
            self.assertIsInstance(retry_inp3, str)
            self.assertIn("check screenshot error", retry_inp3)
            self.assertEqual(ev3.get_extra("selected_provider"), "p_vis")
        finally:
            await harness.close()

    async def test_w04_high_concurrency_multi_user_burst(self) -> None:
        """W04: 12 concurrent turns hitting max_concurrency=3, mixing hits, misses & failovers."""
        harness = await PluginHarness.create(
            config_factory=lambda srv: {
                "decision_backend": "jev",
                "typesafe_api_key": "k",
                "api_url": srv.jev_url,
                "max_concurrency": 3,
                "jev_timeout": 2.0,
                "min_confidence": 0.55,
                "agents": [
                    {
                        "name": "coder",
                        "desc": "code",
                        "provider_id": "p_coder",
                        "persona_id": "p_code",
                        "system_prompt": "TAIL_CODER",
                        "tools": ["t_code"],
                    },
                    {
                        "name": "writer",
                        "desc": "write",
                        "provider_id": "p_writer",
                        "fallback_provider_ids": ["p_writer_fb"],
                        "persona_id": "p_write",
                        "system_prompt": "TAIL_WRITER",
                        "tools": ["t_write"],
                    },
                    {
                        "name": "analyst",
                        "desc": "analyze",
                        "provider_id": "p_analyst",
                        "tools": ["t_ana"],
                    },
                ],
            }
        )
        try:
            harness.context.register_provider("p_coder")
            harness.context.register_provider("p_writer")
            harness.context.register_provider("p_analyst")
            fb_responses = [
                LLMResponse(role="assistant", completion_text=f"WRITER_RECOVERED_{i}")
                for i in range(4)
            ]
            harness.context.register_provider("p_writer_fb", fb_responses)
            harness.context.persona_manager.add_persona("p_code", "Coder Persona")
            harness.context.persona_manager.add_persona("p_write", "Writer Persona")

            async def _handler(cap: CapturedRequest) -> web.Response:
                st = cap.json_body.get("state", "")
                await asyncio.sleep(0.05)
                if "TAG_CODER" in st:
                    return web.json_response(
                        {"answers": {"agent": {"choice": "coder", "confidence": 0.94}}}
                    )
                if "TAG_WRITER" in st:
                    return web.json_response(
                        {"answers": {"agent": {"choice": "writer", "confidence": 0.91}}}
                    )
                return web.json_response(
                    {"answers": {"agent": {"choice": "analyst", "confidence": 0.20}}}
                )

            harness.server.set_handler("/v1/systemone", _handler)

            n_users = 12
            barrier = asyncio.Barrier(n_users)

            async def _user_turn(idx: int):
                kind = idx % 3  # 0=coder hit, 1=writer failover, 2=analyst low-conf miss
                tag = ("TAG_CODER", "TAG_WRITER", "TAG_MISS")[kind]
                ev = build_event(message_str=f"{tag} user {idx}", session_id=f"u_burst_{idx}")
                orig_ts = build_toolset(
                    [("t_code", "m.c"), ("t_write", "m.w"), ("t_ana", "m.a")]
                )
                req = build_provider_request(
                    prompt=f"{tag} user {idx}", system_prompt="BURST_SYS", func_tool=orig_ts
                )
                try:
                    await harness.run_message_route(ev)
                except BaseException:
                    await barrier.abort()
                    raise
                await asyncio.wait_for(barrier.wait(), timeout=5.0)
                await harness.run_llm_request(ev, req)
                primary = (
                    LLMResponse(role="err", completion_text=f"writer err {idx}")
                    if kind == 1
                    else LLMResponse(role="assistant", completion_text=f"primary ok {idx}")
                )
                run_ctx = build_run_context(
                    harness.context,
                    ev,
                    [("user", f"{tag} user {idx}"), ("assistant", primary.completion_text)],
                )
                await MainAgentHooks().on_agent_done(run_ctx, primary)
                return idx, kind, ev, req, orig_ts, primary, run_ctx

            results = await asyncio.gather(*(_user_turn(i) for i in range(n_users)))
            self.assertLessEqual(harness.server.max_observed_concurrent, 3)
            self.assertEqual(len(harness.server.jev_requests), 12)

            seen_failover_texts: set[str] = set()
            for idx, kind, ev, req, orig_ts, resp, run_ctx in results:
                self.assertEqual(req.system_prompt, "BURST_SYS")
                self.assertEqual(orig_ts.names(), ["t_code", "t_write", "t_ana"])
                if kind == 0:
                    self.assertEqual(ev.get_extra("selected_provider"), "p_coder")
                    self.assertEqual(
                        getattr(ev.get_extra("snippet_router_decision"), "agent_name", None),
                        "coder",
                    )
                    self.assertIsNone(ev.get_extra("snippet_router_failover_text"))
                    self.assertEqual(req.func_tool.names(), ["t_code"])
                    self.assertIn("TAIL_CODER", req.extra_user_content_parts[-1].text)
                elif kind == 1:
                    self.assertEqual(ev.get_extra("selected_provider"), "p_writer")
                    self.assertEqual(req.func_tool.names(), ["t_write"])
                    self.assertIn("TAIL_WRITER", req.extra_user_content_parts[-1].text)
                    fb_txt = ev.get_extra("snippet_router_failover_text")
                    self.assertTrue(str(fb_txt).startswith("WRITER_RECOVERED_"))
                    seen_failover_texts.add(fb_txt)
                    self.assertEqual(resp.role, "assistant")
                    self.assertEqual(resp.completion_text, fb_txt)
                    self.assertEqual(_extract_message_text(run_ctx.messages[-1].content), fb_txt)
                else:
                    self.assertIsNone(ev.get_extra("selected_provider"))
                    self.assertIsNone(ev.get_extra("snippet_router_decision"))
                    self.assertIs(req.func_tool, orig_ts)
                    self.assertEqual(req.extra_user_content_parts, [])
                    self.assertEqual(
                        _extract_message_text(run_ctx.messages[-1].content), f"primary ok {idx}"
                    )
            self.assertEqual(len(seen_failover_texts), 4)
        finally:
            await harness.close()

    async def test_w05_prefix_cache_invariance_and_zero_history_pollution(self) -> None:
        """W05: 4 repeated turns preserve system_prompt, deterministic ToolSet order, and _no_save."""
        harness = await PluginHarness.create(
            agents=[
                {
                    "name": "coder",
                    "desc": "code",
                    "provider_id": "p_coder",
                    "persona_id": "coder_p",
                    "system_prompt": "TAIL_RULE",
                    "tools": ["plugin_core", "m_tool"],
                }
            ]
        )
        try:
            harness.context.register_provider("p_coder")
            harness.context.persona_manager.add_persona("coder_p", "Prefix-safe coder persona.")
            harness.server.set_default_jev("coder", 0.96)

            perm_a = [("z_tool", "mod.core"), ("a_tool", "mod.core"), ("m_tool", "mod.ext"), ("ext_drop", "mod.ext")]
            perm_b = [("m_tool", "mod.ext"), ("z_tool", "mod.core"), ("ext_drop", "mod.ext"), ("a_tool", "mod.core")]

            with registered_star_plugins({"mod.core": "plugin_core", "mod.ext": "plugin_ext"}):
                seen_toolsets = []
                for turn in range(4):
                    specs = perm_a if turn % 2 == 0 else perm_b
                    base_ts = build_toolset(specs)
                    base_id = id(base_ts.tools)
                    base_names = list(base_ts.names())

                    ev = build_event(message_str=f"turn {turn}", session_id="w05_sess")
                    req = build_provider_request(
                        prompt=f"turn {turn}",
                        system_prompt="STATIC_PREFIX_SYSTEM",
                        func_tool=base_ts,
                    )

                    async def _mem_p0(_ev, r, t=turn):
                        r.extra_user_content_parts.append(TextPart(text=f"MEM_CTX_{t}"))

                    resp, _ = await harness.run_full_turn(
                        ev, req, mid_priority_hook=_mem_p0
                    )
                    self.assertEqual(resp.role, "assistant")
                    self.assertEqual(req.system_prompt, "STATIC_PREFIX_SYSTEM")
                    self.assertIsNot(req.func_tool, base_ts)
                    self.assertEqual(req.func_tool.names(), ["a_tool", "m_tool", "z_tool"])
                    self.assertEqual(id(base_ts.tools), base_id)
                    self.assertEqual(base_ts.names(), base_names)
                    seen_toolsets.append(req.func_tool)

                    self.assertEqual(len(req.extra_user_content_parts), 2)
                    self.assertEqual(
                        _extract_part_text(req.extra_user_content_parts[0]), f"MEM_CTX_{turn}"
                    )
                    tail_part = req.extra_user_content_parts[1]
                    self.assertIsInstance(tail_part, TextPart)
                    self.assertTrue(getattr(tail_part, "_no_save", False))
                    self.assertTrue(tail_part.model_dump_for_context().get("_no_save"))
                    self.assertIn("Prefix-safe coder persona.", tail_part.text)
                    self.assertIn("TAIL_RULE", tail_part.text)

                    temp_ctx = build_run_context(
                        harness.context,
                        ev,
                        [("user", [TextPart(text=f"turn {turn}"), tail_part])],
                    )
                    dumped = json.dumps(
                        dump_messages_with_checkpoints(temp_ctx.messages), ensure_ascii=False
                    )
                    self.assertNotIn("TAIL_RULE", dumped)
                    self.assertNotIn("Prefix-safe coder persona.", dumped)

                # All 4 filtered ToolSet instances are distinct objects with identical ordering
                self.assertEqual(len({id(ts) for ts in seen_toolsets}), 4)
        finally:
            await harness.close()

    async def test_w06_primary_outage_sequential_failover_chain_and_history_repair(self) -> None:
        """W06: Primary err -> fallback_1 err -> fallback_2 ok -> tools cleared & history repaired."""
        harness = await PluginHarness.create(
            agents=[
                {
                    "name": "coder",
                    "desc": "code",
                    "provider_id": "p_main",
                    "fallback_provider_ids": ["p_fb1", "p_fb2"],
                    "system_prompt": "KEEP_ON_FAILOVER",
                },
                {
                    "name": "preflight_agent",
                    "desc": "missing primary",
                    "provider_id": "gone_p",
                    "fallback_provider_ids": ["p_fb1", "p_fb2"],
                    "system_prompt": "PREFLIGHT_TAIL",
                },
            ]
        )
        try:
            harness.context.register_provider("p_main")
            fb1 = harness.context.register_provider(
                "p_fb1",
                [
                    LLMResponse(role="err", completion_text="fb1 429"),
                    RuntimeError("fb1 network timeout"),
                ],
            )
            fb2 = harness.context.register_provider(
                "p_fb2",
                [
                    LLMResponse(role="assistant", completion_text="OK A from fb2"),
                    LLMResponse(role="assistant", completion_text="OK B from fb2"),
                    LLMResponse(role="err", completion_text="fb2 503 C"),
                ],
            )

            # Scenario A: p_main fails (role=err) -> fb1 fails (role=err) -> fb2 succeeds
            harness.server.set_default_jev("coder", 0.95)
            ev_a = build_event(message_str="solve A", session_id="s_a")
            req_a = build_provider_request(prompt="solve A")
            resp_a = LLMResponse(
                role="err",
                completion_text="primary err A",
                tools_call_name=["stale_fn"],
                tools_call_ids=["c1"],
                tools_call_args=[{"x": 1}],
            )
            ctx_a = build_run_context(
                harness.context, ev_a, [("user", "solve A"), ("assistant", "primary err A")]
            )
            await harness.run_full_turn(ev_a, req_a, primary_response=resp_a, run_context=ctx_a)

            self.assertEqual(len(fb1.calls), 1)
            self.assertEqual(len(fb2.calls), 1)
            self.assertTrue(
                any(
                    "KEEP_ON_FAILOVER" in _extract_part_text(p)
                    for p in (fb2.calls[0]["extra_user_content_parts"] or [])
                )
            )
            self.assertEqual(resp_a.role, "assistant")
            self.assertEqual(resp_a.completion_text, "OK A from fb2")
            self.assertEqual(resp_a.tools_call_name, [])
            self.assertEqual(resp_a.tools_call_ids, [])
            self.assertEqual(resp_a.tools_call_args, [])
            self.assertEqual(_extract_message_text(ctx_a.messages[-1].content), "OK A from fb2")

            # Scenario B: missing primary gone_p promotes p_fb1 -> runtime err skips p_fb1 -> p_fb2 OK
            harness.server.set_default_jev("preflight_agent", 0.95)
            ev_b = build_event(message_str="solve B", session_id="s_b")
            req_b = build_provider_request(prompt="solve B")
            resp_b = LLMResponse(role="err", completion_text="promoted fb1 err B")
            ctx_b = build_run_context(
                harness.context, ev_b, [("user", "solve B"), ("assistant", "promoted fb1 err B")]
            )
            await harness.run_full_turn(ev_b, req_b, primary_response=resp_b, run_context=ctx_b)
            self.assertEqual(ev_b.get_extra("selected_provider"), "p_fb1")
            self.assertEqual(len(fb1.calls), 1)  # p_fb1 was NOT re-called
            self.assertEqual(len(fb2.calls), 2)
            self.assertEqual(resp_b.role, "assistant")
            self.assertEqual(resp_b.completion_text, "OK B from fb2")
            self.assertEqual(_extract_message_text(ctx_b.messages[-1].content), "OK B from fb2")

            # Scenario C: p_main + fb1 (RuntimeError) + fb2 (role=err) all fail -> preserves primary
            harness.server.set_default_jev("coder", 0.95)
            ev_c = build_event(message_str="solve C", session_id="s_c")
            req_c = build_provider_request(prompt="solve C")
            resp_c, ctx_c = await harness.run_full_turn(
                ev_c,
                req_c,
                primary_response=LLMResponse(role="err", completion_text="primary fail C"),
            )
            self.assertEqual(len(fb1.calls), 2)
            self.assertEqual(len(fb2.calls), 3)
            self.assertEqual(resp_c.role, "err")
            self.assertEqual(_extract_message_text(ctx_c.messages[-1].content), "primary fail C")
        finally:
            await harness.close()

    async def test_w07_backend_outage_circuit_breaker_trip_and_cooldown_recovery(self) -> None:
        """W07: Backend outage -> 3-fail trip -> open pass-through -> >=60s recovery & streak reset."""
        script = f"""
import asyncio, sys, time
from unittest.mock import patch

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
        build_provider_request,
    )
    from astrbot.api.provider import LLMResponse

    async def main():
        global offset
        try:
            h = await PluginHarness.create(
                agents=[
                    {{"name": "coder", "desc": "code", "provider_id": "p_coder"}},
                    {{"name": "chat", "desc": "chat", "provider_id": "p_chat"}},
                ]
            )
        except PluginNotReadyError as exc:
            print(str(exc), file=sys.stderr)
            raise SystemExit(42)

        try:
            h.context.register_provider("p_coder")
            h.context.register_provider("p_chat")

            # Timeline T1..T9
            h.server.enqueue_response("/v1/systemone", status=200, json_body={{"answers": {{"agent": {{"choice": "coder", "confidence": 0.95}}}}}})  # T1
            h.server.enqueue_response("/v1/systemone", status=503, json_body={{"err": "down 1"}})  # T2
            h.server.enqueue_response("/v1/systemone", status=500, json_body={{"err": "down 2"}})  # T3
            h.server.enqueue_response("/v1/systemone", drop_connection=True)                      # T4
            h.server.enqueue_response("/v1/systemone", status=200, json_body={{"answers": {{"agent": {{"choice": "coder", "confidence": 0.94}}}}}})  # T7
            h.server.enqueue_response("/v1/systemone", status=503, json_body={{"err": "blip"}})    # T8
            h.server.enqueue_response("/v1/systemone", status=200, json_body={{"answers": {{"agent": {{"choice": "coder", "confidence": 0.96}}}}}})  # T9

            async def _turn(msg):
                ev = build_event(message_str=msg)
                req = build_provider_request(prompt=msg)
                resp, _ = await h.run_full_turn(
                    ev, req, primary_response=LLMResponse(role="assistant", completion_text=f"ok:{{msg}}")
                )
                return ev, resp

            # T1: healthy
            ev1, _ = await _turn("t1")
            assert ev1.get_extra("selected_provider") == "p_coder"
            assert len(h.server.jev_requests) == 1

            # T2-T4: 3 consecutive outage failures trip breaker
            for idx in (2, 3, 4):
                ev, resp = await _turn(f"t{{idx}}")
                assert ev.get_extra("selected_provider") is None
                assert resp.role == "assistant"
            assert len(h.server.jev_requests) == 4

            # T5 (+15s) & T6 (+30s, total 45s < 60s): breaker open -> 0 HTTP calls
            offset += 15.0
            ev5, resp5 = await _turn("t5")
            assert ev5.get_extra("selected_provider") is None
            assert resp5.completion_text == "ok:t5"
            offset += 30.0
            ev6, resp6 = await _turn("t6")
            assert ev6.get_extra("selected_provider") is None
            assert resp6.completion_text == "ok:t6"
            assert len(h.server.jev_requests) == 4

            # T7 (+20s, total 65s > 60s): cooldown elapsed -> automatic recovery
            offset += 20.0
            ev7, _ = await _turn("t7")
            assert len(h.server.jev_requests) == 5
            assert ev7.get_extra("selected_provider") == "p_coder"

            # T8 (single 503) + T9 (200): proves T7 reset failure streak
            ev8, _ = await _turn("t8")
            assert ev8.get_extra("selected_provider") is None
            ev9, _ = await _turn("t9")
            assert len(h.server.jev_requests) == 7
            assert ev9.get_extra("selected_provider") == "p_coder"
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

    async def test_w08_multi_agent_production_config_lifecycle_and_hot_reload(self) -> None:
        """W08: Schema-validated multi-agent AstrBotConfig -> routing -> terminate -> hot-reload."""
        with tempfile.TemporaryDirectory(prefix="astrbot_w08_") as cfg_dir:
            schema = json.loads((PLUGIN_ROOT / "_conf_schema.json").read_text(encoding="utf-8"))
            secret_jev = "PROD_JEV_SECRET_W08"
            secret_gem = "PROD_GEM_SECRET_W08"

            def _make_prod_jev_cfg(srv) -> AstrBotConfig:
                raw = {
                    "decision_backend": "jev",
                    "typesafe_api_key": secret_jev,
                    "api_url": f"http://localhost:{srv.port}/v1",
                    "allow_insecure_http": False,
                    "jev_model": "jev-latest",
                    "min_confidence": 0.55,
                    "max_concurrency": 4,
                    "agents": [
                        {
                            "__template_key": "agent",
                            "name": "研发助手.v1",
                            "desc": "FIRST_DEV",
                            "persona_id": "dev_p",
                            "provider_id": "p_dev",
                            "fallback_provider_ids": ["p_dev_fb"],
                            "system_prompt": "DEV_INST",
                            "tools": ["plugin_git", "exact_lint"],
                        },
                        {
                            "__template_key": "agent",
                            "name": "研发助手.v1",
                            "desc": "DUPLICATE_DEV",
                            "persona_id": "dev_p",
                            "provider_id": "p_dup_ignored",
                            "tools": ["*"],
                        },
                        {
                            "__template_key": "agent",
                            "name": "安全锁",
                            "desc": "LOCKED_NO_TOOLS",
                            "persona_id": "safe_p",
                            "provider_id": "p_safe",
                            "system_prompt": "",
                            "tools": [],
                        },
                        {
                            "__template_key": "agent",
                            "name": "通用助手",
                            "desc": "ADMIN_ALL_TOOLS",
                            "persona_id": "",
                            "provider_id": "p_admin",
                            "system_prompt": "ADMIN_INST",
                            "tools": ["*"],
                        },
                    ],
                }
                _validate_config_against_schema(raw)
                prod_jev_path = Path(cfg_dir) / "prod_jev.json"
                prod_jev_path.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
                return AstrBotConfig(config_path=str(prod_jev_path), schema=schema)

            gc.collect()
            h1: PluginHarness | None = None
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ResourceWarning)
                h1 = await PluginHarness.create(config_factory=_make_prod_jev_cfg)
                try:
                    h1.context.register_provider("p_dev")
                    dev_fb = h1.context.register_provider(
                        "p_dev_fb",
                        [LLMResponse(role="assistant", completion_text="Dev fallback ok")],
                    )
                    h1.context.register_provider("p_dup_ignored")
                    h1.context.register_provider("p_safe")
                    h1.context.register_provider("p_admin")
                    h1.context.persona_manager.add_persona("dev_p", "Senior developer.")
                    h1.context.persona_manager.add_persona("safe_p", "Zero-tool safety mode.")

                    orig_ts = build_toolset(
                        [
                            ("git_status", "ext.git"),
                            ("git_diff", "ext.git"),
                            ("exact_lint", "ext.other"),
                            ("other_tool", "ext.other"),
                            ("mcp_shell", None),
                        ]
                    )
                    orig_names = list(orig_ts.names())

                    with registered_star_plugins(
                        {"ext.git": "plugin_git", "ext.other": "plugin_other"}
                    ), capture_astrbot_logs(logging.DEBUG) as logs:
                        # 1. dev -> plugin_git + exact_lint
                        h1.server.set_default_jev("研发助手.v1", 0.95)
                        ev1 = build_event(message_str="check diff", session_id="s1")
                        req1 = build_provider_request(
                            prompt="check diff", system_prompt="PROD_SYS", func_tool=orig_ts
                        )
                        await h1.run_full_turn(ev1, req1)
                        criteria = h1.server.jev_requests[0].json_body["questions"]["agent"]["criteria"]
                        self.assertEqual(criteria["研发助手.v1"], "FIRST_DEV")
                        self.assertEqual(ev1.get_extra("selected_provider"), "p_dev")
                        self.assertEqual(req1.func_tool.names(), ["exact_lint", "git_diff", "git_status"])
                        part1 = req1.extra_user_content_parts[-1]
                        self.assertTrue(getattr(part1, "_no_save", False))
                        self.assertIn("Senior developer.", part1.text)
                        self.assertIn("DEV_INST", part1.text)
                        dumped1 = dump_messages_with_checkpoints(
                            build_run_context(
                                h1.context,
                                ev1,
                                [("user", [TextPart(text="check diff"), part1])],
                            ).messages
                        )
                        self.assertNotIn("DEV_INST", json.dumps(dumped1, ensure_ascii=False))
                        self.assertNotIn("Senior developer.", json.dumps(dumped1, ensure_ascii=False))

                        # 1b. dev failover -> p_dev_fb
                        ev1_fb = build_event(message_str="check diff fallback", session_id="s1_fb")
                        req1_fb = build_provider_request(
                            prompt="check diff fallback", system_prompt="PROD_SYS", func_tool=orig_ts
                        )
                        resp1_fb, run_ctx1_fb = await h1.run_full_turn(
                            ev1_fb,
                            req1_fb,
                            primary_response=LLMResponse(role="err", completion_text="p_dev 503"),
                        )
                        self.assertEqual(len(dev_fb.calls), 1)
                        self.assertEqual(resp1_fb.role, "assistant")
                        self.assertEqual(resp1_fb.completion_text, "Dev fallback ok")
                        self.assertEqual(
                            _extract_message_text(run_ctx1_fb.messages[-1].content),
                            "Dev fallback ok",
                        )

                        # 2. safe -> tools=[] (fail-closed)
                        h1.server.set_default_jev("安全锁", 0.92)
                        ev2 = build_event(message_str="pure answer", session_id="s2")
                        req2 = build_provider_request(
                            prompt="pure answer", system_prompt="PROD_SYS", func_tool=orig_ts
                        )
                        await h1.run_full_turn(ev2, req2)
                        self.assertEqual(ev2.get_extra("selected_provider"), "p_safe")
                        self.assertIsNot(req2.func_tool, orig_ts)
                        self.assertTrue(req2.func_tool.empty())
                        part2 = req2.extra_user_content_parts[-1]
                        self.assertTrue(getattr(part2, "_no_save", False))
                        self.assertIn("Zero-tool safety mode.", part2.text)
                        dumped2 = dump_messages_with_checkpoints(
                            build_run_context(
                                h1.context,
                                ev2,
                                [("user", [TextPart(text="pure answer"), part2])],
                            ).messages
                        )
                        self.assertNotIn("Zero-tool safety mode.", json.dumps(dumped2, ensure_ascii=False))

                        # 3. admin -> tools=["*"] (all 5 tools)
                        h1.server.set_default_jev("通用助手", 0.91)
                        ev3 = build_event(message_str="use any tool", session_id="s3")
                        req3 = build_provider_request(
                            prompt="use any tool", system_prompt="PROD_SYS", func_tool=orig_ts
                        )
                        await h1.run_full_turn(ev3, req3)
                        self.assertEqual(ev3.get_extra("selected_provider"), "p_admin")
                        self.assertEqual(set(req3.func_tool.names()), set(orig_names))
                        part3 = req3.extra_user_content_parts[-1]
                        self.assertTrue(getattr(part3, "_no_save", False))
                        self.assertIn("ADMIN_INST", part3.text)
                        dumped3 = dump_messages_with_checkpoints(
                            build_run_context(
                                h1.context,
                                ev3,
                                [("user", [TextPart(text="use any tool"), part3])],
                            ).messages
                        )
                        self.assertNotIn("ADMIN_INST", json.dumps(dumped3, ensure_ascii=False))
                        self.assertEqual(req1.system_prompt, "PROD_SYS")
                        self.assertEqual(req2.system_prompt, "PROD_SYS")
                        self.assertEqual(req3.system_prompt, "PROD_SYS")
                        self.assertEqual(orig_ts.names(), orig_names)

                    self.assertNotIn(secret_jev, "\n".join(r.getMessage() for r in logs))
                    await h1.plugin.terminate()
                finally:
                    if h1 is not None:
                        await h1.close()
                        h1 = None
                gc.collect()
            self.assertEqual([w for w in caught if issubclass(w.category, ResourceWarning)], [])

            # Phase 2: Hot-reload into Gemini multi-agent AstrBotConfig
            load_plugin_class(reload_module=True)

            def _make_prod_gem_cfg(srv) -> AstrBotConfig:
                raw = {
                    "decision_backend": "gemini",
                    "gemini_api_key": secret_gem,
                    "gemini_api_url": f"http://localhost:{srv.port}",
                    "allow_insecure_http": False,
                    "gemini_model": "models/gemini-decision-1",
                    "agents": [
                        {
                            "__template_key": "agent",
                            "name": "研发助手.v1",
                            "desc": "DEV_GEM",
                            "persona_id": "dev_p",
                            "provider_id": "p_dev_v2",
                            "system_prompt": "DEV_V2_TAIL",
                            "tools": ["exact_lint"],
                        },
                        {
                            "__template_key": "agent",
                            "name": "通用助手",
                            "desc": "CHAT_GEM",
                            "provider_id": "p_admin_v2",
                            "tools": ["*"],
                        },
                    ],
                }
                _validate_config_against_schema(raw)
                prod_gem_path = Path(cfg_dir) / "prod_gem.json"
                prod_gem_path.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
                return AstrBotConfig(config_path=str(prod_gem_path), schema=schema)

            h2 = await PluginHarness.create(config_factory=_make_prod_gem_cfg)
            try:
                h2.context.register_provider("p_dev_v2")
                h2.context.register_provider("p_admin_v2")
                h2.context.persona_manager.add_persona("dev_p", "V2 developer persona.")

                async def _pick_dev(cap: CapturedRequest) -> web.Response:
                    criteria = cap.json_body["questions"]["agent"]["criteria"]
                    key = next(k for k, v in criteria.items() if v == "DEV_GEM")
                    return web.json_response(
                        {"answers": {"agent": {"choice": key, "confidence": 0.94}}}
                    )

                h2.server.set_handler("/v1beta/decisions", _pick_dev)
                handlers = get_plugin_handlers(h2.plugin)
                self.assertEqual(len(handlers.get(EventType.AdapterMessageEvent, [])), 1)
                self.assertEqual(len(handlers.get(EventType.OnLLMRequestEvent, [])), 2)
                self.assertEqual(len(handlers.get(EventType.OnLLMResponseEvent, [])), 1)
                self.assertEqual(len(handlers.get(EventType.OnAgentDoneEvent, [])), 1)

                ts_v2 = build_toolset([("exact_lint", "ext.other"), ("git_status", "ext.git")])
                ev_v2 = build_event(message_str="lint project", session_id="s_v2")
                req_v2 = build_provider_request(
                    prompt="lint project", system_prompt="PROD_SYS_V2", func_tool=ts_v2
                )
                await h2.run_full_turn(ev_v2, req_v2)

                self.assertEqual(len(h2.server.jev_requests), 0)
                self.assertEqual(len(h2.server.gemini_requests), 1)
                self.assertEqual(
                    h2.server.gemini_requests[0].header("x-goog-api-key"), secret_gem
                )
                self.assertEqual(ev_v2.get_extra("selected_provider"), "p_dev_v2")
                self.assertIsNot(req_v2.func_tool, ts_v2)
                self.assertEqual(ts_v2.names(), ["exact_lint", "git_status"])
                self.assertEqual(req_v2.func_tool.names(), ["exact_lint"])
                self.assertEqual(req_v2.system_prompt, "PROD_SYS_V2")
                part_v2 = req_v2.extra_user_content_parts[-1]
                self.assertTrue(getattr(part_v2, "_no_save", False))
                self.assertIn("V2 developer persona.", part_v2.text)
                self.assertIn("DEV_V2_TAIL", part_v2.text)
                dumped_v2 = dump_messages_with_checkpoints(
                    build_run_context(
                        h2.context,
                        ev_v2,
                        [("user", [TextPart(text="lint project"), part_v2])],
                    ).messages
                )
                self.assertNotIn("DEV_V2_TAIL", json.dumps(dumped_v2, ensure_ascii=False))
                self.assertNotIn("V2 developer persona.", json.dumps(dumped_v2, ensure_ascii=False))
            finally:
                await h2.close()


if __name__ == "__main__":
    unittest.main()
