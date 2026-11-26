"""Unit tests for M3 modules: tool_filter, snippet_injector, and failover."""

from __future__ import annotations

import logging
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

if __package__ is None:
    _repo_root = Path(__file__).resolve().parent.parent
    if str(_repo_root) not in sys.path:
        sys.path.insert(0, str(_repo_root))

import tests  # noqa: F401, E402  -- initializes isolated ASTRBOT_ROOT before astrbot imports

from astrbot.core.agent.message import (  # noqa: E402
    Message,
    TextPart,
    dump_messages_with_checkpoints,
)
from astrbot.core.agent.tool import FunctionTool, ToolSet  # noqa: E402
from astrbot.core.provider.entities import ProviderRequest  # noqa: E402

from router_core import (  # noqa: E402
    EXTRA_FAILOVER_TEXT,
    EXTRA_SELECTED_PROVIDER,
    RouteDecision,
    apply_route_persona_and_snippet,
    attempt_failover,
    build_temp_snippet_text,
    collect_registered_tool_options,
    filter_toolset,
    inject_temp_snippet,
    parse_allowlist,
    provider_chain,
    repair_history_after_failover,
    replace_global_persona_in_system_prompt,
    resolve_active_persona_id,
    resolve_persona_prompt,
    resolve_preflight_provider,
    sync_tools_schema_options,
)


class _DummyTool:
    def __init__(self, name: str, handler_module_path: str | None = None) -> None:
        self.name = name
        self.handler_module_path = handler_module_path


class _DummyToolSet:
    def __init__(self, tools: list[_DummyTool] | None = None) -> None:
        self.tools = list(tools or [])

    def names(self) -> list[str]:
        return [t.name for t in self.tools]


class TestToolFilter(unittest.TestCase):
    def test_parse_allowlist_wildcard_and_empty(self) -> None:
        self.assertIsNone(parse_allowlist(["*"]))
        self.assertIsNone(parse_allowlist("tool_a, *"))
        self.assertEqual(parse_allowlist([]), set())
        self.assertEqual(parse_allowlist(""), set())
        self.assertEqual(parse_allowlist(["a", " b "]), {"a", "b"})

    def test_filter_toolset_non_mutating_and_sorted(self) -> None:
        orig = _DummyToolSet(
            [
                _DummyTool("z_tool", "mod.z"),
                _DummyTool("a_tool", "mod.a"),
                _DummyTool("m_tool", "mod.m"),
                _DummyTool("mcp_only", None),
            ]
        )
        orig_tools_id = id(orig.tools)
        fake_map = {
            "mod.a": SimpleNamespace(name="plug_a"),
            "mod.m": SimpleNamespace(name="plug_m"),
            "mod.z": SimpleNamespace(name="plug_z"),
        }

        filtered = filter_toolset(orig, ["plug_z", "a_tool"], star_map=fake_map)
        self.assertIsNot(filtered, orig)
        self.assertEqual(filtered.names(), ["a_tool", "z_tool"])
        self.assertEqual(id(orig.tools), orig_tools_id)
        self.assertEqual(orig.names(), ["z_tool", "a_tool", "m_tool", "mcp_only"])

    def test_filter_toolset_fail_closed_empty(self) -> None:
        orig = _DummyToolSet([_DummyTool("a", "m.a")])
        filtered = filter_toolset(orig, [])
        self.assertIsNot(filtered, orig)
        self.assertEqual(filtered.names(), [])
        self.assertEqual(orig.names(), ["a"])

    def test_filter_toolset_wildcard_passthrough(self) -> None:
        orig = _DummyToolSet([_DummyTool("a", "m.a")])
        filtered = filter_toolset(orig, ["*"])
        self.assertIs(filtered, orig)

    def test_parse_allowlist_iterable_and_invalid_entries(self) -> None:
        self.assertEqual(parse_allowlist(None), set())
        self.assertEqual(parse_allowlist(b"a,b"), set())
        self.assertEqual(parse_allowlist(bytearray(b"a")), set())
        self.assertEqual(parse_allowlist({" a ", "b"}), {"a", "b"})
        self.assertIsNone(parse_allowlist(frozenset({"tool_a", "*"})))
        self.assertEqual(parse_allowlist([123, None, " ", "valid"]), {"valid"})

    def test_filter_toolset_edge_cases_and_determinism(self) -> None:
        self.assertIsNone(filter_toolset(None, ["a"]))

        bad_ts = SimpleNamespace(tools="not_a_tool_list")
        self.assertIs(filter_toolset(bad_ts, ["a"]), bad_ts)

        bad_bytes_ts = SimpleNamespace(tools=b"abc")
        self.assertIs(filter_toolset(bad_bytes_ts, ["a"]), bad_bytes_ts)

        class _PositionalToolSet:
            def __init__(self, tools, /):
                self.tools = list(tools)

            def names(self):
                return [t.name for t in self.tools]

        pos_ts = _PositionalToolSet([_DummyTool("a", "m.a"), _DummyTool("b", "m.b")])
        pos_filtered = filter_toolset(pos_ts, ["a"])
        self.assertIsInstance(pos_filtered, _PositionalToolSet)
        self.assertEqual(pos_filtered.names(), ["a"])

        # Unknown tool fails closed to empty ToolSet
        orig = _DummyToolSet([_DummyTool("known", "m.known")])
        unknown_res = filter_toolset(orig, ["nonexistent"], star_map={})
        self.assertIsNot(unknown_res, orig)
        self.assertEqual(unknown_res.names(), [])

        # Duplicate tool names across modules sorted deterministically by (name, handler_module_path)
        t_b = _DummyTool("dup", "mod.b")
        t_a = _DummyTool("dup", "mod.a")
        perm1 = _DummyToolSet([t_b, t_a])
        perm2 = _DummyToolSet([t_a, t_b])
        f1 = filter_toolset(perm1, ["dup"], star_map={})
        f2 = filter_toolset(perm2, ["dup"], star_map={})
        self.assertEqual(
            [t.handler_module_path for t in f1.tools],
            ["mod.a", "mod.b"],
        )
        self.assertEqual(
            [t.handler_module_path for t in f2.tools],
            ["mod.a", "mod.b"],
        )

        # star_map=None emits warning at most once via warn_state
        warns: list[str] = []
        fake_logger = SimpleNamespace(warning=warns.append)
        warn_state: dict[str, bool] = {}
        from unittest.mock import patch

        with patch("router_core.tool_filter._get_default_star_map", return_value=None):
            res1 = filter_toolset(orig, ["plug_x"], star_map=None, logger=fake_logger, warn_state=warn_state)
            res2 = filter_toolset(orig, ["plug_x"], star_map=None, logger=fake_logger, warn_state=warn_state)
        self.assertEqual(res1.names(), [])
        self.assertEqual(res2.names(), [])
        self.assertEqual(len(warns), 1)
        self.assertTrue(warn_state.get("star_map"))

    def test_filter_toolset_real_astrbot_types(self) -> None:
        t_z = FunctionTool(
            name="z_tool",
            description="z",
            parameters={"type": "object", "properties": {}},
            handler_module_path="mod.z",
        )
        t_dup_b = FunctionTool(
            name="dup_tool",
            description="b",
            parameters={"type": "object", "properties": {}},
            handler_module_path="mod.b",
        )
        t_dup_a = FunctionTool(
            name="dup_tool",
            description="a",
            parameters={"type": "object", "properties": {}},
            handler_module_path="mod.a",
        )
        orig = ToolSet(tools=[t_z, t_dup_b, t_dup_a])
        fake_map = {"mod.z": SimpleNamespace(name="plug_z")}

        filtered = filter_toolset(orig, {"plug_z", "dup_tool"}, star_map=fake_map)
        self.assertIsInstance(filtered, ToolSet)
        self.assertIsNot(filtered, orig)
        self.assertEqual(filtered.names(), ["dup_tool", "dup_tool", "z_tool"])
        self.assertEqual(
            [t.handler_module_path for t in filtered.tools],
            ["mod.a", "mod.b", "mod.z"],
        )
        self.assertEqual(orig.names(), ["z_tool", "dup_tool", "dup_tool"])

        empty_res = filter_toolset(orig, [], star_map=fake_map)
        self.assertIsInstance(empty_res, ToolSet)
        self.assertIsNot(empty_res, orig)
        self.assertTrue(empty_res.empty())

    def test_filter_toolset_blacklist_mode(self) -> None:
        orig = _DummyToolSet(
            [
                _DummyTool("z_tool", "mod.z"),
                _DummyTool("a_tool", "mod.a"),
                _DummyTool("m_tool", "mod.m"),
                _DummyTool("mcp_only", None),
            ]
        )
        orig_tools_id = id(orig.tools)
        fake_map = {
            "mod.a": SimpleNamespace(name="plug_a"),
            "mod.m": SimpleNamespace(name="plug_m"),
            "mod.z": SimpleNamespace(name="plug_z"),
        }

        # Exclude by plugin name and exact tool name; remaining are sorted deterministically
        filtered = filter_toolset(
            orig, ["plug_z", "a_tool"], mode="blacklist", star_map=fake_map
        )
        self.assertIsNot(filtered, orig)
        self.assertEqual(filtered.names(), ["m_tool", "mcp_only"])
        self.assertEqual(id(orig.tools), orig_tools_id)

        # Empty blacklist excludes nothing (returns original untouched)
        self.assertIs(filter_toolset(orig, [], mode="blacklist", star_map=fake_map), orig)

        # Wildcard "*" in blacklist excludes everything (fail-closed)
        all_excluded = filter_toolset(orig, ["*"], mode="blacklist", star_map=fake_map)
        self.assertIsNot(all_excluded, orig)
        self.assertEqual(all_excluded.names(), [])

        # Invalid mode falls back to whitelist
        fallback_wl = filter_toolset(orig, ["a_tool"], mode="invalid", star_map=fake_map)
        self.assertEqual(fallback_wl.names(), ["a_tool"])


class TestToolDiscoveryAndSchemaSync(unittest.TestCase):
    def test_collect_registered_tool_options_labels_and_ordering(self) -> None:
        tools = [
            FunctionTool(
                name="zeta_tool",
                description="z",
                parameters={"type": "object", "properties": {}},
                handler_module_path="mod.b",
            ),
            FunctionTool(
                name="alpha_tool",
                description="a",
                parameters={"type": "object", "properties": {}},
                handler_module_path="mod.a",
            ),
            FunctionTool(
                name="mcp_fetch",
                description="mcp",
                parameters={"type": "object", "properties": {}},
                handler_module_path=None,
            ),
            FunctionTool(
                name="alpha_tool",
                description="dup",
                parameters={"type": "object", "properties": {}},
                handler_module_path="mod.a",
            ),
        ]
        ctx = SimpleNamespace(get_llm_tool_manager=lambda: SimpleNamespace(func_list=tools))
        fake_map = {
            "mod.a": SimpleNamespace(name="plugin_alpha"),
            "mod.b": SimpleNamespace(name="plugin_beta"),
        }
        options, labels = collect_registered_tool_options(
            ctx,
            star_map=fake_map,
            extra_selected=["*", "alpha_tool", "legacy_plugin"],
        )
        self.assertEqual(
            options,
            ["*", "mcp_fetch", "alpha_tool", "zeta_tool", "legacy_plugin"],
        )
        self.assertEqual(
            labels,
            [
                "*（全部工具）",
                "mcp_fetch (MCP/内建)",
                "alpha_tool (plugin_alpha)",
                "zeta_tool (plugin_beta)",
                "legacy_plugin (已配置)",
            ],
        )

    def test_sync_tools_schema_options_in_memory_and_plain_dict_noop(self) -> None:
        self.assertFalse(sync_tools_schema_options({"agents": []}, SimpleNamespace()))

        schema = {
            "agents": {
                "type": "template_list",
                "templates": {
                    "agent": {
                        "items": {
                            "tools": {
                                "type": "list",
                                "render_type": "checkbox",
                                "options": ["*"],
                                "labels": ["*（全部工具）"],
                            }
                        }
                    }
                },
            }
        }

        class _FakeAstrBotConfig(dict):
            def __init__(self, data, schema_obj):
                super().__init__(data)
                self.schema = schema_obj

        cfg = _FakeAstrBotConfig(
            {"agents": [{"name": "coder", "tools": ["saved_only"]}]},
            schema,
        )
        t1 = FunctionTool(
            name="web_search",
            description="s",
            parameters={"type": "object", "properties": {}},
            handler_module_path="mod.search",
        )
        ctx = SimpleNamespace(get_llm_tool_manager=lambda: SimpleNamespace(func_list=[t1]))
        fake_map = {"mod.search": SimpleNamespace(name="search_plugin")}

        ok = sync_tools_schema_options(cfg, ctx, star_map=fake_map)
        self.assertTrue(ok)
        tools_meta = cfg.schema["agents"]["templates"]["agent"]["items"]["tools"]
        self.assertEqual(tools_meta["options"], ["*", "web_search", "saved_only"])
        self.assertEqual(
            tools_meta["labels"],
            ["*（全部工具）", "web_search (search_plugin)", "saved_only (已配置)"],
        )


class TestSnippetInjector(unittest.IsolatedAsyncioTestCase):
    async def test_resolve_persona_and_build_snippet(self) -> None:
        class _PM:
            async def get_persona(self, pid: str):
                if pid == "p_async":
                    return SimpleNamespace(system_prompt="Async persona text")
                raise ValueError("not found")

            def get_persona_v3_by_id(self, pid: str):
                if pid == "p_v3":
                    return {"name": "p_v3", "prompt": "V3 persona text"}
                return None

        ctx = SimpleNamespace(
            persona_manager=_PM(),
            get_config=lambda: {"persona": [{"name": "p_legacy", "prompt": "Legacy text"}]},
        )
        self.assertEqual(await resolve_persona_prompt(ctx, "p_async"), "Async persona text")
        self.assertEqual(await resolve_persona_prompt(ctx, "p_v3"), "V3 persona text")
        self.assertEqual(await resolve_persona_prompt(ctx, "p_legacy"), "Legacy text")
        self.assertEqual(await resolve_persona_prompt(ctx, "missing"), "")

        text = build_temp_snippet_text("coder", "Persona", "Extra rule")
        self.assertIn("# Sub-Agent Persona [coder]", text)
        self.assertIn("Persona", text)
        self.assertIn("# Sub-Agent Instructions", text)
        self.assertIn("Extra rule", text)
        self.assertEqual(build_temp_snippet_text("coder", "", ""), "")

    def test_inject_temp_snippet_leaves_system_prompt_untouched(self) -> None:
        req = SimpleNamespace(system_prompt="BASE", extra_user_content_parts=[])
        ok = inject_temp_snippet(req, "TEMP_RULE")
        self.assertTrue(ok)
        self.assertEqual(req.system_prompt, "BASE")
        self.assertEqual(len(req.extra_user_content_parts), 1)
        part = req.extra_user_content_parts[0]
        self.assertEqual(part.text, "TEMP_RULE")
        self.assertTrue(getattr(part, "_no_save", False))

    async def test_snippet_injector_edge_cases_and_real_astrbot_parts(self) -> None:
        # pm.personas dict and list lookup
        pm_dict = SimpleNamespace(personas={"p1": SimpleNamespace(system_prompt="From dict")})
        self.assertEqual(
            await resolve_persona_prompt(SimpleNamespace(persona_manager=pm_dict), "p1"),
            "From dict",
        )
        pm_list = SimpleNamespace(personas=[SimpleNamespace(persona_id="p2", prompt="From list")])
        self.assertEqual(
            await resolve_persona_prompt(SimpleNamespace(persona_manager=pm_list), "p2"),
            "From list",
        )
        self.assertEqual(await resolve_persona_prompt(None, "p1"), "")
        self.assertEqual(await resolve_persona_prompt(SimpleNamespace(), ""), "")

        # persona-only vs instructions-only formatting
        only_p = build_temp_snippet_text("coder", "P_ONLY", "")
        self.assertIn("# Sub-Agent Persona [coder]", only_p)
        self.assertNotIn("# Sub-Agent Instructions", only_p)
        only_i = build_temp_snippet_text("coder", "", "I_ONLY")
        self.assertNotIn("# Sub-Agent Persona", only_i)
        self.assertIn("# Sub-Agent Instructions", only_i)

        # Negative guards & iterable handling
        self.assertFalse(inject_temp_snippet(None, "TEXT"))
        self.assertFalse(inject_temp_snippet(SimpleNamespace(extra_user_content_parts=[]), "   "))

        req_none = SimpleNamespace(system_prompt="S", extra_user_content_parts=None)
        self.assertTrue(inject_temp_snippet(req_none, "T1"))
        self.assertEqual([p.text for p in req_none.extra_user_content_parts], ["T1"])

        existing = TextPart(text="EXISTING")
        req_tuple = SimpleNamespace(system_prompt="S", extra_user_content_parts=(existing,))
        self.assertTrue(inject_temp_snippet(req_tuple, "T2"))
        self.assertEqual([p.text for p in req_tuple.extra_user_content_parts], ["EXISTING", "T2"])

        for bad_parts in ("not_a_list", b"bytes", 42):
            req_bad = SimpleNamespace(system_prompt="S", extra_user_content_parts=bad_parts)
            self.assertTrue(inject_temp_snippet(req_bad, "SAFE"))
            self.assertEqual([p.text for p in req_bad.extra_user_content_parts], ["SAFE"])

        # Missing TextPart / mark_as_temp logs warning
        warns: list[str] = []
        fake_logger = SimpleNamespace(warning=warns.append)
        from unittest.mock import patch

        with patch("router_core.snippet_injector._get_text_part_cls", return_value=None):
            self.assertFalse(
                inject_temp_snippet(SimpleNamespace(extra_user_content_parts=[]), "X", logger=fake_logger)
            )
        with patch(
            "router_core.snippet_injector._get_text_part_cls",
            return_value=lambda text: SimpleNamespace(text=text),
        ):
            self.assertFalse(
                inject_temp_snippet(SimpleNamespace(extra_user_content_parts=[]), "X", logger=fake_logger)
            )
        self.assertEqual(len(warns), 2)

        # Authentic ProviderRequest + TextPart + dump_messages_with_checkpoints
        real_req = ProviderRequest(
            prompt="hello",
            system_prompt="SYS_CONST",
            extra_user_content_parts=[TextPart(text="MEMORY_PART")],
        )
        self.assertTrue(inject_temp_snippet(real_req, "TEMP_SNIPPET"))
        self.assertEqual(real_req.system_prompt, "SYS_CONST")
        self.assertEqual(len(real_req.extra_user_content_parts), 2)
        self.assertEqual(real_req.extra_user_content_parts[0].text, "MEMORY_PART")
        self.assertEqual(real_req.extra_user_content_parts[1].text, "TEMP_SNIPPET")
        self.assertTrue(getattr(real_req.extra_user_content_parts[1], "_no_save", False))

        dumped = dump_messages_with_checkpoints(
            [Message(role="user", content=real_req.extra_user_content_parts)]
        )
        serialized = repr(dumped)
        self.assertIn("MEMORY_PART", serialized)
        self.assertNotIn("TEMP_SNIPPET", serialized)

    async def test_persona_dedup_and_surgical_global_replacement(self) -> None:
        class _PM:
            async def get_persona(self, pid: str):
                prompts = {
                    "global_p": "You are global helper.",
                    "coder_p": "You are strict Python reviewer.",
                }
                if pid in prompts:
                    return SimpleNamespace(system_prompt=prompts[pid])
                return None

        ctx = SimpleNamespace(persona_manager=_PM())

        # 1. resolve_active_persona_id checks _trace_persona_id then conversation.persona_id
        ev_trace = SimpleNamespace(get_extra=lambda k, d=None: "global_p" if k == "_trace_persona_id" else d)
        self.assertEqual(resolve_active_persona_id(ev_trace), "global_p")
        ev_none = SimpleNamespace(get_extra=lambda k, d=None: d)
        req_conv = SimpleNamespace(conversation=SimpleNamespace(persona_id="conv_p"))
        self.assertEqual(resolve_active_persona_id(ev_none, req_conv), "conv_p")

        # 2. Auto-dedup skips repeating identical persona while still injecting system_prompt instructions
        req_dedup = ProviderRequest(
            prompt="hi",
            system_prompt="[Memory]\n\n# Persona Instructions\n\nYou are global helper.\n\n[Skills]",
            extra_user_content_parts=[],
        )
        dec_same = RouteDecision(
            agent_name="normal",
            confidence=0.9,
            persona_id="global_p",
            replace_global_persona=False,
            system_prompt="Keep answers short.",
        )
        outcome = await apply_route_persona_and_snippet(ctx, ev_trace, req_dedup, dec_same)
        self.assertEqual(outcome, "injected")
        self.assertEqual(len(req_dedup.extra_user_content_parts), 1)
        injected_text = req_dedup.extra_user_content_parts[0].text
        self.assertNotIn("# Sub-Agent Persona", injected_text)
        self.assertIn("Keep answers short.", injected_text)

        # Dedup with no extra instructions skips injection completely
        req_dedup_only = ProviderRequest(prompt="hi", system_prompt="SYS", extra_user_content_parts=[])
        outcome_only = await apply_route_persona_and_snippet(
            ctx,
            ev_trace,
            req_dedup_only,
            RouteDecision(agent_name="normal", confidence=0.9, persona_id="global_p"),
        )
        self.assertEqual(outcome_only, "dedup_skipped")
        self.assertEqual(req_dedup_only.extra_user_content_parts, [])

        # 3. replace_global_persona=True surgically replaces ONLY Persona Instructions, preserving memory & skills
        req_rep = ProviderRequest(
            prompt="review",
            system_prompt="[AngelMemory]\n\n# Persona Instructions\n\nYou are global helper.\n\n[Skills]",
            extra_user_content_parts=[],
        )
        dec_rep = RouteDecision(
            agent_name="coder",
            confidence=0.95,
            persona_id="coder_p",
            replace_global_persona=True,
            system_prompt="Focus on bugs.",
        )
        outcome_rep = await apply_route_persona_and_snippet(ctx, ev_trace, req_rep, dec_rep)
        self.assertEqual(outcome_rep, "replaced_and_injected")
        self.assertIn("[AngelMemory]", req_rep.system_prompt)
        self.assertIn("[Skills]", req_rep.system_prompt)
        self.assertIn("# Persona Instructions\n\nYou are strict Python reviewer.\n", req_rep.system_prompt)
        self.assertNotIn("You are global helper.", req_rep.system_prompt)
        self.assertEqual(len(req_rep.extra_user_content_parts), 1)
        self.assertNotIn("You are strict Python reviewer.", req_rep.extra_user_content_parts[0].text)
        self.assertIn("Focus on bugs.", req_rep.extra_user_content_parts[0].text)

        # 4. Empty system_prompt sets Persona Instructions cleanly
        req_empty_sys = ProviderRequest(prompt="hi", system_prompt="", extra_user_content_parts=[])
        self.assertTrue(replace_global_persona_in_system_prompt(req_empty_sys, "Fresh Persona"))
        self.assertEqual(req_empty_sys.system_prompt, "\n# Persona Instructions\n\nFresh Persona\n")

        # 5. Unlocatable global persona in system_prompt falls back safely to temp snippet
        warns: list[str] = []
        fake_logger = SimpleNamespace(warning=warns.append, debug=lambda *_: None)
        req_custom_sys = ProviderRequest(
            prompt="hi",
            system_prompt="[AngelMemory Only - Persona Rewritten]",
            extra_user_content_parts=[],
        )
        outcome_fb = await apply_route_persona_and_snippet(
            ctx, ev_trace, req_custom_sys, dec_rep, logger=fake_logger
        )
        self.assertEqual(outcome_fb, "injected")
        self.assertEqual(req_custom_sys.system_prompt, "[AngelMemory Only - Persona Rewritten]")
        self.assertEqual(len(warns), 1)
        self.assertIn("You are strict Python reviewer.", req_custom_sys.extra_user_content_parts[0].text)
        self.assertIn("Focus on bugs.", req_custom_sys.extra_user_content_parts[0].text)


class TestFailover(unittest.IsolatedAsyncioTestCase):
    def test_provider_chain_dedup_and_preflight(self) -> None:
        self.assertEqual(provider_chain("p1", ["p2", "p1", "p3", ""]), ["p1", "p2", "p3"])
        ctx = SimpleNamespace(get_provider_by_id=lambda pid: object() if pid == "p2" else None)
        self.assertEqual(resolve_preflight_provider(ctx, "p1", ["p2", "p3"]), "p2")
        self.assertEqual(resolve_preflight_provider(ctx, "p1", ["p3"]), "")

    async def test_attempt_failover_and_repair_history(self) -> None:
        calls: list[dict] = []

        class _Prov:
            def __init__(self, reply):
                self._reply = reply

            async def text_chat(self, **kwargs):
                calls.append(kwargs)
                return self._reply

        providers = {
            "p_fb1": _Prov(SimpleNamespace(role="err", completion_text="429")),
            "p_fb2": _Prov(SimpleNamespace(role="assistant", completion_text="Recovered")),
        }
        ctx = SimpleNamespace(get_provider_by_id=lambda pid: providers.get(pid))
        extras: dict[str, object] = {EXTRA_SELECTED_PROVIDER: "p_main"}
        event = SimpleNamespace(
            get_extra=lambda k, d=None: extras.get(k, d),
            set_extra=lambda k, v: extras.__setitem__(k, v),
        )
        req = SimpleNamespace(
            prompt="hi",
            contexts=[],
            system_prompt="SYS",
            session_id="s1",
            image_urls=[],
            audio_urls=[],
            extra_user_content_parts=["TEMP_PART"],
        )
        resp = SimpleNamespace(
            role="err",
            completion_text="500",
            tools_call_args=[{"a": 1}],
            tools_call_name=["t"],
            tools_call_ids=["1"],
        )
        decision = RouteDecision(
            agent_name="coder",
            confidence=0.9,
            provider_id="p_main",
            fallback_provider_ids=("p_fb1", "p_fb2"),
        )

        recovered = await attempt_failover(ctx, event, req, resp, decision)
        self.assertEqual(recovered, "Recovered")
        self.assertEqual(resp.role, "assistant")
        self.assertEqual(resp.completion_text, "Recovered")
        self.assertEqual(resp.tools_call_name, [])
        self.assertEqual(extras[EXTRA_FAILOVER_TEXT], "Recovered")
        self.assertEqual(calls[1]["extra_user_content_parts"], ["TEMP_PART"])

        msg = SimpleNamespace(role="assistant", content="500")
        run_ctx = SimpleNamespace(messages=[msg])
        self.assertTrue(repair_history_after_failover(run_ctx, "Recovered"))
        self.assertEqual(msg.content, "Recovered")

    async def test_failover_pure_media_preserves_prompt_attachments_and_repairs_astrbot_message(self) -> None:
        calls: list[dict] = []

        class _Prov:
            async def text_chat(self, **kwargs):
                calls.append(kwargs)
                return SimpleNamespace(role="assistant", completion_text="Media recovered")

        ctx = SimpleNamespace(get_provider_by_id=lambda pid: _Prov() if pid == "p_fb" else None)
        extras: dict[str, object] = {EXTRA_SELECTED_PROVIDER: "p_main"}
        event = SimpleNamespace(
            get_extra=lambda k, d=None: extras.get(k, d),
            set_extra=lambda k, v: extras.__setitem__(k, v),
        )
        temp_part = TextPart(text="TEMP_PERSONA")
        temp_part.mark_as_temp()
        req = ProviderRequest(
            prompt="",
            system_prompt="SYS",
            session_id="s_media",
            image_urls=["https://example.com/img.png"],
            audio_urls=["https://example.com/aud.wav"],
            extra_user_content_parts=[temp_part],
        )
        resp = SimpleNamespace(
            role="err",
            completion_text="500",
            tools_call_args=[{"a": 1}],
            tools_call_name=["t"],
            tools_call_ids=["1"],
            tools_call_extra_content={"1": {"sig": "x"}},
        )
        decision = RouteDecision(
            agent_name="vision",
            confidence=0.95,
            provider_id="p_main",
            fallback_provider_ids=("p_fb",),
        )

        recovered = await attempt_failover(ctx, event, req, resp, decision)
        self.assertEqual(recovered, "Media recovered")
        self.assertEqual(len(calls), 1)
        # Critical: prompt="" MUST NOT be coerced to None, otherwise AstrBot providers skip assemble_context!
        self.assertEqual(calls[0]["prompt"], "")
        self.assertEqual(calls[0]["image_urls"], ["https://example.com/img.png"])
        self.assertEqual(calls[0]["audio_urls"], ["https://example.com/aud.wav"])
        self.assertEqual(calls[0]["extra_user_content_parts"], [temp_part])
        self.assertEqual(resp.tools_call_extra_content, {})

        # prompt=None with media/extra_parts coerces to "" so assemble_context runs
        calls.clear()
        extras2: dict[str, object] = {EXTRA_SELECTED_PROVIDER: "p_main"}
        event2 = SimpleNamespace(
            get_extra=lambda k, d=None: extras2.get(k, d),
            set_extra=lambda k, v: extras2.__setitem__(k, v),
        )
        req_none_with_media = SimpleNamespace(
            prompt=None,
            contexts=[],
            system_prompt="SYS",
            session_id="s2",
            image_urls=["img.png"],
            audio_urls=[],
            extra_user_content_parts=[],
        )
        resp2 = SimpleNamespace(role="err", completion_text="500", tools_call_args=[], tools_call_name=[], tools_call_ids=[])
        self.assertEqual(await attempt_failover(ctx, event2, req_none_with_media, resp2, decision), "Media recovered")
        self.assertEqual(calls[0]["prompt"], "")

        # prompt=None without media or extra_parts keeps None
        calls.clear()
        extras3: dict[str, object] = {EXTRA_SELECTED_PROVIDER: "p_main"}
        event3 = SimpleNamespace(
            get_extra=lambda k, d=None: extras3.get(k, d),
            set_extra=lambda k, v: extras3.__setitem__(k, v),
        )
        req_bare_none = SimpleNamespace(
            prompt=None,
            contexts=[],
            system_prompt=None,
            session_id="s3",
            image_urls=[],
            audio_urls=[],
            extra_user_content_parts=[],
        )
        resp3 = SimpleNamespace(role="err", completion_text="500", tools_call_args=[], tools_call_name=[], tools_call_ids=[])
        self.assertEqual(await attempt_failover(ctx, event3, req_bare_none, resp3, decision), "Media recovered")
        self.assertIsNone(calls[0]["prompt"])

        # Authentic AstrBot Message(role="assistant", content=[TextPart(...)], tool_calls=[...]) repair
        astr_msg = Message(
            role="assistant",
            content=[TextPart(text="500 error")],
            tool_calls=[{"id": "tc1", "type": "function", "function": {"name": "t", "arguments": "{}"}}],
        )
        run_ctx = SimpleNamespace(messages=[astr_msg])
        self.assertTrue(repair_history_after_failover(run_ctx, "Media recovered"))
        self.assertIsInstance(astr_msg.content, list)
        self.assertEqual(len(astr_msg.content), 1)
        self.assertIsInstance(astr_msg.content[0], TextPart)
        self.assertEqual(astr_msg.content[0].text, "Media recovered")
        self.assertIsNone(astr_msg.tool_calls)

    async def test_failover_guards_and_all_failures(self) -> None:
        class _Prov:
            def __init__(self, reply=None, exc=None):
                self._reply = reply
                self._exc = exc
                self.called = 0

            async def text_chat(self, **kwargs):
                self.called += 1
                if self._exc is not None:
                    raise self._exc
                return self._reply

        p_ws = _Prov(reply=SimpleNamespace(role="assistant", completion_text="   "))
        p_err = _Prov(exc=RuntimeError("network down"))
        ctx = SimpleNamespace(get_provider_by_id=lambda pid: {"p_ws": p_ws, "p_err": p_err}.get(pid))
        extras: dict[str, object] = {EXTRA_SELECTED_PROVIDER: "p_main"}
        event = SimpleNamespace(
            get_extra=lambda k, d=None: extras.get(k, d),
            set_extra=lambda k, v: extras.__setitem__(k, v),
        )
        req = ProviderRequest(prompt="hi")
        decision = RouteDecision(
            agent_name="coder",
            confidence=0.9,
            provider_id="p_main",
            fallback_provider_ids=("p_ws", "p_err"),
        )

        # resp.role != "err" -> noop
        ok_resp = SimpleNamespace(role="assistant", completion_text="ok")
        self.assertIsNone(await attempt_failover(ctx, event, req, ok_resp, decision))

        # req=None -> noop
        err_resp = SimpleNamespace(role="err", completion_text="err")
        self.assertIsNone(await attempt_failover(ctx, event, None, err_resp, decision))

        # Whitespace-only fallback skipped, exception skipped -> returns None, leaves role=="err"
        self.assertIsNone(await attempt_failover(ctx, event, req, err_resp, decision))
        self.assertEqual(p_ws.called, 1)
        self.assertEqual(p_err.called, 1)
        self.assertEqual(err_resp.role, "err")

        # Duplicate failover prevented when EXTRA_FAILOVER_TEXT already set
        extras[EXTRA_FAILOVER_TEXT] = "Already recovered"
        self.assertIsNone(await attempt_failover(ctx, event, req, err_resp, decision))

        # repair_history_after_failover negative guards
        self.assertFalse(repair_history_after_failover(None, "ok"))
        self.assertFalse(repair_history_after_failover(SimpleNamespace(messages=[]), "ok"))
        self.assertFalse(repair_history_after_failover(SimpleNamespace(messages=[SimpleNamespace(role="user", content="hi")]), "ok"))
        self.assertFalse(repair_history_after_failover(SimpleNamespace(messages=[SimpleNamespace(role="assistant", content="err")]), "   "))


if __name__ == "__main__":
    unittest.main()
