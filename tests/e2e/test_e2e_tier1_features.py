"""Tier 1 Opaque-Box Feature E2E Suite (F1-F13, 70 tests).

All tests interact strictly with public plugin artifacts (``metadata.yaml``,
``_conf_schema.json``, ``requirements.txt``, ``README.md``, ``LICENSE``,
``.gitignore``, ``main.py`` -> ``SnippetRouterPlugin``), authentic AstrBot 4.29.0
types/hooks, and real ``aiohttp.web`` HTTP mock servers.

``main.py`` is loaded dynamically at test execution time so ``unittest``
discovery succeeds cleanly even before M1/M3 implementation files exist.
"""

from __future__ import annotations

import ast
import asyncio
import base64
from concurrent.futures import ThreadPoolExecutor
import json
import logging
from pathlib import Path
import re
import sys
import unittest
import warnings

from aiohttp import web
import yaml

PLUGIN_ROOT: Path = Path(__file__).resolve().parents[2]
if str(PLUGIN_ROOT) not in sys.path:
    sys.path.insert(0, str(PLUGIN_ROOT))

from tests.e2e.harness import (  # noqa: E402
    PLUGIN_NAME,
    TINY_PNG_BYTES,
    TINY_WAV_BYTES,
    CapturedRequest,
    PluginHarness,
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
from astrbot.api.message_components import At, AtAll, Plain, Reply  # noqa: E402
from astrbot.api.provider import LLMResponse  # noqa: E402
from astrbot.api.star import Star  # noqa: E402
from astrbot.core.star.star_handler import EventType  # noqa: E402


def _parse_semver(version_str: str) -> tuple[int, int, int]:
    cleaned = version_str.strip().lstrip("vV")
    parts = cleaned.split(".")
    nums = [int(re.match(r"^\d+", p).group(0)) for p in parts[:3]]
    while len(nums) < 3:
        nums.append(0)
    return (nums[0], nums[1], nums[2])


def _specifier_accepts(spec_str: str, candidate: str) -> bool:
    try:
        from packaging.specifiers import SpecifierSet
        from packaging.version import Version

        return Version(candidate) in SpecifierSet(spec_str)
    except Exception:
        cand = _parse_semver(candidate)
        for clause in [c.strip() for c in spec_str.split(",") if c.strip()]:
            if clause.startswith(">="):
                if cand < _parse_semver(clause[2:]):
                    return False
            elif clause.startswith("<="):
                if cand > _parse_semver(clause[2:]):
                    return False
            elif clause.startswith("=="):
                if cand != _parse_semver(clause[2:]):
                    return False
            elif clause.startswith(">"):
                if cand <= _parse_semver(clause[1:]):
                    return False
            elif clause.startswith("<"):
                if cand >= _parse_semver(clause[1:]):
                    return False
        return True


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


# ===========================================================================
# F1: Plugin metadata & manifest (5 tests)
# ===========================================================================


class TestF01MetadataAndManifest(unittest.TestCase):
    def test_f01_metadata_yaml_valid_fields(self) -> None:
        meta_path = PLUGIN_ROOT / "metadata.yaml"
        self.assertTrue(meta_path.is_file(), f"Missing {meta_path}")
        data = yaml.safe_load(meta_path.read_text(encoding="utf-8"))
        self.assertIsInstance(data, dict)
        self.assertEqual(data.get("name"), PLUGIN_NAME)
        for field in ("author", "desc", "version"):
            val = str(data.get(field) or "").strip()
            self.assertTrue(val, f"metadata.yaml field {field!r} must be non-empty")

    def test_f01_requirements_txt_declares_aiohttp(self) -> None:
        req_path = PLUGIN_ROOT / "requirements.txt"
        self.assertTrue(req_path.is_file(), f"Missing {req_path}")
        lines = [
            ln.strip()
            for ln in req_path.read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.strip().startswith("#")
        ]
        joined = "\n".join(lines).lower()
        self.assertIn("aiohttp", joined)
        self.assertNotIn("pytest", joined)

    def test_f01_readme_documents_plugin_and_features(self) -> None:
        readme_path = PLUGIN_ROOT / "README.md"
        self.assertTrue(readme_path.is_file(), f"Missing {readme_path}")
        text = readme_path.read_text(encoding="utf-8").lower()
        self.assertIn("astrbot_plugin_snippet_router", text)
        self.assertIn("jev", text)
        self.assertIn("gemini", text)
        self.assertTrue(
            "failover" in text or "兜底" in text or "fallback" in text,
            "README must document failover support",
        )
        self.assertTrue(
            "toolset" in text or "白名单" in text or "tool" in text,
            "README must document tool filtering",
        )

    def test_f01_license_and_gitignore_present(self) -> None:
        lic_path = PLUGIN_ROOT / "LICENSE"
        gi_path = PLUGIN_ROOT / ".gitignore"
        self.assertTrue(lic_path.is_file(), f"Missing {lic_path}")
        self.assertTrue(lic_path.read_text(encoding="utf-8").strip())
        self.assertTrue(gi_path.is_file(), f"Missing {gi_path}")
        gi_text = gi_path.read_text(encoding="utf-8")
        self.assertTrue(gi_text.strip())
        self.assertIn("__pycache__", gi_text)

    def test_f01_astrbot_version_constraint_compatibility(self) -> None:
        meta_path = PLUGIN_ROOT / "metadata.yaml"
        self.assertTrue(meta_path.is_file(), f"Missing {meta_path}")
        data = yaml.safe_load(meta_path.read_text(encoding="utf-8")) or {}
        constraint = str(data.get("astrbot_version") or "").strip()
        self.assertTrue(constraint, "metadata.yaml must declare astrbot_version")
        self.assertTrue(_specifier_accepts(constraint, "4.24.0"))
        self.assertTrue(_specifier_accepts(constraint, "4.29.0"))
        self.assertFalse(_specifier_accepts(constraint, "4.23.0"))


# ===========================================================================
# F2: Visual config schema (_conf_schema.json) (6 tests)
# ===========================================================================


class TestF02ConfigSchema(unittest.TestCase):
    def _load_schema(self) -> dict:
        schema_path = PLUGIN_ROOT / "_conf_schema.json"
        self.assertTrue(schema_path.is_file(), f"Missing {schema_path}")
        data = json.loads(schema_path.read_text(encoding="utf-8"))
        self.assertIsInstance(data, dict)
        return data

    def test_f02_schema_valid_json_and_all_top_level_keys(self) -> None:
        schema = self._load_schema()
        expected_keys = {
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
        }
        self.assertEqual(set(schema.keys()), expected_keys)

    def test_f02_schema_field_types_and_defaults(self) -> None:
        schema = self._load_schema()
        self.assertEqual(schema["decision_backend"]["type"], "string")
        self.assertEqual(schema["decision_backend"]["options"], ["jev", "gemini"])
        expected_defaults = {
            "decision_backend": ("string", "jev"),
            "api_url": ("string", "https://api.typesafe.ai/v1/systemone"),
            "allow_insecure_http": ("bool", False),
            "jev_model": ("string", "jev-latest"),
            "gemini_model": ("string", "gemini-decision-1"),
            "gemini_api_url": ("string", "https://generativelanguage.googleapis.com/v1beta"),
            "gemini_multimodal": ("bool", True),
            "media_max_mb": ("float", 10.0),
            "jev_timeout": ("float", 3.0),
            "min_confidence": ("float", 0.55),
            "share_context_with_jev": ("bool", False),
            "skip_commands": ("bool", True),
            "only_wake_in_group": ("bool", True),
            "history_rounds": ("int", 2),
            "max_concurrency": ("int", 4),
            "default_cache_ttl_sec": ("int", 300),
            "provider_cache_ttl": ("template_list", []),
            "recent_route_window": ("int", 4),
            "custom_policies": ("list", []),
            "agents": ("template_list", []),
        }
        for key, (exp_type, exp_default) in expected_defaults.items():
            self.assertEqual(schema[key]["type"], exp_type, f"type mismatch on {key}")
            self.assertEqual(schema[key]["default"], exp_default, f"default mismatch on {key}")

    def test_f02_api_keys_marked_secret(self) -> None:
        schema = self._load_schema()
        for key in ("typesafe_api_key", "gemini_api_key"):
            self.assertEqual(schema[key]["type"], "string")
            self.assertTrue(schema[key].get("secret"), f"{key} must have secret=true")
            self.assertEqual(schema[key].get("default"), "")

    def test_f02_agents_template_list_structure(self) -> None:
        schema = self._load_schema()
        agents_cfg = schema["agents"]
        self.assertEqual(agents_cfg["type"], "template_list")
        self.assertIs(agents_cfg.get("full_width"), True)
        self.assertEqual(agents_cfg["templates"]["agent"].get("display_item"), "name")
        items = agents_cfg["templates"]["agent"]["items"]
        expected_item_keys = {
            "name",
            "desc",
            "persona_id",
            "replace_global_persona",
            "provider_id",
            "fallback_provider_ids",
            "system_prompt",
            "tool_filter_mode",
            "tools",
        }
        self.assertEqual(set(items.keys()), expected_item_keys)

    def test_f02_agents_special_selectors_and_fail_closed_default(self) -> None:
        schema = self._load_schema()
        items = schema["agents"]["templates"]["agent"]["items"]
        self.assertEqual(items["persona_id"].get("_special"), "select_persona")
        self.assertEqual(items["provider_id"].get("_special"), "select_provider")
        self.assertEqual(items["fallback_provider_ids"].get("_special"), "select_providers")
        self.assertIsNone(items["tools"].get("render_type"))
        self.assertEqual(items["tools"].get("options"), ["*"])
        self.assertEqual(items["tools"].get("default"), ["*"])

    def test_f02_no_v2_non_goal_schema_keys(self) -> None:
        schema = self._load_schema()
        items = schema["agents"]["templates"]["agent"]["items"]
        forbidden_top = {"cache_ttl"}
        forbidden_agent = {"tool_mode", "temp_snippet", "system_prompt_override", "allowed_tools"}
        self.assertTrue(forbidden_top.isdisjoint(schema.keys()))
        self.assertTrue(forbidden_agent.isdisjoint(items.keys()))


# ===========================================================================
# F3: Typed models & config parsing (5 tests)
# ===========================================================================


class TestF03ConfigParsingAndModels(unittest.IsolatedAsyncioTestCase):
    async def test_f03_template_list_wrapped_and_unwrapped_agents(self) -> None:
        agents = [
            {"agent": {"name": "coder", "desc": "Write code", "provider_id": "p_coder"}},
            {"name": "chat", "desc": "Daily chat", "provider_id": "p_chat"},
        ]
        harness = await PluginHarness.create(agents=agents)
        try:
            harness.context.register_provider("p_coder")
            harness.context.register_provider("p_chat")
            harness.server.set_default_jev("coder", 0.92)
            event = build_event(message_str="write a python script")
            await harness.run_message_route(event)

            req = harness.server.last_request
            self.assertIsNotNone(req)
            criteria = req.json_body["questions"]["agent"]["criteria"]
            self.assertEqual(set(criteria.keys()), {"coder", "chat"})
            self.assertEqual(event.get_extra("selected_provider"), "p_coder")
        finally:
            await harness.close()

    async def test_f03_duplicate_agent_names_keep_first_only(self) -> None:
        agents = [
            {"name": "coder", "desc": "FIRST_DESC", "provider_id": "p_first"},
            {"name": "coder", "desc": "SECOND_DESC", "provider_id": "p_second"},
        ]
        harness = await PluginHarness.create(agents=agents)
        try:
            harness.context.register_provider("p_first")
            harness.context.register_provider("p_second")
            harness.server.set_default_jev("coder", 0.95)
            event = build_event(message_str="debug this")
            await harness.run_message_route(event)

            criteria = harness.server.last_request.json_body["questions"]["agent"]["criteria"]
            self.assertEqual(criteria["coder"], "FIRST_DESC")
            self.assertEqual(event.get_extra("selected_provider"), "p_first")
        finally:
            await harness.close()

    async def test_f03_invalid_and_empty_name_agents_ignored(self) -> None:
        agents: list = [
            None,
            123,
            {"name": "   ", "desc": "blank"},
            {"name": "valid_agent", "desc": "Valid", "provider_id": "p_valid"},
        ]
        harness = await PluginHarness.create(agents=agents)
        try:
            harness.context.register_provider("p_valid")
            harness.server.set_default_jev("valid_agent", 0.90)
            event = build_event(message_str="hello")
            await harness.run_message_route(event)

            criteria = harness.server.last_request.json_body["questions"]["agent"]["criteria"]
            self.assertEqual(list(criteria.keys()), ["valid_agent"])
            self.assertEqual(event.get_extra("selected_provider"), "p_valid")
        finally:
            await harness.close()

    async def test_f03_clamping_timeout_confidence_and_concurrency(self) -> None:
        harness = await PluginHarness.create(
            config_factory=lambda srv: {
                "decision_backend": "jev",
                "typesafe_api_key": "k",
                "api_url": srv.jev_url,
                "jev_timeout": 0.05,  # Must clamp up to >= 0.5s
                "min_confidence": "nan",  # Must fall back to 0.55
                "max_concurrency": "not-an-int",
                "agents": [{"name": "coder", "desc": "code", "provider_id": "p1"}],
            }
        )
        try:
            harness.context.register_provider("p1")
            # 0.3s delay succeeds because 0.05s was clamped to >= 0.5s
            harness.server.enqueue_response(
                "/v1/systemone",
                status=200,
                json_body={"answers": {"agent": {"choice": "coder", "confidence": 0.70}}},
                delay_sec=0.30,
            )
            e1 = build_event(message_str="test clamp ok")
            await harness.run_message_route(e1)
            self.assertEqual(e1.get_extra("selected_provider"), "p1")

            # 0.40 confidence misses fallback default 0.55
            harness.server.enqueue_response(
                "/v1/systemone",
                status=200,
                json_body={"answers": {"agent": {"choice": "coder", "confidence": 0.40}}},
            )
            e2 = build_event(message_str="test low conf")
            await harness.run_message_route(e2)
            self.assertIsNone(e2.get_extra("selected_provider"))

            # 0.75s delay times out at clamped 0.5s
            harness.server.enqueue_response(
                "/v1/systemone",
                status=200,
                json_body={"answers": {"agent": {"choice": "coder", "confidence": 0.95}}},
                delay_sec=0.75,
            )
            e3 = build_event(message_str="test timeout")
            await harness.run_message_route(e3)
            self.assertIsNone(e3.get_extra("selected_provider"))
        finally:
            await harness.close()

    async def test_f03_none_or_empty_config_graceful_defaults(self) -> None:
        for cfg in (None, {}):
            harness = await PluginHarness.create(config=cfg)
            try:
                event = build_event(message_str="hello")
                req = build_provider_request(prompt="hello")
                resp, _ = await harness.run_full_turn(event, req)
                self.assertEqual(len(harness.server.requests), 0)
                self.assertIsNone(event.get_extra("selected_provider"))
                self.assertEqual(resp.role, "assistant")
            finally:
                await harness.close()


# ===========================================================================
# F4: URL normalization & HTTPS upgrade (5 tests)
# ===========================================================================


class TestF04UrlNormalizationAndHttpsUpgrade(unittest.IsolatedAsyncioTestCase):
    async def test_f04_jev_loopback_http_allowed_without_opt_in(self) -> None:
        harness = await PluginHarness.create(
            config_factory=lambda srv: {
                "decision_backend": "jev",
                "typesafe_api_key": "k",
                "api_url": srv.jev_url,
                "allow_insecure_http": False,
                "agents": [{"name": "a1", "desc": "d1", "provider_id": "p1"}],
            }
        )
        try:
            harness.context.register_provider("p1")
            harness.server.set_default_jev("a1", 0.9)
            event = build_event(message_str="hi")
            await harness.run_message_route(event)
            self.assertEqual(len(harness.server.jev_requests), 1)
            self.assertEqual(event.get_extra("selected_provider"), "p1")
        finally:
            await harness.close()

    async def test_f04_jev_v1_suffix_completes_to_systemone(self) -> None:
        harness = await PluginHarness.create(
            config_factory=lambda srv: {
                "decision_backend": "jev",
                "typesafe_api_key": "k",
                "api_url": f"http://localhost:{srv.port}/v1",
                "allow_insecure_http": False,
                "agents": [{"name": "a1", "desc": "d1", "provider_id": "p1"}],
            }
        )
        try:
            harness.context.register_provider("p1")
            harness.server.set_default_jev("a1", 0.9)
            event = build_event(message_str="hi")
            await harness.run_message_route(event)
            self.assertEqual(len(harness.server.jev_requests), 1)
            self.assertEqual(harness.server.last_request.path, "/v1/systemone")
            self.assertEqual(event.get_extra("selected_provider"), "p1")
        finally:
            await harness.close()

    async def test_f04_gemini_bare_host_and_v1beta_completion(self) -> None:
        agents = [
            {"name": "a1", "desc": "d1", "provider_id": "p1"},
            {"name": "a2", "desc": "d2", "provider_id": "p2"},
        ]
        for suffix in ("", "/v1beta"):
            harness = await PluginHarness.create(
                config_factory=lambda srv, s=suffix: {
                    "decision_backend": "gemini",
                    "gemini_api_key": "gkey",
                    "gemini_api_url": f"{srv.base_url}{s}",
                    "allow_insecure_http": False,
                    "agents": agents,
                }
            )
            try:
                harness.context.register_provider("p1")
                harness.context.register_provider("p2")
                harness.server.set_default_gemini("a2", 0.88)
                event = build_event(message_str="route me")
                await harness.run_message_route(event)
                self.assertEqual(len(harness.server.gemini_requests), 1)
                self.assertEqual(harness.server.last_request.path, "/v1beta/decisions")
                self.assertEqual(event.get_extra("selected_provider"), "p2")
            finally:
                await harness.close()

    async def test_f04_non_local_http_upgraded_to_https_when_insecure_false(self) -> None:
        harness: PluginHarness | None = None
        try:
            with capture_astrbot_logs(logging.WARNING) as logs:
                harness = await PluginHarness.create(
                    config_factory=lambda _srv: {
                        "decision_backend": "jev",
                        "typesafe_api_key": "k",
                        "api_url": "http://192.0.2.1:1/v1/systemone",
                        "allow_insecure_http": False,
                        "jev_timeout": 0.5,
                        "agents": [{"name": "a1", "desc": "d1", "provider_id": "p1"}],
                    }
                )
                event = build_event(message_str="hi")
                await harness.run_message_route(event)
            messages = "\n".join(r.getMessage() for r in logs)
            self.assertIn("https", messages.lower())
            self.assertIsNone(event.get_extra("selected_provider"))
        finally:
            if harness is not None:
                await harness.close()

    async def test_f04_non_local_http_permitted_when_allow_insecure_true(self) -> None:
        harness: PluginHarness | None = None
        try:
            with capture_astrbot_logs(logging.WARNING) as logs:
                harness = await PluginHarness.create(
                    config_factory=lambda _srv: {
                        "decision_backend": "jev",
                        "typesafe_api_key": "k",
                        "api_url": "http://192.0.2.1:1/v1/systemone",
                        "allow_insecure_http": True,
                        "jev_timeout": 0.5,
                        "agents": [{"name": "a1", "desc": "d1", "provider_id": "p1"}],
                    }
                )
                event = build_event(message_str="hi")
                await harness.run_message_route(event)
            messages = "\n".join(r.getMessage() for r in logs)
            self.assertNotIn("allow_insecure_http", messages)
            self.assertNotIn("已按 https 处理", messages)
        finally:
            if harness is not None:
                await harness.close()


# ===========================================================================
# F5: Circuit breaker & session LRU (5 tests)
# ===========================================================================


class TestF05CircuitBreakerAndLru(unittest.IsolatedAsyncioTestCase):
    async def test_f05_circuit_breaker_trips_after_three_failures(self) -> None:
        harness = await PluginHarness.create(
            agents=[{"name": "coder", "desc": "code", "provider_id": "p1"}]
        )
        try:
            harness.context.register_provider("p1")
            for _ in range(3):
                harness.server.enqueue_response("/v1/systemone", status=500, json_body={"err": 1})
            harness.server.set_default_jev("coder", 0.95)

            for idx in range(4):
                ev = build_event(message_str=f"msg {idx}")
                await harness.run_message_route(ev)

            self.assertEqual(len(harness.server.jev_requests), 3)
        finally:
            await harness.close()

    async def test_f05_success_resets_failure_streak(self) -> None:
        harness = await PluginHarness.create(
            agents=[{"name": "coder", "desc": "code", "provider_id": "p1"}]
        )
        try:
            harness.context.register_provider("p1")
            ok_body = {"answers": {"agent": {"choice": "coder", "confidence": 0.9}}}
            harness.server.enqueue_response("/v1/systemone", status=500, json_body={"e": 1})
            harness.server.enqueue_response("/v1/systemone", status=500, json_body={"e": 2})
            harness.server.enqueue_response("/v1/systemone", status=200, json_body=ok_body)
            harness.server.enqueue_response("/v1/systemone", status=500, json_body={"e": 3})
            harness.server.enqueue_response("/v1/systemone", status=500, json_body={"e": 4})
            harness.server.enqueue_response("/v1/systemone", status=200, json_body=ok_body)

            events = [build_event(message_str=f"turn {i}") for i in range(6)]
            for ev in events:
                await harness.run_message_route(ev)

            self.assertEqual(len(harness.server.jev_requests), 6)
            self.assertEqual(events[5].get_extra("selected_provider"), "p1")
        finally:
            await harness.close()

    async def test_f05_low_confidence_does_not_trip_breaker(self) -> None:
        harness = await PluginHarness.create(
            agents=[{"name": "coder", "desc": "code", "provider_id": "p1"}]
        )
        try:
            harness.context.register_provider("p1")
            for _ in range(4):
                harness.server.enqueue_response(
                    "/v1/systemone",
                    status=200,
                    json_body={"answers": {"agent": {"choice": "coder", "confidence": 0.1}}},
                )
            harness.server.enqueue_response(
                "/v1/systemone",
                status=200,
                json_body={"answers": {"agent": {"choice": "coder", "confidence": 0.9}}},
            )
            events = [build_event(message_str=f"msg {i}") for i in range(5)]
            for ev in events:
                await harness.run_message_route(ev)

            self.assertEqual(len(harness.server.jev_requests), 5)
            self.assertEqual(events[4].get_extra("selected_provider"), "p1")
        finally:
            await harness.close()

    async def test_f05_last_agent_hint_recorded_on_hit_and_cleared_on_miss(self) -> None:
        harness = await PluginHarness.create(
            agents=[{"name": "coder", "desc": "code", "provider_id": "p1"}]
        )
        try:
            harness.context.register_provider("p1")
            harness.server.enqueue_response(
                "/v1/systemone",
                status=200,
                json_body={"answers": {"agent": {"choice": "coder", "confidence": 0.9}}},
            )
            harness.server.enqueue_response(
                "/v1/systemone",
                status=200,
                json_body={"answers": {"agent": {"choice": "coder", "confidence": 0.1}}},
            )
            harness.server.enqueue_response(
                "/v1/systemone",
                status=200,
                json_body={"answers": {"agent": {"choice": "coder", "confidence": 0.9}}},
            )

            await harness.run_message_route(build_event(message_str="first question", session_id="s_lru"))
            await harness.run_message_route(build_event(message_str="second question", session_id="s_lru"))
            await harness.run_message_route(build_event(message_str="third question", session_id="s_lru"))

            state_turn2 = harness.server.jev_requests[1].json_body["state"]
            state_turn3 = harness.server.jev_requests[2].json_body["state"]
            self.assertIn("coder", state_turn2)
            self.assertNotIn("coder", state_turn3)
        finally:
            await harness.close()

    async def test_f05_last_agent_lru_evicts_oldest_beyond_500(self) -> None:
        harness = await PluginHarness.create(
            agents=[{"name": "coder", "desc": "code", "provider_id": "p1"}]
        )
        try:
            harness.context.register_provider("p1")
            harness.server.set_default_jev("coder", 0.9)
            for idx in range(505):
                await harness.run_message_route(
                    build_event(message_str="ping", session_id=f"u_{idx}")
                )

            harness.server.clear_requests()
            # Probe oldest (evicted) and newest (retained) without re-promoting oldest first
            harness.server.set_default_jev("coder", 0.1)
            await harness.run_message_route(build_event(message_str="probe oldest", session_id="u_0"))
            await harness.run_message_route(build_event(message_str="probe newest", session_id="u_504"))

            self.assertNotIn("coder", harness.server.jev_requests[0].json_body["state"])
            self.assertIn("coder", harness.server.jev_requests[1].json_body["state"])
        finally:
            await harness.close()


# ===========================================================================
# F6: Wake guard & pure-media routing (6 tests)
# ===========================================================================


class TestF06WakeGuardAndPureMedia(unittest.IsolatedAsyncioTestCase):
    async def test_f06_skip_commands_true_ignores_slash_command(self) -> None:
        agents = [{"name": "coder", "desc": "code", "provider_id": "p1"}]
        for skip_cmd, expected_calls, expected_pid in ((True, 0, None), (False, 1, "p1")):
            harness = await PluginHarness.create(
                config_factory=lambda srv, sc=skip_cmd: {
                    "decision_backend": "jev",
                    "typesafe_api_key": "k",
                    "api_url": srv.jev_url,
                    "skip_commands": sc,
                    "agents": agents,
                }
            )
            try:
                harness.context.register_provider("p1")
                harness.server.set_default_jev("coder", 0.9)
                ev = build_event(message_str="/help")
                await harness.run_message_route(ev)
                self.assertEqual(len(harness.server.requests), expected_calls)
                self.assertEqual(ev.get_extra("selected_provider"), expected_pid)
            finally:
                await harness.close()

    async def test_f06_group_message_without_wake_skipped_when_only_wake_true(self) -> None:
        harness = await PluginHarness.create(
            agents=[{"name": "coder", "desc": "code", "provider_id": "p1"}]
        )
        try:
            harness.context.register_provider("p1")
            harness.server.set_default_jev("coder", 0.95)
            ev = build_event(
                message_str="anyone around?",
                is_private=False,
                is_wake=False,
                components=[Plain(text="anyone around?")],
            )
            await harness.run_message_route(ev)
            self.assertEqual(len(harness.server.requests), 0)
            self.assertIsNone(ev.get_extra("selected_provider"))
        finally:
            await harness.close()

    async def test_f06_group_message_is_wake_true_but_not_addressed_skipped(self) -> None:
        harness = await PluginHarness.create(
            agents=[{"name": "coder", "desc": "code", "provider_id": "p1"}]
        )
        try:
            harness.context.register_provider("p1")
            harness.server.set_default_jev("coder", 0.95)
            ev = build_event(
                message_str="just normal group chatter",
                is_private=False,
                is_wake=True,
                components=[Plain(text="just normal group chatter")],
            )
            await harness.run_message_route(ev)
            self.assertEqual(len(harness.server.requests), 0)
            self.assertIsNone(ev.get_extra("selected_provider"))
        finally:
            await harness.close()

    async def test_f06_group_message_addressed_via_at_reply_or_wake_prefix_routes(self) -> None:
        harness = await PluginHarness.create(
            agents=[{"name": "coder", "desc": "code", "provider_id": "p1"}],
            wake_prefixes=["小助手"],
        )
        try:
            harness.context.register_provider("p1")
            harness.server.set_default_jev("coder", 0.95)
            bot_id = "bot_1001"
            cases = [
                ("at_self", [At(qq=bot_id), Plain(text=" fix bug")], "fix bug"),
                ("at_all", [AtAll(), Plain(text=" fix bug")], "fix bug"),
                ("reply_self", [Reply(id="r1", sender_id=bot_id, chain=[]), Plain(text=" follow up")], "follow up"),
                ("reply_chain_at", [Reply(id="r2", sender_id="other", chain=[At(qq=bot_id)]), Plain(text=" check")], "check"),
                ("wake_prefix", [Plain(text="小助手 写段代码")], "写段代码"),
            ]
            for label, comps, msg_str in cases:
                ev = build_event(
                    message_str=msg_str,
                    is_private=False,
                    is_wake=True,
                    self_id=bot_id,
                    components=comps,
                )
                await harness.run_message_route(ev)
                self.assertEqual(ev.get_extra("selected_provider"), "p1", f"failed on {label}")
            self.assertEqual(len(harness.server.requests), 5)
        finally:
            await harness.close()

    async def test_f06_pure_image_with_empty_message_str_routes(self) -> None:
        harness = await PluginHarness.create(
            agents=[{"name": "vision", "desc": "images", "provider_id": "p_vis"}]
        )
        try:
            harness.context.register_provider("p_vis")
            harness.server.set_default_jev("vision", 0.91)
            ev = build_event(
                message_str="",
                is_private=True,
                components=[make_media_image()],
            )
            await harness.run_message_route(ev)
            self.assertEqual(len(harness.server.requests), 1)
            self.assertEqual(ev.get_extra("selected_provider"), "p_vis")
        finally:
            await harness.close()

    async def test_f06_pure_reply_audio_with_empty_message_str_routes(self) -> None:
        agents = [
            {"name": "audio_agent", "desc": "voice", "provider_id": "p_aud"},
            {"name": "chat", "desc": "text", "provider_id": "p_chat"},
        ]
        harness = await PluginHarness.create(
            config_factory=lambda srv: {
                "decision_backend": "gemini",
                "gemini_api_key": "gkey",
                "gemini_api_url": srv.gemini_url,
                "gemini_multimodal": True,
                "agents": agents,
            }
        )
        try:
            harness.context.register_provider("p_aud")
            harness.context.register_provider("p_chat")
            harness.server.set_default_gemini("audio_agent", 0.93)
            ev = build_event(
                message_str="",
                is_private=False,
                is_wake=True,
                self_id="bot_1001",
                components=[
                    At(qq="bot_1001"),
                    Reply(id="r1", sender_id="other", chain=[make_media_record()]),
                ],
            )
            await harness.run_message_route(ev)
            self.assertEqual(len(harness.server.gemini_requests), 1)
            inp = harness.server.gemini_requests[0].json_body["input"]
            self.assertIsInstance(inp, list)
            self.assertTrue(any(b.get("type") == "audio" for b in inp))
            self.assertEqual(ev.get_extra("selected_provider"), "p_aud")
        finally:
            await harness.close()


# ===========================================================================
# F7: Bounded multimodal media collector (6 tests)
# ===========================================================================


class TestF07MultimodalMediaCollector(unittest.IsolatedAsyncioTestCase):
    async def _gemini_harness(self, *, multimodal: bool = True, media_max_mb: float = 10.0) -> PluginHarness:
        agents = [
            {"name": "mm", "desc": "multimodal", "provider_id": "p_mm"},
            {"name": "txt", "desc": "text", "provider_id": "p_txt"},
        ]
        harness = await PluginHarness.create(
            config_factory=lambda srv: {
                "decision_backend": "gemini",
                "gemini_api_key": "gkey",
                "gemini_api_url": srv.gemini_url,
                "gemini_multimodal": multimodal,
                "media_max_mb": media_max_mb,
                "agents": agents,
            }
        )
        harness.context.register_provider("p_mm")
        harness.context.register_provider("p_txt")
        harness.server.set_default_gemini("mm", 0.9)
        return harness

    async def test_f07_gemini_collects_local_image_and_reply_audio_blocks(self) -> None:
        harness = await self._gemini_harness()
        try:
            img_path = harness.make_temp_file("pic.png", TINY_PNG_BYTES)
            wav_path = harness.make_temp_file("voice.wav", TINY_WAV_BYTES)
            ev = build_event(
                message_str="analyze both",
                components=[
                    make_media_image(img_path),
                    Reply(id="r1", sender_id="u1", chain=[make_media_record(wav_path)]),
                ],
            )
            await harness.run_message_route(ev)
            inp = harness.server.gemini_requests[0].json_body["input"]
            self.assertIsInstance(inp, list)
            self.assertEqual(inp[0]["type"], "text")
            img_blocks = [b for b in inp if b.get("type") == "image"]
            aud_blocks = [b for b in inp if b.get("type") == "audio"]
            self.assertEqual(len(img_blocks), 1)
            self.assertEqual(len(aud_blocks), 1)
            self.assertEqual(img_blocks[0]["data"], base64.b64encode(TINY_PNG_BYTES).decode("ascii"))
            self.assertEqual(aud_blocks[0]["data"], base64.b64encode(TINY_WAV_BYTES).decode("ascii"))
        finally:
            await harness.close()

    async def test_f07_gemini_multimodal_disabled_or_jev_backend_omits_media(self) -> None:
        h_gem = await self._gemini_harness(multimodal=False)
        try:
            ev = build_event(message_str="see pic", components=[make_media_image()])
            await h_gem.run_message_route(ev)
            inp = h_gem.server.gemini_requests[0].json_body["input"]
            self.assertIsInstance(inp, str)
        finally:
            await h_gem.close()

        h_jev = await PluginHarness.create(
            agents=[{"name": "a1", "desc": "d1", "provider_id": "p1"}]
        )
        try:
            h_jev.context.register_provider("p1")
            h_jev.server.set_default_jev("a1", 0.9)
            ev = build_event(message_str="see pic", components=[make_media_image()])
            await h_jev.run_message_route(ev)
            b64 = base64.b64encode(TINY_PNG_BYTES).decode("ascii")
            self.assertNotIn(b64, h_jev.server.jev_requests[0].json_body["state"])
        finally:
            await h_jev.close()

    async def test_f07_media_block_count_capped_at_4(self) -> None:
        harness = await self._gemini_harness()
        try:
            comps = [Plain(text="six images")]
            for i in range(6):
                p = harness.make_temp_file(f"img_{i}.png", TINY_PNG_BYTES)
                comps.append(make_media_image(p))
            ev = build_event(message_str="six images", components=comps)
            await harness.run_message_route(ev)
            inp = harness.server.gemini_requests[0].json_body["input"]
            self.assertIsInstance(inp, list)
            self.assertEqual(len(inp), 5)  # 1 text + 4 media
        finally:
            await harness.close()

    async def test_f07_per_file_media_max_mb_skips_oversized_file(self) -> None:
        harness = await self._gemini_harness(media_max_mb=1.0)
        try:
            big_bytes = b"\x89PNG\r\n\x1a\n" + (b"A" * (1536 * 1024))
            small_bytes = b"\x89PNG\r\n\x1a\n" + (b"B" * (10 * 1024))
            big_p = harness.make_temp_file("big.png", big_bytes)
            small_p = harness.make_temp_file("small.png", small_bytes)
            ev = build_event(
                message_str="check sizes",
                components=[make_media_image(big_p), make_media_image(small_p)],
            )
            await harness.run_message_route(ev)
            inp = harness.server.gemini_requests[0].json_body["input"]
            media_blocks = [b for b in inp if b.get("type") == "image"]
            self.assertEqual(len(media_blocks), 1)
            self.assertEqual(
                media_blocks[0]["data"],
                base64.b64encode(small_bytes).decode("ascii"),
            )
        finally:
            await harness.close()

    async def test_f07_total_media_14mb_cap_enforced(self) -> None:
        harness = await self._gemini_harness(media_max_mb=10.0)
        try:
            eight_mb_1 = b"\x89PNG\r\n\x1a\n" + (b"1" * (8 * 1024 * 1024))
            eight_mb_2 = b"\x89PNG\r\n\x1a\n" + (b"2" * (8 * 1024 * 1024))
            p1 = harness.make_temp_file("eight1.png", eight_mb_1)
            p2 = harness.make_temp_file("eight2.png", eight_mb_2)
            ev = build_event(
                message_str="two 8mb",
                components=[make_media_image(p1), make_media_image(p2)],
            )
            await harness.run_message_route(ev)
            inp = harness.server.gemini_requests[0].json_body["input"]
            media_blocks = [b for b in inp if b.get("type") == "image"]
            self.assertEqual(len(media_blocks), 1)
        finally:
            await harness.close()

    async def test_f07_remote_http_url_skipped_ssrf_safe_and_data_uri_accepted(self) -> None:
        harness = await self._gemini_harness()
        try:
            b64 = base64.b64encode(TINY_PNG_BYTES).decode("ascii")
            ev = build_event(
                message_str="ssrf check",
                components=[
                    make_media_image(convert_result="https://169.254.169.254/latest/meta-data"),
                    make_media_image(convert_result=f"data:image/png;base64,{b64}"),
                ],
            )
            await harness.run_message_route(ev)
            inp = harness.server.gemini_requests[0].json_body["input"]
            media_blocks = [b for b in inp if b.get("type") == "image"]
            self.assertEqual(len(media_blocks), 1)
            self.assertEqual(media_blocks[0]["data"], b64)
            self.assertEqual(media_blocks[0]["mime_type"], "image/png")
        finally:
            await harness.close()


# ===========================================================================
# F8: State text assembly (5 tests)
# ===========================================================================


class TestF08StateTextAssembly(unittest.IsolatedAsyncioTestCase):
    async def test_f08_share_context_false_omits_history(self) -> None:
        harness = await PluginHarness.create(
            config_factory=lambda srv: {
                "decision_backend": "jev",
                "typesafe_api_key": "k",
                "api_url": srv.jev_url,
                "share_context_with_jev": False,
                "history_rounds": 4,
                "agents": [{"name": "a1", "desc": "d1", "provider_id": "p1"}],
            }
        )
        try:
            ev = build_event(message_str="current question", session_id="s_ctx_off")
            harness.context.conversation_manager.seed_history(
                ev.unified_msg_origin,
                [
                    {"role": "user", "content": "SECRET_HISTORY_MARKER_1"},
                    {"role": "assistant", "content": "SECRET_HISTORY_MARKER_2"},
                ],
            )
            await harness.run_message_route(ev)
            state = harness.server.jev_requests[0].json_body["state"]
            self.assertNotIn("SECRET_HISTORY_MARKER", state)
            self.assertIn("current question", state)
        finally:
            await harness.close()

    async def test_f08_share_context_true_includes_history_window_and_filters_checkpoint(self) -> None:
        harness = await PluginHarness.create(
            config_factory=lambda srv: {
                "decision_backend": "jev",
                "typesafe_api_key": "k",
                "api_url": srv.jev_url,
                "share_context_with_jev": True,
                "history_rounds": 2,
                "agents": [{"name": "a1", "desc": "d1", "provider_id": "p1"}],
            }
        )
        try:
            ev = build_event(message_str="latest turn", session_id="s_ctx_on")
            harness.context.conversation_manager.seed_history(
                ev.unified_msg_origin,
                [
                    {"role": "user", "content": "ROUND_1_U"},
                    {"role": "assistant", "content": "ROUND_1_A"},
                    {"role": "user", "content": "ROUND_2_U"},
                    {"role": "assistant", "content": "ROUND_2_A"},
                    {"role": "_checkpoint", "content": {"id": "ckpt_99"}},
                    {"role": "user", "content": "ROUND_3_U"},
                    {"role": "assistant", "content": "ROUND_3_A"},
                    {"role": "user", "content": "ROUND_4_U"},
                    {"role": "assistant", "content": "ROUND_4_A"},
                ],
            )
            await harness.run_message_route(ev)
            state = harness.server.jev_requests[0].json_body["state"]
            self.assertIn("ROUND_3_U", state)
            self.assertIn("ROUND_4_A", state)
            self.assertNotIn("ROUND_1_U", state)
            self.assertNotIn("ROUND_2_U", state)
            self.assertNotIn("_checkpoint", state)
            self.assertNotIn("ckpt_99", state)
        finally:
            await harness.close()

    async def test_f08_multimodal_history_blocks_folded_to_placeholder(self) -> None:
        harness = await PluginHarness.create(
            config_factory=lambda srv: {
                "decision_backend": "jev",
                "typesafe_api_key": "k",
                "api_url": srv.jev_url,
                "share_context_with_jev": True,
                "history_rounds": 2,
                "agents": [{"name": "a1", "desc": "d1", "provider_id": "p1"}],
            }
        )
        try:
            ev = build_event(message_str="what next?", session_id="s_mm_fold")
            harness.context.conversation_manager.seed_history(
                ev.unified_msg_origin,
                [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "look at diagram"},
                            {"type": "image_url", "image_url": {"url": "data:image/png;base64,RAW_B64_LEAK"}},
                        ],
                    },
                    {"role": "assistant", "content": "looks good"},
                ],
            )
            await harness.run_message_route(ev)
            state = harness.server.jev_requests[0].json_body["state"]
            self.assertIn("look at diagram", state)
            self.assertNotIn("RAW_B64_LEAK", state)
            self.assertNotIn("'image_url'", state)
        finally:
            await harness.close()

    async def test_f08_pure_media_empty_user_msg_uses_media_placeholder(self) -> None:
        harness = await PluginHarness.create(
            agents=[{"name": "vis", "desc": "vision", "provider_id": "p1"}]
        )
        try:
            ev = build_event(message_str="", components=[make_media_image()])
            await harness.run_message_route(ev)
            state = harness.server.jev_requests[0].json_body["state"]
            self.assertTrue(state.strip())
            # Should not leave empty trailing prompt after label
            self.assertFalse(state.rstrip().endswith(":"))
        finally:
            await harness.close()

    async def test_f08_state_text_capped_at_6000_chars(self) -> None:
        harness = await PluginHarness.create(
            agents=[{"name": "a1", "desc": "d1", "provider_id": "p1"}]
        )
        try:
            huge_msg = ("X" * 9950) + "TAIL_ANCHOR_XYZ"
            ev = build_event(message_str=huge_msg)
            await harness.run_message_route(ev)
            state = harness.server.jev_requests[0].json_body["state"]
            self.assertLessEqual(len(state), 6050)
            self.assertIn("TAIL_ANCHOR_XYZ", state)
        finally:
            await harness.close()


# ===========================================================================
# F9: Dual decision backends & HTTP lifecycle (6 tests)
# ===========================================================================


class TestF09DualBackendsAndHttp(unittest.IsolatedAsyncioTestCase):
    async def test_f09_jev_request_schema_auth_and_answer_parsing(self) -> None:
        harness = await PluginHarness.create(
            config_factory=lambda srv: {
                "decision_backend": "jev",
                "typesafe_api_key": "jev-secret-xyz",
                "api_url": srv.jev_url,
                "jev_model": "jev-1.13.0",
                "agents": [{"name": "coder", "desc": "coding", "provider_id": "p_code"}],
            }
        )
        try:
            harness.context.register_provider("p_code")
            harness.server.enqueue_response(
                "/v1/systemone",
                status=200,
                json_body={"answers": {"agent": {"value": "coder", "score": 0.88}}},
            )
            ev = build_event(message_str="write tests")
            await harness.run_message_route(ev)

            req = harness.server.jev_requests[0]
            self.assertEqual(req.header("Authorization"), "Bearer jev-secret-xyz")
            self.assertEqual(req.json_body["model"], "jev-1.13.0")
            q = req.json_body["questions"]["agent"]
            self.assertEqual(q["type"], "choice")
            self.assertEqual(q["criteria"], {"coder": "coding"})
            self.assertEqual(ev.get_extra("selected_provider"), "p_code")
        finally:
            await harness.close()

    async def test_f09_gemini_request_schema_auth_sanitized_keys_and_mapping(self) -> None:
        harness = await PluginHarness.create(
            config_factory=lambda srv: {
                "decision_backend": "gemini",
                "gemini_api_key": "gem-secret-999",
                "gemini_api_url": srv.gemini_url,
                "gemini_model": "models/gemini-decision-1",
                "agents": [
                    {"name": "代码.助手", "desc": "写代码", "provider_id": "p_cn_code"},
                    {"name": "日常 闲聊", "desc": "聊天", "provider_id": "p_cn_chat"},
                ],
            }
        )
        try:
            harness.context.register_provider("p_cn_code")
            harness.context.register_provider("p_cn_chat")

            async def _echo_first_key(cap: CapturedRequest) -> web.Response:
                criteria = cap.json_body["questions"]["agent"]["criteria"]
                chosen_key = next(iter(criteria.keys()))
                return web.json_response(
                    {"answers": {"agent": {"choice": chosen_key, "confidence": 0.94}}}
                )

            harness.server.set_handler("/v1beta/decisions", _echo_first_key)
            ev = build_event(message_str="写一个快排")
            await harness.run_message_route(ev)

            req = harness.server.gemini_requests[0]
            self.assertEqual(req.header("x-goog-api-key"), "gem-secret-999")
            self.assertEqual(req.json_body["model"], "gemini-decision-1")
            criteria = req.json_body["questions"]["agent"]["criteria"]
            self.assertEqual(len(criteria), 2)
            for k in criteria:
                self.assertRegex(k, r"^[A-Za-z0-9_-]{1,64}$")
            self.assertEqual(ev.get_extra("selected_provider"), "p_cn_code")
        finally:
            await harness.close()

    async def test_f09_gemini_skips_when_fewer_than_two_agents(self) -> None:
        harness = await PluginHarness.create(
            config_factory=lambda srv: {
                "decision_backend": "gemini",
                "gemini_api_key": "gkey",
                "gemini_api_url": srv.gemini_url,
                "agents": [{"name": "solo", "desc": "only one", "provider_id": "p1"}],
            }
        )
        try:
            harness.context.register_provider("p1")
            ev = build_event(message_str="hello")
            await harness.run_message_route(ev)
            self.assertEqual(len(harness.server.gemini_requests), 0)
            self.assertIsNone(ev.get_extra("selected_provider"))
        finally:
            await harness.close()

    async def test_f09_gemini_prompt_feedback_block_reason_falls_back(self) -> None:
        harness = await PluginHarness.create(
            config_factory=lambda srv: {
                "decision_backend": "gemini",
                "gemini_api_key": "gkey",
                "gemini_api_url": srv.gemini_url,
                "agents": [
                    {"name": "a1", "desc": "d1", "provider_id": "p1"},
                    {"name": "a2", "desc": "d2", "provider_id": "p2"},
                ],
            }
        )
        try:
            harness.context.register_provider("p1")
            harness.context.register_provider("p2")
            harness.server.set_default_gemini("a1", 0.99, block_reason="SAFETY")
            ev = build_event(message_str="blocked input")
            await harness.run_message_route(ev)
            self.assertIsNone(ev.get_extra("selected_provider"))
        finally:
            await harness.close()

    async def test_f09_gemini_400_multimodal_falls_back_to_text_only_retry(self) -> None:
        harness = await PluginHarness.create(
            config_factory=lambda srv: {
                "decision_backend": "gemini",
                "gemini_api_key": "gkey",
                "gemini_api_url": srv.gemini_url,
                "gemini_multimodal": True,
                "agents": [
                    {"name": "vision", "desc": "images", "provider_id": "p_vis"},
                    {"name": "chat", "desc": "chat", "provider_id": "p_chat"},
                ],
            }
        )
        try:
            harness.context.register_provider("p_vis")
            harness.context.register_provider("p_chat")

            async def _reject_multimodal(cap: CapturedRequest) -> web.Response:
                if isinstance(cap.json_body.get("input"), list):
                    return web.json_response({"error": "unsupported media"}, status=400)
                return web.json_response(
                    {"answers": {"agent": {"choice": "vision", "confidence": 0.91}}}
                )

            harness.server.set_handler("/v1beta/decisions", _reject_multimodal)
            ev = build_event(message_str="check picture", components=[make_media_image()])
            await harness.run_message_route(ev)

            self.assertEqual(len(harness.server.gemini_requests), 2)
            self.assertIsInstance(harness.server.gemini_requests[0].json_body["input"], list)
            self.assertIsInstance(harness.server.gemini_requests[1].json_body["input"], str)
            self.assertEqual(ev.get_extra("selected_provider"), "p_vis")
        finally:
            await harness.close()

    async def test_f09_confidence_normalization_concurrency_and_redaction(self) -> None:
        secret = "SUPER_SECRET_JEV_KEY_XYZ"
        harness = await PluginHarness.create(
            config_factory=lambda srv: {
                "decision_backend": "jev",
                "typesafe_api_key": secret,
                "api_url": srv.jev_url,
                "min_confidence": 0.80,
                "max_concurrency": 2,
                "agents": [{"name": "coder", "desc": "code", "provider_id": "p1"}],
            }
        )
        try:
            harness.context.register_provider("p1")
            # Percentage 85 -> 0.85 (>= 0.80); "NaN" -> 0.0 (< 0.80)
            harness.server.enqueue_response(
                "/v1/systemone",
                status=200,
                json_body={"answers": {"agent": {"choice": "coder", "confidence": 85}}},
            )
            harness.server.enqueue_response(
                "/v1/systemone",
                status=200,
                json_body={"answers": {"agent": {"choice": "coder", "confidence": "NaN"}}},
            )
            e_pct = build_event(message_str="pct", session_id="s1")
            e_nan = build_event(message_str="nan", session_id="s2")
            await harness.run_message_route(e_pct)
            await harness.run_message_route(e_nan)
            self.assertEqual(e_pct.get_extra("selected_provider"), "p1")
            self.assertIsNone(e_nan.get_extra("selected_provider"))

            # Concurrency semaphore <= 2 across 5 simultaneous turns
            harness.server.clear_requests()
            for _ in range(5):
                harness.server.enqueue_response(
                    "/v1/systemone",
                    status=200,
                    json_body={"answers": {"agent": {"choice": "coder", "confidence": 0.9}}},
                    delay_sec=0.08,
                )
            burst_events = [build_event(message_str=f"burst {i}", session_id=f"b_{i}") for i in range(5)]
            await asyncio.gather(*(harness.run_message_route(e) for e in burst_events))
            self.assertLessEqual(harness.server.max_observed_concurrent, 2)

            # 128 KiB 401 body containing API key must be bounded & redacted in logs
            oversized_401 = (f"unauthorized key={secret} " + ("Z" * (128 * 1024))).encode("utf-8")
            harness.server.enqueue_response("/v1/systemone", status=401, raw_body=oversized_401)
            with capture_astrbot_logs(logging.WARNING) as logs:
                e_err = build_event(message_str="auth fail", session_id="s_401")
                await harness.run_message_route(e_err)
            log_text = "\n".join(r.getMessage() for r in logs)
            self.assertNotIn(secret, log_text)
            self.assertIsNone(e_err.get_extra("selected_provider"))
        finally:
            await harness.close()


# ===========================================================================
# F10: ToolSet isolation & stable ordering (5 tests)
# ===========================================================================


class TestF10ToolSetIsolationAndOrder(unittest.IsolatedAsyncioTestCase):
    async def test_f10_whitelist_returns_new_toolset_without_mutating_original(self) -> None:
        harness = await PluginHarness.create(
            agents=[
                {
                    "name": "coder",
                    "desc": "code",
                    "provider_id": "p1",
                    "tools": ["tool_b"],
                }
            ]
        )
        try:
            harness.context.register_provider("p1")
            harness.server.set_default_jev("coder", 0.95)
            orig_ts = build_toolset([("tool_a", "mod.a"), ("tool_b", "mod.b"), ("tool_c", None)])
            orig_tools_id = id(orig_ts.tools)
            orig_names = list(orig_ts.names())

            ev = build_event(message_str="use tool_b")
            req = build_provider_request(prompt="use tool_b", func_tool=orig_ts)
            await harness.run_message_route(ev)
            await harness.run_llm_request(ev, req)

            self.assertIsNot(req.func_tool, orig_ts)
            self.assertEqual(req.func_tool.names(), ["tool_b"])
            self.assertEqual(id(orig_ts.tools), orig_tools_id)
            self.assertEqual(orig_ts.names(), orig_names)
        finally:
            await harness.close()

    async def test_f10_empty_whitelist_disables_all_tools_fail_closed(self) -> None:
        harness = await PluginHarness.create(
            agents=[
                {
                    "name": "chat",
                    "desc": "chat",
                    "provider_id": "p1",
                    "tools": [],
                }
            ]
        )
        try:
            harness.context.register_provider("p1")
            harness.server.set_default_jev("chat", 0.95)
            orig_ts = build_toolset([("tool_a", "mod.a"), ("tool_b", "mod.b")])
            orig_names = list(orig_ts.names())

            ev = build_event(message_str="just chat")
            req = build_provider_request(prompt="just chat", func_tool=orig_ts)
            await harness.run_message_route(ev)
            await harness.run_llm_request(ev, req)

            self.assertIsNot(req.func_tool, orig_ts)
            self.assertTrue(req.func_tool.empty())
            self.assertEqual(orig_ts.names(), orig_names)
        finally:
            await harness.close()

    async def test_f10_star_wildcard_leaves_all_tools_unfiltered(self) -> None:
        harness = await PluginHarness.create(
            agents=[
                {
                    "name": "all_tools",
                    "desc": "everything",
                    "provider_id": "p1",
                    "tools": ["*"],
                }
            ]
        )
        try:
            harness.context.register_provider("p1")
            harness.server.set_default_jev("all_tools", 0.95)
            orig_ts = build_toolset([("tool_a", "mod.a"), ("mcp_tool", None)])

            ev = build_event(message_str="do anything")
            req = build_provider_request(prompt="do anything", func_tool=orig_ts)
            await harness.run_message_route(ev)
            await harness.run_llm_request(ev, req)

            self.assertEqual(set(req.func_tool.names()), {"tool_a", "mcp_tool"})
        finally:
            await harness.close()

    async def test_f10_plugin_name_and_exact_tool_name_matching_fail_closed(self) -> None:
        harness = await PluginHarness.create(
            agents=[
                {
                    "name": "scoped",
                    "desc": "scoped tools",
                    "provider_id": "p1",
                    "tools": ["plugin_alpha", "exact_from_beta"],
                }
            ]
        )
        try:
            harness.context.register_provider("p1")
            harness.server.set_default_jev("scoped", 0.95)
            orig_ts = build_toolset(
                [
                    ("alpha_one", "ext.alpha"),
                    ("alpha_two", "ext.alpha"),
                    ("exact_from_beta", "ext.beta"),
                    ("blocked_from_beta", "ext.beta"),
                    ("unmapped_mcp", None),
                ]
            )
            with registered_star_plugins({"ext.alpha": "plugin_alpha", "ext.beta": "plugin_beta"}):
                ev = build_event(message_str="run scoped")
                req = build_provider_request(prompt="run scoped", func_tool=orig_ts)
                await harness.run_message_route(ev)
                await harness.run_llm_request(ev, req)

            self.assertEqual(
                set(req.func_tool.names()),
                {"alpha_one", "alpha_two", "exact_from_beta"},
            )
        finally:
            await harness.close()

    async def test_f10_deterministic_sorting_across_input_permutations(self) -> None:
        harness = await PluginHarness.create(
            agents=[
                {
                    "name": "sorted",
                    "desc": "sorted",
                    "provider_id": "p1",
                    "tools": ["z_tool", "a_tool", "m_tool"],
                }
            ]
        )
        try:
            harness.context.register_provider("p1")
            harness.server.set_default_jev("sorted", 0.95)
            ts1 = build_toolset([("z_tool", "m.z"), ("a_tool", "m.a"), ("m_tool", "m.m")])
            ts2 = build_toolset([("m_tool", "m.m"), ("z_tool", "m.z"), ("a_tool", "m.a")])

            ev1 = build_event(message_str="run 1", session_id="s1")
            req1 = build_provider_request(prompt="run 1", func_tool=ts1)
            await harness.run_message_route(ev1)
            await harness.run_llm_request(ev1, req1)

            ev2 = build_event(message_str="run 2", session_id="s2")
            req2 = build_provider_request(prompt="run 2", func_tool=ts2)
            await harness.run_message_route(ev2)
            await harness.run_llm_request(ev2, req2)

            self.assertEqual(req1.func_tool.names(), req2.func_tool.names())
            self.assertEqual(req1.func_tool.names(), ["a_tool", "m_tool", "z_tool"])
        finally:
            await harness.close()


# ===========================================================================
# F11: Temp fragment persona & prompt injection (5 tests)
# ===========================================================================


class TestF11TempFragmentInjection(unittest.IsolatedAsyncioTestCase):
    async def test_f11_system_prompt_never_mutated_and_temp_part_appended(self) -> None:
        harness = await PluginHarness.create(
            agents=[
                {
                    "name": "coder",
                    "desc": "code",
                    "provider_id": "p1",
                    "system_prompt": "Always include unit tests.",
                }
            ]
        )
        try:
            harness.context.register_provider("p1")
            harness.server.set_default_jev("coder", 0.95)
            ev = build_event(message_str="implement parser")
            req = build_provider_request(prompt="implement parser", system_prompt="BASE_SYSTEM")
            await harness.run_message_route(ev)
            await harness.run_llm_request(ev, req)

            self.assertEqual(req.system_prompt, "BASE_SYSTEM")
            self.assertGreaterEqual(len(req.extra_user_content_parts), 1)
            last_part = req.extra_user_content_parts[-1]
            self.assertIsInstance(last_part, TextPart)
            self.assertTrue(getattr(last_part, "_no_save", False))
            self.assertTrue(last_part.model_dump_for_context().get("_no_save"))
            self.assertIn("Always include unit tests.", last_part.text)

            # Verify AstrBot checkpoint persistence strips temp parts
            run_ctx = build_run_context(
                harness.context,
                ev,
                [("user", [TextPart(text="implement parser"), last_part])],
            )
            dumped = dump_messages_with_checkpoints(run_ctx.messages)
            self.assertNotIn("Always include unit tests.", json.dumps(dumped, ensure_ascii=False))
        finally:
            await harness.close()

    async def test_f11_priority_minus_100_runs_after_priority_zero_hooks(self) -> None:
        harness = await PluginHarness.create(
            agents=[
                {
                    "name": "coder",
                    "desc": "code",
                    "provider_id": "p1",
                    "system_prompt": "TRAILING_AGENT_INSTR",
                }
            ]
        )
        try:
            harness.context.register_provider("p1")
            harness.server.set_default_jev("coder", 0.95)
            ev = build_event(message_str="go")
            req = build_provider_request(prompt="go", system_prompt="BASE")

            async def _memory_hook(_ev, r):
                r.extra_user_content_parts.append(TextPart(text="MEMORY_HOOK_P0"))

            await harness.run_message_route(ev)
            await harness.run_llm_request(ev, req, mid_priority_hook=_memory_hook)

            self.assertEqual(len(req.extra_user_content_parts), 2)
            self.assertEqual(_extract_part_text(req.extra_user_content_parts[0]), "MEMORY_HOOK_P0")
            self.assertIn("TRAILING_AGENT_INSTR", _extract_part_text(req.extra_user_content_parts[1]))
            self.assertTrue(getattr(req.extra_user_content_parts[1], "_no_save", False))
        finally:
            await harness.close()

    async def test_f11_persona_resolved_via_astrbot_persona_manager(self) -> None:
        harness = await PluginHarness.create(
            agents=[
                {
                    "name": "pirate",
                    "desc": "pirate persona",
                    "persona_id": "pirate_v3",
                    "provider_id": "p1",
                }
            ]
        )
        try:
            harness.context.register_provider("p1")
            harness.context.persona_manager.add_persona(
                "pirate_v3", "Speak like a cheerful sea captain."
            )
            harness.server.set_default_jev("pirate", 0.95)
            ev = build_event(message_str="ahoy")
            req = build_provider_request(prompt="ahoy", system_prompt="IMMUTABLE_BASE")
            await harness.run_message_route(ev)
            await harness.run_llm_request(ev, req)

            self.assertEqual(req.system_prompt, "IMMUTABLE_BASE")
            self.assertEqual(len(req.extra_user_content_parts), 1)
            part = req.extra_user_content_parts[0]
            self.assertIsInstance(part, TextPart)
            self.assertTrue(getattr(part, "_no_save", False))
            self.assertIn("Speak like a cheerful sea captain.", part.text)
        finally:
            await harness.close()

    async def test_f11_missing_persona_id_falls_back_gracefully(self) -> None:
        harness = await PluginHarness.create(
            agents=[
                {
                    "name": "coder",
                    "desc": "code",
                    "persona_id": "does_not_exist",
                    "system_prompt": "Fallback prompt remains active.",
                    "provider_id": "p1",
                }
            ]
        )
        try:
            harness.context.register_provider("p1")
            harness.server.set_default_jev("coder", 0.95)
            ev = build_event(message_str="hello")
            req = build_provider_request(prompt="hello", system_prompt="BASE")
            await harness.run_message_route(ev)
            await harness.run_llm_request(ev, req)

            self.assertEqual(req.system_prompt, "BASE")
            self.assertEqual(len(req.extra_user_content_parts), 1)
            self.assertIn("Fallback prompt remains active.", req.extra_user_content_parts[0].text)
            self.assertTrue(getattr(req.extra_user_content_parts[0], "_no_save", False))
        finally:
            await harness.close()

    async def test_f11_no_persona_and_no_system_prompt_appends_nothing(self) -> None:
        harness = await PluginHarness.create(
            agents=[
                {
                    "name": "plain_agent",
                    "desc": "only provider",
                    "persona_id": "",
                    "system_prompt": "",
                    "provider_id": "p1",
                }
            ]
        )
        try:
            harness.context.register_provider("p1")
            harness.server.set_default_jev("plain_agent", 0.95)
            ev = build_event(message_str="hello")
            req = build_provider_request(prompt="hello", system_prompt="BASE")
            await harness.run_message_route(ev)
            await harness.run_llm_request(ev, req)

            self.assertEqual(req.system_prompt, "BASE")
            self.assertEqual(req.extra_user_content_parts, [])
        finally:
            await harness.close()


# ===========================================================================
# F12: Concurrency-safe per-turn routing & failover (6 tests)
# ===========================================================================


class TestF12ConcurrencyAndFailover(unittest.IsolatedAsyncioTestCase):
    async def test_f12_selected_provider_set_and_missing_primary_falls_back_in_preflight(self) -> None:
        harness = await PluginHarness.create(
            agents=[
                {
                    "name": "coder",
                    "desc": "code",
                    "provider_id": "missing_primary",
                    "fallback_provider_ids": ["missing_fb1", "alive_fb2"],
                }
            ]
        )
        try:
            harness.context.register_provider("alive_fb2")
            harness.server.set_default_jev("coder", 0.95)
            ev = build_event(message_str="help")
            await harness.run_message_route(ev)
            self.assertEqual(ev.get_extra("selected_provider"), "alive_fb2")
        finally:
            await harness.close()

    async def test_f12_concurrent_events_isolated_extras(self) -> None:
        harness = await PluginHarness.create(
            config_factory=lambda srv: {
                "decision_backend": "jev",
                "typesafe_api_key": "k",
                "api_url": srv.jev_url,
                "max_concurrency": 10,
                "agents": [
                    {
                        "name": "coder",
                        "desc": "code",
                        "provider_id": "p_coder",
                        "system_prompt": "INSTR_CODER",
                        "tools": ["tool_code"],
                    },
                    {
                        "name": "writer",
                        "desc": "write",
                        "provider_id": "p_writer",
                        "system_prompt": "INSTR_WRITER",
                        "tools": ["tool_write"],
                    },
                ],
            }
        )
        try:
            harness.context.register_provider("p_coder")
            harness.context.register_provider("p_writer")

            async def _by_state(cap: CapturedRequest) -> web.Response:
                st = cap.json_body.get("state", "")
                await asyncio.sleep(0.02)
                choice = "coder" if "TAG_CODER" in st else "writer"
                return web.json_response(
                    {"answers": {"agent": {"choice": choice, "confidence": 0.95}}}
                )

            harness.server.set_handler("/v1/systemone", _by_state)

            n_tasks = 10
            route_barrier = asyncio.Barrier(n_tasks)

            async def _run_one(idx: int):
                want_coder = idx % 2 == 0
                tag = "TAG_CODER" if want_coder else "TAG_WRITER"
                ev = build_event(message_str=f"{tag}_{idx}", session_id="shared_session")
                ts = build_toolset([("tool_code", "m.c"), ("tool_write", "m.w")])
                req = build_provider_request(prompt=f"{tag}_{idx}", func_tool=ts)
                try:
                    await harness.run_message_route(ev)
                except BaseException:
                    await route_barrier.abort()
                    raise
                await asyncio.wait_for(route_barrier.wait(), timeout=5.0)
                await harness.run_llm_request(ev, req)
                return want_coder, ev, req

            results = await asyncio.gather(*(_run_one(i) for i in range(n_tasks)))
            for want_coder, ev, req in results:
                exp_pid = "p_coder" if want_coder else "p_writer"
                exp_tool = "tool_code" if want_coder else "tool_write"
                exp_instr = "INSTR_CODER" if want_coder else "INSTR_WRITER"
                self.assertEqual(ev.get_extra("selected_provider"), exp_pid)
                self.assertEqual(req.func_tool.names(), [exp_tool])
                self.assertIn(exp_instr, _extract_part_text(req.extra_user_content_parts[-1]))
        finally:
            await harness.close()

    async def test_f12_on_llm_response_failover_replaces_err_and_forwards_temp_parts(self) -> None:
        harness = await PluginHarness.create(
            agents=[
                {
                    "name": "coder",
                    "desc": "code",
                    "provider_id": "p_main",
                    "fallback_provider_ids": ["p_fb1", "p_fb2"],
                    "system_prompt": "TEMP_FAILOVER_INSTR",
                }
            ]
        )
        try:
            harness.context.register_provider("p_main")
            fb1 = harness.context.register_provider(
                "p_fb1", [LLMResponse(role="err", completion_text="fb1 429")]
            )
            fb2 = harness.context.register_provider(
                "p_fb2", [LLMResponse(role="assistant", completion_text="Recovered answer")]
            )
            harness.server.set_default_jev("coder", 0.95)

            ev = build_event(message_str="solve this")
            req = build_provider_request(prompt="solve this")
            await harness.run_message_route(ev)
            await harness.run_llm_request(ev, req)

            resp = LLMResponse(
                role="err",
                completion_text="primary 500",
                tools_call_name=["stale_tool"],
                tools_call_ids=["id_1"],
                tools_call_args=[{"x": 1}],
            )
            await harness.run_llm_response(ev, resp)

            self.assertEqual(len(fb1.calls), 1)
            self.assertEqual(len(fb2.calls), 1)
            self.assertEqual(resp.role, "assistant")
            self.assertEqual(resp.completion_text, "Recovered answer")
            self.assertEqual(resp.tools_call_name, [])
            self.assertEqual(resp.tools_call_ids, [])
            self.assertEqual(resp.tools_call_args, [])
            forwarded_parts = fb2.calls[0]["extra_user_content_parts"] or []
            self.assertTrue(
                any("TEMP_FAILOVER_INSTR" in _extract_part_text(p) for p in forwarded_parts)
            )
        finally:
            await harness.close()

    async def test_f12_on_llm_response_noop_when_success_or_unrouted(self) -> None:
        harness = await PluginHarness.create(
            agents=[
                {
                    "name": "coder",
                    "desc": "code",
                    "provider_id": "p_main",
                    "fallback_provider_ids": ["p_fb"],
                }
            ]
        )
        try:
            harness.context.register_provider("p_main")
            fb = harness.context.register_provider("p_fb")
            harness.server.set_default_jev("coder", 0.95)

            # Routed but primary succeeded
            ev_ok = build_event(message_str="ok")
            req_ok = build_provider_request(prompt="ok")
            await harness.run_message_route(ev_ok)
            await harness.run_llm_request(ev_ok, req_ok)
            resp_ok = LLMResponse(role="assistant", completion_text="good")
            await harness.run_llm_response(ev_ok, resp_ok)
            self.assertEqual(fb.calls, [])

            # Unrouted error
            harness.server.set_default_jev("coder", 0.1)
            ev_unrouted = build_event(message_str="miss")
            req_unrouted = build_provider_request(prompt="miss")
            await harness.run_message_route(ev_unrouted)
            await harness.run_llm_request(ev_unrouted, req_unrouted)
            resp_err = LLMResponse(role="err", completion_text="boom")
            await harness.run_llm_response(ev_unrouted, resp_err)
            self.assertEqual(fb.calls, [])
            self.assertEqual(resp_err.role, "err")
        finally:
            await harness.close()

    async def test_f12_on_agent_done_repairs_last_assistant_message_after_failover(self) -> None:
        harness = await PluginHarness.create(
            agents=[
                {
                    "name": "coder",
                    "desc": "code",
                    "provider_id": "p_main",
                    "fallback_provider_ids": ["p_fb1"],
                }
            ]
        )
        try:
            harness.context.register_provider("p_main")
            harness.context.register_provider(
                "p_fb1", [LLMResponse(role="assistant", completion_text="Fallback OK")]
            )
            harness.server.set_default_jev("coder", 0.95)

            ev = build_event(message_str="fix crash")
            req = build_provider_request(prompt="fix crash")
            resp, run_ctx = await harness.run_full_turn(
                ev,
                req,
                primary_response=LLMResponse(role="err", completion_text="primary boom"),
            )
            self.assertEqual(resp.role, "assistant")
            self.assertEqual(resp.completion_text, "Fallback OK")
            self.assertEqual(_extract_message_text(run_ctx.messages[-1].content), "Fallback OK")
        finally:
            await harness.close()

    async def test_f12_all_fallbacks_fail_preserves_original_error(self) -> None:
        harness = await PluginHarness.create(
            agents=[
                {
                    "name": "coder",
                    "desc": "code",
                    "provider_id": "p_main",
                    "fallback_provider_ids": ["p_fb1", "p_fb2"],
                }
            ]
        )
        try:
            harness.context.register_provider("p_main")
            harness.context.register_provider("p_fb1", [RuntimeError("fb1 network down")])
            harness.context.register_provider(
                "p_fb2", [LLMResponse(role="err", completion_text="fb2 503")]
            )
            harness.server.set_default_jev("coder", 0.95)

            ev = build_event(message_str="fail all")
            req = build_provider_request(prompt="fail all")
            resp, run_ctx = await harness.run_full_turn(
                ev,
                req,
                primary_response=LLMResponse(role="err", completion_text="primary boom"),
            )
            self.assertEqual(resp.role, "err")
            self.assertEqual(_extract_message_text(run_ctx.messages[-1].content), "primary boom")
        finally:
            await harness.close()


# ===========================================================================
# F13: Thin Star plugin entry (5 tests)
# ===========================================================================


class TestF13ThinStarPluginEntry(unittest.IsolatedAsyncioTestCase):
    async def test_f13_subclass_of_star_and_no_deprecated_register(self) -> None:
        main_path = PLUGIN_ROOT / "main.py"
        plugin_cls = load_plugin_class()
        self.assertTrue(issubclass(plugin_cls, Star))

        src = main_path.read_text(encoding="utf-8")
        lines = src.splitlines()
        self.assertLess(len(lines), 250, f"main.py should remain thin (<250 lines), got {len(lines)}")

        tree = ast.parse(src, filename=str(main_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                imported = {a.name for a in node.names}
                self.assertNotIn("register", imported, "main.py must not import deprecated @register")
            elif isinstance(node, ast.ClassDef):
                for dec in node.decorator_list:
                    dec_name = dec.id if isinstance(dec, ast.Name) else getattr(getattr(dec, "func", None), "id", None)
                    self.assertNotEqual(dec_name, "register", "main.py must not use @register decorator")

    async def test_f13_lifecycle_hooks_registered_with_expected_priorities(self) -> None:
        harness = await PluginHarness.create()
        try:
            grouped = get_plugin_handlers(harness.plugin)
            self.assertEqual(len(grouped.get(EventType.AdapterMessageEvent, [])), 1)
            msg_prio = grouped[EventType.AdapterMessageEvent][0].extras_configs.get("priority")
            self.assertEqual(msg_prio, 100)

            llm_req_handlers = grouped.get(EventType.OnLLMRequestEvent, [])
            prios = [int(h.extras_configs.get("priority", 0)) for h in llm_req_handlers]
            self.assertIn(100, prios)
            self.assertIn(-100, prios)

            self.assertGreaterEqual(len(grouped.get(EventType.OnLLMResponseEvent, [])), 1)
            self.assertGreaterEqual(len(grouped.get(EventType.OnAgentDoneEvent, [])), 1)
        finally:
            await harness.close()

    async def test_f13_terminate_closes_aiohttp_session_cleanly(self) -> None:
        harness = await PluginHarness.create(
            agents=[{"name": "coder", "desc": "code", "provider_id": "p1"}]
        )
        try:
            harness.context.register_provider("p1")
            harness.server.set_default_jev("coder", 0.9)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ResourceWarning)
                await harness.run_message_route(build_event(message_str="hello"))
                await harness.plugin.terminate()
                await harness.plugin.terminate()  # Idempotent second call
            res_warns = [w for w in caught if issubclass(w.category, ResourceWarning)]
            self.assertEqual(res_warns, [])
        finally:
            await harness.close()

    async def test_f13_event_loop_change_safely_recreates_http_session(self) -> None:
        harness = await PluginHarness.create(
            agents=[{"name": "coder", "desc": "code", "provider_id": "p1"}]
        )
        try:
            harness.context.register_provider("p1")
            harness.server.set_default_jev("coder", 0.95)

            def _run_in_fresh_loop(session_id: str) -> str | None:
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                try:
                    ev = build_event(message_str=f"msg {session_id}", session_id=session_id)
                    loop.run_until_complete(harness.run_message_route(ev))
                    return ev.get_extra("selected_provider")
                finally:
                    loop.run_until_complete(asyncio.sleep(0))
                    loop.close()

            with ThreadPoolExecutor(max_workers=1) as pool:
                p_first = await asyncio.get_running_loop().run_in_executor(pool, _run_in_fresh_loop, "loop1")
                p_second = await asyncio.get_running_loop().run_in_executor(pool, _run_in_fresh_loop, "loop2")

            self.assertEqual(p_first, "p1")
            self.assertEqual(p_second, "p1")
            self.assertEqual(len(harness.server.jev_requests), 2)
        finally:
            await harness.close()

    async def test_f13_full_turn_passthrough_when_unmatched_or_disabled(self) -> None:
        harness = await PluginHarness.create(
            agents=[
                {
                    "name": "coder",
                    "desc": "code",
                    "provider_id": "p1",
                    "system_prompt": "SHOULD_NOT_INJECT",
                    "tools": [],
                }
            ]
        )
        try:
            harness.context.register_provider("p1")
            harness.server.set_default_jev("coder", 0.10)  # Below min_confidence=0.55

            orig_ts = build_toolset([("t1", "m.1"), ("t2", "m.2")])
            ev = build_event(message_str="unrelated greeting")
            req = build_provider_request(
                prompt="unrelated greeting",
                system_prompt="BASE_SYS",
                func_tool=orig_ts,
            )
            resp, run_ctx = await harness.run_full_turn(
                ev,
                req,
                primary_response=LLMResponse(role="assistant", completion_text="normal reply"),
            )

            self.assertIsNone(ev.get_extra("selected_provider"))
            self.assertEqual(req.system_prompt, "BASE_SYS")
            self.assertIs(req.func_tool, orig_ts)
            self.assertEqual(req.extra_user_content_parts, [])
            self.assertEqual(resp.completion_text, "normal reply")
            self.assertEqual(_extract_message_text(run_ctx.messages[-1].content), "normal reply")
        finally:
            await harness.close()
