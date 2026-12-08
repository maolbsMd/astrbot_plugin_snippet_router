"""Unit tests for metadata.yaml, _conf_schema.json, config parsing, and URL resolution."""

from __future__ import annotations

import math
import os
import sys
import tempfile
import unittest
from pathlib import Path

import yarl

if __package__ is None:
    _repo_root = Path(__file__).resolve().parent.parent
    if str(_repo_root) not in sys.path:
        sys.path.insert(0, str(_repo_root))

import tests  # noqa: F401, E402  -- initializes isolated ASTRBOT_ROOT before astrbot imports

from astrbot.core.config.astrbot_config import AstrBotConfig  # noqa: E402
from astrbot.core.star.star_manager import PluginManager  # noqa: E402
from astrbot.core.star.updater import _PluginUpdater  # noqa: E402
from astrbot.dashboard.services.config_service import validate_config  # noqa: E402

import router_core  # noqa: E402
from router_core import (  # noqa: E402
    AgentConfig,
    DEFAULT_GEMINI_MODEL,
    DEFAULT_GEMINI_URL,
    DEFAULT_JEV_MODEL,
    DEFAULT_JEV_URL,
    MAX_HISTORY_ROUNDS,
    MediaBlock,
    RouterConfig,
    force_https,
    parse_config,
    resolve_gemini_url,
    resolve_jev_url,
)

REPO_ROOT = tests.REPO_ROOT

EXPECTED_SCHEMA_KEYS = {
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

EXPECTED_AGENT_ITEM_KEYS = {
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

V2_NON_GOAL_KEYS = {
    "temp_snippet",
    "system_prompt_override",
    "tool_mode",
    "allowed_tools",
    "is_default",
    "cache_ttl",
    "recent_routes",
    "recent_turns",
    "pending_context",
}


class TestMetadataAndSchema(unittest.TestCase):
    def test_metadata_yaml_validates_with_astrbot(self) -> None:
        inspect_res = _PluginUpdater.inspect_plugin_directory(REPO_ROOT)
        self.assertEqual(inspect_res.get("metadata_entry"), "metadata.yaml")

        md = PluginManager._load_plugin_metadata(str(REPO_ROOT))
        self.assertIsNotNone(md)
        assert md is not None
        self.assertEqual(md.name, "astrbot_plugin_snippet_router")
        self.assertEqual(md.version, "1.1.0")
        self.assertEqual(md.astrbot_version, ">=4.24.0")
        self.assertEqual(
            md.repo, "https://github.com/maolbsMd/astrbot_plugin_snippet_router"
        )
        self.assertTrue(md.author)
        self.assertTrue(md.desc)
        self.assertEqual(len(md.support_platforms), 13)

        PluginManager._validate_importable_name(md.name)
        ok, err = PluginManager._validate_astrbot_version_specifier(md.astrbot_version)
        self.assertTrue(ok, msg=err or "")
        self.assertIsNone(err)

    def test_conf_schema_validates_with_astrbot_config_and_service(self) -> None:
        schema = PluginManager._load_plugin_config_schema(
            str(REPO_ROOT / "_conf_schema.json")
        )
        self.assertIsInstance(schema, dict)
        self.assertEqual(set(schema.keys()), EXPECTED_SCHEMA_KEYS)
        self.assertTrue(V2_NON_GOAL_KEYS.isdisjoint(schema.keys()))

        agent_items = schema["agents"]["templates"]["agent"]["items"]
        self.assertEqual(set(agent_items.keys()), EXPECTED_AGENT_ITEM_KEYS)
        self.assertTrue(V2_NON_GOAL_KEYS.isdisjoint(agent_items.keys()))

        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = AstrBotConfig(
                config_path=os.path.join(tmpdir, "plugin_config.json"),
                schema=schema,
            )
            parsed_default = parse_config(cfg)
            self.assertEqual(parsed_default.decision_backend, "jev")
            self.assertEqual(parsed_default.max_concurrency, 4)
            self.assertEqual(parsed_default.api_url, DEFAULT_JEV_URL)
            self.assertEqual(
                parsed_default.gemini_api_url, f"{DEFAULT_GEMINI_URL}/decisions"
            )

            agent_item_cfg = AstrBotConfig(
                config_path=os.path.join(tmpdir, "agent_item.json"),
                schema=agent_items,
            )
            errors, normalized_default = validate_config(
                dict(cfg), schema, is_core=False
            )
            self.assertEqual(errors, [])
            self.assertIsInstance(normalized_default, dict)

            populated = {
                **dict(cfg),
                "decision_backend": "gemini",
                "max_concurrency": 8,
                "agents": [
                    {
                        "__template_key": "agent",
                        **dict(agent_item_cfg),
                        "name": "coder",
                        "desc": "Programming & debugging",
                        "provider_id": "openai_main",
                        "fallback_provider_ids": ["anthropic_backup"],
                        "system_prompt": "Write clean code.",
                        "tools": ["astrbot_plugin_web", "run_tests"],
                    }
                ],
            }
            errors, normalized_populated = validate_config(
                populated, schema, is_core=False
            )
            self.assertEqual(errors, [])
            parsed_pop = parse_config(normalized_populated)
            self.assertEqual(parsed_pop.decision_backend, "gemini")
            self.assertEqual(parsed_pop.max_concurrency, 8)
            self.assertEqual(len(parsed_pop.agents), 1)
            self.assertEqual(parsed_pop.agents[0].name, "coder")
            self.assertEqual(
                parsed_pop.agents[0].fallback_provider_ids, ("anthropic_backup",)
            )
            self.assertEqual(
                parsed_pop.agents[0].tools, ("astrbot_plugin_web", "run_tests")
            )

            invalid = {
                **dict(cfg),
                "agents": [
                    {
                        "__template_key": "agent",
                        "name": "broken",
                        "tools": "not_a_list",
                    }
                ],
            }
            bad_errors, _ = validate_config(invalid, schema, is_core=False)
            self.assertGreater(len(bad_errors), 0)

    def test_no_data_dir_created_in_repo_root(self) -> None:
        self.assertFalse((REPO_ROOT / "data").exists())


class TestModelsAndExports(unittest.TestCase):
    def test_m1_exports_and_mediablock_three_fields(self) -> None:
        block = MediaBlock("image/png", "YWJj", 3)
        self.assertEqual(block.mime_type, "image/png")
        self.assertEqual(block.data_b64, "YWJj")
        self.assertEqual(block.size_bytes, 3)

        self.assertTrue(hasattr(router_core, "parse_config"))
        self.assertTrue(hasattr(router_core, "CircuitBreaker"))
        self.assertTrue(hasattr(router_core, "LastAgentLRU"))
        agent_fields = {f.name for f in AgentConfig.__dataclass_fields__.values()}
        router_fields = {f.name for f in RouterConfig.__dataclass_fields__.values()}
        self.assertTrue(V2_NON_GOAL_KEYS.isdisjoint(agent_fields))
        self.assertTrue(V2_NON_GOAL_KEYS.isdisjoint(router_fields))


class TestConfigParsing(unittest.TestCase):
    def test_none_and_empty_config_defaults(self) -> None:
        for raw in (None, {}):
            cfg = parse_config(raw)
            self.assertEqual(cfg.decision_backend, "jev")
            self.assertEqual(cfg.api_url, DEFAULT_JEV_URL)
            self.assertEqual(cfg.jev_model, DEFAULT_JEV_MODEL)
            self.assertEqual(cfg.gemini_model, DEFAULT_GEMINI_MODEL)
            self.assertEqual(cfg.gemini_api_url, f"{DEFAULT_GEMINI_URL}/decisions")
            self.assertTrue(cfg.gemini_multimodal)
            self.assertEqual(cfg.media_max_mb, 10.0)
            self.assertEqual(cfg.media_max_bytes, 10 * 1024 * 1024)
            self.assertEqual(cfg.jev_timeout, 3.0)
            self.assertEqual(cfg.min_confidence, 0.55)
            self.assertFalse(cfg.share_context_with_jev)
            self.assertTrue(cfg.skip_commands)
            self.assertTrue(cfg.only_wake_in_group)
            self.assertEqual(cfg.history_rounds, 2)
            self.assertEqual(cfg.max_concurrency, 4)
            self.assertEqual(cfg.agents, ())

    def test_numeric_clamping_and_bool_nan_inf_guards(self) -> None:
        # Out-of-bounds clamping
        cfg = parse_config(
            {
                "media_max_mb": 0.1,
                "jev_timeout": 99.0,
                "min_confidence": -0.5,
                "max_concurrency": 100,
                "history_rounds": 120,
            }
        )
        self.assertEqual(cfg.media_max_mb, 1.0)
        self.assertEqual(cfg.jev_timeout, 10.0)
        self.assertEqual(cfg.min_confidence, 0.0)
        self.assertEqual(cfg.max_concurrency, 32)
        self.assertEqual(cfg.history_rounds, MAX_HISTORY_ROUNDS)

        cfg_upper = parse_config(
            {
                "media_max_mb": 50.0,
                "jev_timeout": 0.1,
                "min_confidence": 2.5,
                "max_concurrency": 0,
                "history_rounds": 0,
            }
        )
        self.assertEqual(cfg_upper.media_max_mb, 20.0)
        self.assertEqual(cfg_upper.jev_timeout, 0.5)
        self.assertEqual(cfg_upper.min_confidence, 1.0)
        self.assertEqual(cfg_upper.max_concurrency, 1)
        self.assertEqual(cfg_upper.history_rounds, 0)

        # Bool, NaN, Inf, and non-numeric strings rejected
        cfg_bad = parse_config(
            {
                "media_max_mb": True,
                "jev_timeout": math.nan,
                "min_confidence": math.inf,
                "max_concurrency": False,
                "history_rounds": True,
            }
        )
        self.assertEqual(cfg_bad.media_max_mb, 10.0)
        self.assertEqual(cfg_bad.jev_timeout, 3.0)
        self.assertEqual(cfg_bad.min_confidence, 0.55)
        self.assertEqual(cfg_bad.max_concurrency, 4)
        self.assertEqual(cfg_bad.history_rounds, 2)

        cfg_neg_inf = parse_config(
            {
                "media_max_mb": -math.inf,
                "jev_timeout": "bad",
                "min_confidence": False,
                "max_concurrency": "nan",
                "history_rounds": "invalid",
            }
        )
        self.assertEqual(cfg_neg_inf.media_max_mb, 10.0)
        self.assertEqual(cfg_neg_inf.jev_timeout, 3.0)
        self.assertEqual(cfg_neg_inf.min_confidence, 0.55)
        self.assertEqual(cfg_neg_inf.max_concurrency, 4)
        self.assertEqual(cfg_neg_inf.history_rounds, 2)

    def test_history_rounds_negative_caps_to_max(self) -> None:
        self.assertEqual(parse_config({"history_rounds": -1}).history_rounds, 50)
        self.assertEqual(parse_config({"history_rounds": -99}).history_rounds, 50)

    def test_decision_backend_validation_and_gemini_model_prefix(self) -> None:
        warnings: list[str] = []
        cfg = parse_config(
            {
                "decision_backend": "UNKNOWN_BACKEND",
                "gemini_model": "models/gemini-decision-1",
            },
            warn_fn=warnings.append,
        )
        self.assertEqual(cfg.decision_backend, "jev")
        self.assertEqual(len(warnings), 1)
        self.assertEqual(cfg.gemini_model, "gemini-decision-1")

        cfg_gemini = parse_config(
            {"decision_backend": "  GEMINI ", "gemini_model": "models/"}
        )
        self.assertEqual(cfg_gemini.decision_backend, "gemini")
        self.assertEqual(cfg_gemini.gemini_model, DEFAULT_GEMINI_MODEL)

    def test_agents_unwrapping_dedup_and_tools_parsing(self) -> None:
        cfg = parse_config(
            {
                "agents": [
                    "not-a-dict",
                    {"name": "   "},
                    {
                        "agent": {
                            "name": " coder ",
                            "desc": " Code tasks ",
                            "persona_id": " dev_persona ",
                            "provider_id": " p1 ",
                            "fallback_provider_ids": " p2 , p3, p2 , ",
                            "system_prompt": " Be concise ",
                            "tools": ["*", "extra"],
                        }
                    },
                    {
                        "__template_key": "agent",
                        "name": "coder",  # duplicate, should be ignored
                        "desc": "Duplicate should lose",
                    },
                    {
                        "__template_key": "agent",
                        "name": "writer",
                        "desc": "Writing tasks",
                        "fallback_provider_ids": ["p4", "p4", "p5"],
                        "tools": "web_search, summarize ",
                    },
                    {
                        "name": "no_tools_explicit",
                        "tools": [],
                    },
                    {
                        "name": "tools_omitted",
                    },
                ]
            }
        )
        self.assertEqual(len(cfg.agents), 4)

        coder = cfg.agents[0]
        self.assertEqual(coder.name, "coder")
        self.assertEqual(coder.desc, "Code tasks")
        self.assertEqual(coder.persona_id, "dev_persona")
        self.assertFalse(coder.replace_global_persona)
        self.assertEqual(coder.provider_id, "p1")
        self.assertEqual(coder.fallback_provider_ids, ("p2", "p3"))
        self.assertEqual(coder.system_prompt, "Be concise")
        self.assertEqual(coder.tool_filter_mode, "whitelist")
        self.assertEqual(coder.tools, ("*", "extra"))
        self.assertTrue(coder.raw_tools_configured)

        cfg_modes = parse_config(
            {
                "agents": [
                    {
                        "name": "bl_agent",
                        "replace_global_persona": True,
                        "tool_filter_mode": " BLACKLIST ",
                        "tools": ["dangerous_tool"],
                    },
                    {
                        "name": "bad_mode_agent",
                        "replace_global_persona": "false",
                        "tool_filter_mode": "unknown_mode",
                    },
                ]
            }
        )
        self.assertTrue(cfg_modes.agents[0].replace_global_persona)
        self.assertEqual(cfg_modes.agents[0].tool_filter_mode, "blacklist")
        self.assertFalse(cfg_modes.agents[1].replace_global_persona)
        self.assertEqual(cfg_modes.agents[1].tool_filter_mode, "whitelist")

        writer = cfg.agents[1]
        self.assertEqual(writer.name, "writer")
        self.assertEqual(writer.fallback_provider_ids, ("p4", "p5"))
        self.assertEqual(writer.tools, ("web_search", "summarize"))
        self.assertTrue(writer.raw_tools_configured)

        explicit_empty = cfg.agents[2]
        self.assertEqual(explicit_empty.tools, ())
        self.assertTrue(explicit_empty.raw_tools_configured)

        omitted = cfg.agents[3]
        self.assertEqual(omitted.tools, ())
        self.assertFalse(omitted.raw_tools_configured)

        self.assertIs(cfg.get_agent("writer"), writer)
        self.assertIsNone(cfg.get_agent("missing"))


class TestUrlNormalizationAndHttpsUpgrade(unittest.TestCase):
    def test_force_https_basics_and_scheme_validation(self) -> None:
        self.assertEqual(force_https("", False), "")
        self.assertEqual(force_https("   ", False), "")
        self.assertEqual(force_https("ftp://example.com/v1", False), "")
        self.assertEqual(force_https("https://", False), "")
        self.assertEqual(force_https("http://[::1", False), "")
        self.assertEqual(force_https("api.example.com/v1", False), "https://api.example.com/v1")

    def test_force_https_upgrades_non_loopback_http(self) -> None:
        warnings: list[str] = []
        self.assertEqual(
            force_https("HTTP://proxy.example.com:8443/v1", False, warn_fn=warnings.append),
            "https://proxy.example.com:8443/v1",
        )
        self.assertEqual(len(warnings), 1)

        # allow_insecure_http=True preserves http without warning
        warnings2: list[str] = []
        self.assertEqual(
            force_https("http://proxy.example.com:8443/v1", True, warn_fn=warnings2.append),
            "http://proxy.example.com:8443/v1",
        )
        self.assertEqual(warnings2, [])

    def test_force_https_loopback_exemptions(self) -> None:
        for url in (
            "http://localhost:8080/v1",
            "http://127.0.0.1:8080/v1",
            "http://[::1]:8080/v1",
            "http://user:pass@127.0.0.1:9000/v1",
            "http://localhost?foo=bar",
        ):
            warnings: list[str] = []
            self.assertEqual(force_https(url, False, warn_fn=warnings.append), url)
            self.assertEqual(warnings, [])

    def test_resolve_jev_url(self) -> None:
        self.assertEqual(resolve_jev_url("", False), DEFAULT_JEV_URL)
        self.assertEqual(resolve_jev_url("ftp://bad.example", False), DEFAULT_JEV_URL)
        self.assertEqual(
            resolve_jev_url("api.example.com", False),
            "https://api.example.com/v1/systemone",
        )
        self.assertEqual(
            resolve_jev_url("https://api.example.com/v1/", False),
            "https://api.example.com/v1/systemone",
        )
        self.assertEqual(
            resolve_jev_url("https://api.example.com/v1/custom", False),
            "https://api.example.com/v1/custom",
        )
        self.assertEqual(
            resolve_jev_url("http://127.0.0.1:8000", False),
            "http://127.0.0.1:8000/v1/systemone",
        )

    def test_resolve_gemini_url(self) -> None:
        self.assertEqual(
            resolve_gemini_url("", False), f"{DEFAULT_GEMINI_URL}/decisions"
        )
        self.assertEqual(
            resolve_gemini_url("ftp://bad.example", False),
            f"{DEFAULT_GEMINI_URL}/decisions",
        )
        self.assertEqual(
            resolve_gemini_url("https://gateway.example", False),
            "https://gateway.example/v1beta/decisions",
        )
        self.assertEqual(
            resolve_gemini_url("https://gateway.example:8443", False),
            "https://gateway.example:8443/v1beta/decisions",
        )
        self.assertEqual(
            resolve_gemini_url("https://generativelanguage.googleapis.com/v1beta", False),
            "https://generativelanguage.googleapis.com/v1beta/decisions",
        )
        self.assertEqual(
            resolve_gemini_url(
                "https://generativelanguage.googleapis.com/v1beta/decisions", False
            ),
            "https://generativelanguage.googleapis.com/v1beta/decisions",
        )
        self.assertEqual(
            resolve_gemini_url("https://gateway.example/proxy", False),
            "https://gateway.example/proxy/decisions",
        )

    def test_parse_config_warns_once_for_multiple_http_urls(self) -> None:
        warnings: list[str] = []
        cfg = parse_config(
            {
                "api_url": "http://jev.example.com",
                "gemini_api_url": "http://gemini.example.com",
                "allow_insecure_http": False,
            },
            warn_fn=warnings.append,
        )
        self.assertEqual(cfg.api_url, "https://jev.example.com/v1/systemone")
        self.assertEqual(
            cfg.gemini_api_url, "https://gemini.example.com/v1beta/decisions"
        )
        self.assertEqual(len(warnings), 1)

        # With allow_insecure_http=True, no warnings and http preserved
        warnings_allowed: list[str] = []
        cfg_http = parse_config(
            {
                "api_url": "http://jev.example.com",
                "gemini_api_url": "http://gemini.example.com",
                "allow_insecure_http": True,
            },
            warn_fn=warnings_allowed.append,
        )
        self.assertEqual(cfg_http.api_url, "http://jev.example.com/v1/systemone")
        self.assertEqual(
            cfg_http.gemini_api_url, "http://gemini.example.com/v1beta/decisions"
        )
        self.assertEqual(warnings_allowed, [])

    def test_bare_schemes_and_empty_authorities_fallback_to_defaults(self) -> None:
        bare_inputs = (
            "http://",
            "https://",
            "ftp://",
            "http:///",
            "https:///",
            "http://?x=1",
            "http://#frag",
            "http:",
            "https:",
            "ftp:",
        )
        for bad in bare_inputs:
            warnings: list[str] = []
            self.assertEqual(force_https(bad, False, warn_fn=warnings.append), "", msg=bad)
            self.assertEqual(warnings, [], msg=bad)
            self.assertEqual(resolve_jev_url(bad, False), DEFAULT_JEV_URL, msg=bad)
            self.assertEqual(
                resolve_gemini_url(bad, False),
                f"{DEFAULT_GEMINI_URL}/decisions",
                msg=bad,
            )

        cfg_warnings: list[str] = []
        cfg = parse_config(
            {"api_url": "http://", "gemini_api_url": "https://"},
            warn_fn=cfg_warnings.append,
        )
        self.assertEqual(cfg.api_url, DEFAULT_JEV_URL)
        self.assertEqual(cfg.gemini_api_url, f"{DEFAULT_GEMINI_URL}/decisions")
        self.assertEqual(cfg_warnings, [])

    def test_opaque_schemes_and_malformed_authorities_rejected(self) -> None:
        rejected_inputs = (
            "javascript:alert(1)",
            "data:text/html,<script>alert(1)</script>",
            "mailto:user@example.com",
            "tel:123",
            "tel:+123456",
            "about:blank",
            "file:///etc/passwd",
            "javascript://comment/%0aalert(1)",
            "http://evil.com\\@localhost/v1",
            "evil.com\\@localhost/v1",
            "http://localhost\\evil/v1",
            "http://bad host/v1",
            "http://localhost\n/v1",
            "http://localhost\t/v1",
            "http://localhost/v1\x00",
            "http://[]/v1",
            "http://[::1]abc/v1",
            "http://[not-ipv6]/v1",
            "http://[::1]:0/v1",
            "http://[::1]:65536/v1",
            "http://[::1]:abc/v1",
            "http://example.com:0/v1",
            "http://example.com:99999/v1",
            "http://example.com:abc/v1",
            "http://example.com:/v1",
            "http://:8080/v1",
            "http://a@b@c/v1",
        )
        for bad in rejected_inputs:
            warnings: list[str] = []
            self.assertEqual(force_https(bad, False, warn_fn=warnings.append), "", msg=bad)
            self.assertEqual(warnings, [], msg=bad)
            self.assertEqual(resolve_jev_url(bad, False), DEFAULT_JEV_URL, msg=bad)
            self.assertEqual(
                resolve_gemini_url(bad, False),
                f"{DEFAULT_GEMINI_URL}/decisions",
                msg=bad,
            )

        # Valid host:port shorthands & bracketed IPv6 remain accepted and yarl-compatible
        for raw, expected in (
            ("localhost:8080/v1", "https://localhost:8080/v1"),
            ("[::1]:8080/v1", "https://[::1]:8080/v1"),
            ("http://[::1]:8080/v1", "http://[::1]:8080/v1"),
            ("http://user:pass@remote.example:8443/v1", "https://user:pass@remote.example:8443/v1"),
        ):
            normalized = force_https(raw, False)
            self.assertEqual(normalized, expected, msg=raw)
            parsed = yarl.URL(normalized)
            self.assertIn(parsed.scheme, ("http", "https"))

    def test_resolve_urls_preserve_query_and_drop_fragment(self) -> None:
        jev_cases = (
            (
                "https://gateway.example/v1?api-version=2025",
                "https://gateway.example/v1/systemone?api-version=2025",
            ),
            (
                "https://gateway.example/v1/?api-version=2025#frag",
                "https://gateway.example/v1/systemone?api-version=2025",
            ),
            (
                "http://remote.example?x=1#y",
                "https://remote.example/v1/systemone?x=1",
            ),
            (
                "https://gateway.example/v1/systemone/?k=v#sec",
                "https://gateway.example/v1/systemone?k=v",
            ),
        )
        for raw, expected in jev_cases:
            resolved = resolve_jev_url(raw, False)
            self.assertEqual(resolved, expected, msg=raw)
            parsed = yarl.URL(resolved)
            self.assertEqual(str(parsed), resolved)

        gemini_cases = (
            (
                "http://remote.example?x=1#y",
                "https://remote.example/v1beta/decisions?x=1",
            ),
            (
                "https://gateway.example/v1?api-version=2025",
                "https://gateway.example/v1/decisions?api-version=2025",
            ),
            (
                "https://generativelanguage.googleapis.com/v1beta/?key=abc#frag",
                "https://generativelanguage.googleapis.com/v1beta/decisions?key=abc",
            ),
            (
                "https://generativelanguage.googleapis.com/v1beta/decisions/?key=abc#frag",
                "https://generativelanguage.googleapis.com/v1beta/decisions?key=abc",
            ),
        )
        for raw, expected in gemini_cases:
            resolved = resolve_gemini_url(raw, False)
            self.assertEqual(resolved, expected, msg=raw)
            parsed = yarl.URL(resolved)
            self.assertEqual(str(parsed), resolved)


if __name__ == "__main__":
    unittest.main()
