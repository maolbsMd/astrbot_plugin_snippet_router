"""Tests for saved configuration profiles, web panel controller, and AstrBot native view discovery."""

from __future__ import annotations

import asyncio
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

if __package__ is None:
    _repo_root = Path(__file__).resolve().parent.parent
    if str(_repo_root) not in sys.path:
        sys.path.insert(0, str(_repo_root))

import tests  # noqa: F401, E402  -- initializes isolated ASTRBOT_ROOT before astrbot imports

import router_core  # noqa: E402
from router_core import (  # noqa: E402
    PROFILE_EXPORT_FORMAT,
    WEB_API_PREFIX,
    PanelController,
    ProfileStore,
    config_fingerprint,
    normalize_config_dict,
)

REPO_ROOT = tests.REPO_ROOT


class _FakeProviderMeta:
    def __init__(self, pid: str, model: str, ptype: str = "openai_chat_completion"):
        self.id = pid
        self.model = model
        self.type = ptype


class _FakeProvider:
    def __init__(self, pid: str, model: str, ptype: str = "openai_chat_completion"):
        self._meta = _FakeProviderMeta(pid, model, ptype)

    def meta(self):
        return self._meta


class _FakePersonaManager:
    def __init__(self, personas):
        self._personas = personas

    async def get_all_personas(self):
        return list(self._personas)


class _FakeToolManager:
    def __init__(self, tools):
        self.func_list = list(tools)


class _FakeContext:
    def __init__(self):
        self.registered_web_apis = []
        self.persona_manager = _FakePersonaManager(
            [
                SimpleNamespace(persona_id="牧奈-全局核心", system_prompt="我是牧奈..."),
                SimpleNamespace(persona_id="红莉栖-嘴硬", system_prompt="少拿那种语气夸我"),
            ]
        )
        self._providers = [
            _FakeProvider("hydrogen-low", "gemini-4-hydrogen"),
            _FakeProvider("hydrogen-high", "gemini-4-hydrogen"),
        ]
        self._tool_mgr = _FakeToolManager(
            [
                SimpleNamespace(name="web_search", handler_module_path="pkg.search"),
                SimpleNamespace(name="python_exec", handler_module_path="pkg.code"),
            ]
        )

    def get_all_providers(self):
        return list(self._providers)

    def get_llm_tool_manager(self):
        return self._tool_mgr

    def register_web_api(self, route, view_handler, methods, desc=""):
        for idx, api in enumerate(self.registered_web_apis):
            if api[0] == route and methods == api[2]:
                self.registered_web_apis[idx] = (route, view_handler, methods, desc)
                return
        self.registered_web_apis.append((route, view_handler, methods, desc))


class _FakeBreaker:
    def is_open(self):
        return False


class _FakeRouter:
    def __init__(self):
        self.breaker = _FakeBreaker()
        self.closed = False

    async def close(self):
        self.closed = True


class _FakePlugin:
    def __init__(self, config=None):
        self.context = _FakeContext()
        self.config = dict(config or {})
        self.saved_configs = []
        self._cfg = router_core.parse_config(self.config)
        self._router = _FakeRouter()
        self._cache_tracker = router_core.SessionCacheTracker()

    async def apply_live_config(self, new_config):
        self.config.update(new_config)
        self.saved_configs.append(dict(new_config))
        old_router = self._router
        self._cfg = router_core.parse_config(self.config)
        self._router = _FakeRouter()
        await old_router.close()

    def get_runtime_status(self):
        return {
            "backend": self._cfg.decision_backend,
            "agent_count": len(self._cfg.agents),
            "breaker_open": self._router.breaker.is_open(),
            "cache_sessions": self._cache_tracker.session_count,
        }


class TestConfigNormalizationAndSchema(unittest.TestCase):
    def test_import_router_core_keeps_astrbot_unimported_check_structure(self) -> None:
        # Ensure router_core.profiles and router_core.web_panel declare no top-level astrbot imports
        profiles_src = (REPO_ROOT / "router_core" / "profiles.py").read_text(encoding="utf-8")
        panel_src = (REPO_ROOT / "router_core" / "web_panel.py").read_text(encoding="utf-8")
        self.assertNotIn("import astrbot", profiles_src)
        self.assertIn("def resolve_plugin_data_dir", panel_src)
        # Ensure panel_src has no top-level import astrbot before first def
        header = panel_src.split("\ndef ", 1)[0]
        self.assertNotIn("import astrbot", header)

    def test_normalize_config_emits_valid_astrbot_template_keys(self) -> None:
        from astrbot.core.star.star_manager import PluginManager
        from astrbot.dashboard.services.config_service import validate_config

        schema = PluginManager._load_plugin_config_schema(str(REPO_ROOT / "_conf_schema.json"))
        raw = {
            "decision_backend": "gemini",
            "gemini_api_key": "AIza-secret",
            "min_confidence": 0.4,
            "provider_cache_ttl": [{"provider_id": "deepseek", "ttl_sec": 14400}],
            "agents": [
                {
                    "name": "normal",
                    "desc": "日常对话",
                    "provider_id": "hydrogen-low",
                    "persona_id": "牧奈-全局核心",
                    "replace_global_persona": False,
                    "fallback_provider_ids": ["hydrogen-high"],
                    "tools": ["*"],
                    "tool_filter_mode": "whitelist",
                }
            ],
        }
        normalized = normalize_config_dict(raw, include_secrets=True, strict_agents=True)
        self.assertEqual(normalized["agents"][0]["__template_key"], "agent")
        self.assertEqual(normalized["provider_cache_ttl"][0]["__template_key"], "provider_ttl")

        errors, _ = validate_config(normalized, schema, is_core=False)
        self.assertEqual(errors, [])

    def test_normalize_config_strict_rejects_empty_or_duplicate_agent_names(self) -> None:
        with self.assertRaises(ValueError):
            normalize_config_dict({"agents": [{"name": "", "desc": "x"}]}, strict_agents=True)
        with self.assertRaises(ValueError):
            normalize_config_dict(
                {"agents": [{"name": "coder"}, {"name": "coder"}]},
                strict_agents=True,
            )

    def test_normalize_config_secret_handling(self) -> None:
        stripped = normalize_config_dict(
            {"typesafe_api_key": "jev-123", "gemini_api_key": "gem-456"},
            include_secrets=False,
        )
        self.assertEqual(stripped["typesafe_api_key"], "")
        self.assertEqual(stripped["gemini_api_key"], "")

        preserved = normalize_config_dict(
            {"decision_backend": "gemini", "gemini_api_key": ""},
            include_secrets=True,
            fallback_secrets={"typesafe_api_key": "jev-live", "gemini_api_key": "gem-live"},
        )
        self.assertEqual(preserved["typesafe_api_key"], "jev-live")
        self.assertEqual(preserved["gemini_api_key"], "gem-live")


class TestProfileStore(unittest.TestCase):
    def test_crud_persistence_and_export_import(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "profiles.json"
            store = ProfileStore(path)

            active_id, items = store.list_profiles()
            self.assertIsNone(active_id)
            self.assertEqual(items, [])

            saved = store.save_profile(
                name="日常牧奈",
                description="私聊 5 路方案",
                config={
                    "decision_backend": "gemini",
                    "gemini_api_key": "AIza-keep-private",
                    "min_confidence": 0.45,
                    "agents": [{"name": "normal", "desc": "闲聊"}],
                },
                include_secrets=False,
                set_active=True,
            )
            self.assertEqual(saved["config"]["gemini_api_key"], "")
            self.assertEqual(saved["name"], "日常牧奈")

            # Reload from disk cleanly
            reloaded = ProfileStore(path)
            r_active, r_items = reloaded.list_profiles()
            self.assertEqual(r_active, saved["id"])
            self.assertEqual(len(r_items), 1)
            self.assertEqual(r_items[0]["decision_backend"], "gemini")

            # Rename & duplicate
            reloaded.rename_profile(saved["id"], name="牧奈 V2", description="更新备注")
            dup = reloaded.duplicate_profile(saved["id"])
            self.assertEqual(dup["name"], "牧奈 V2 副本")

            # Export defaults to stripping secrets
            export_safe = reloaded.build_export_payload(
                saved["id"],
                {"gemini_api_key": "AIza-live"},
                include_secrets=False,
            )
            self.assertEqual(export_safe["format"], PROFILE_EXPORT_FORMAT)
            self.assertEqual(export_safe["config"]["gemini_api_key"], "")

            # Import envelope & raw config dict
            imp1 = reloaded.import_profile(export_safe, name_override="导入版")
            self.assertEqual(imp1["name"], "导入版")
            imp2 = reloaded.import_profile(
                {"decision_backend": "jev", "agents": [{"name": "coder", "desc": "写代码"}]}
            )
            self.assertEqual(imp2["config"]["decision_backend"], "jev")

            # Delete active resets active_profile_id
            self.assertTrue(reloaded.delete_profile(saved["id"]))
            active_after_del, _ = reloaded.list_profiles()
            self.assertIsNone(active_after_del)


class TestPanelControllerAndPluginWiring(unittest.IsolatedAsyncioTestCase):
    async def test_controller_end_to_end_lifecycle(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            plugin = _FakePlugin(
                {
                    "decision_backend": "gemini",
                    "gemini_api_key": "AIza-live-secret",
                    "min_confidence": 0.45,
                    "agents": [{"name": "normal", "desc": "默认"}],
                }
            )
            ctrl = PanelController(plugin, storage_path=Path(tmp) / "profiles.json")
            self.assertTrue(ctrl.register_routes())
            registered_paths = {entry[0] for entry in plugin.context.registered_web_apis}
            self.assertIn(f"{WEB_API_PREFIX}/state", registered_paths)
            self.assertIn(f"{WEB_API_PREFIX}/config/save", registered_paths)
            self.assertIn(f"{WEB_API_PREFIX}/profiles/apply", registered_paths)

            # 1. State exposes options and normalized config
            state = await ctrl.handle_state()
            self.assertEqual(len(state["options"]["providers"]), 2)
            self.assertEqual(len(state["options"]["personas"]), 2)
            self.assertGreaterEqual(len(state["options"]["tools"]), 3)
            self.assertFalse(state["dirty"])

            # 2. Save profile A (without secrets)
            save_a = await ctrl.handle_profiles_save(
                {
                    "name": "轻聊模式",
                    "description": "4 路",
                    "include_secrets": False,
                    "apply_now": True,
                    "config": {
                        **state["config"],
                        "min_confidence": 0.4,
                        "agents": [
                            {"name": "normal", "desc": "日常", "provider_id": "hydrogen-low"},
                            {"name": "study_code", "desc": "代码", "provider_id": "hydrogen-high"},
                        ],
                    },
                }
            )
            prof_a_id = save_a["profile"]["id"]
            self.assertEqual(save_a["state"]["active_profile_id"], prof_a_id)
            self.assertFalse(save_a["state"]["dirty"])
            # Live API key preserved even though profile stripped secrets
            self.assertEqual(plugin.config["gemini_api_key"], "AIza-live-secret")

            # 3. Save profile B
            save_b = await ctrl.handle_profiles_save(
                {
                    "name": "Jev 极速模式",
                    "include_secrets": False,
                    "apply_now": True,
                    "config": {
                        "decision_backend": "jev",
                        "typesafe_api_key": "",
                        "agents": [{"name": "coder", "desc": "写代码"}],
                    },
                }
            )
            prof_b_id = save_b["profile"]["id"]
            self.assertEqual(plugin._cfg.decision_backend, "jev")

            # 4. Edit live config directly -> marks dirty relative to active profile B
            edited_state = await ctrl.handle_config_save(
                {
                    "config": {
                        **save_b["state"]["config"],
                        "min_confidence": 0.65,
                    },
                    "sync_active_profile": False,
                }
            )
            self.assertTrue(edited_state["dirty"])

            # 5. Apply profile A back -> hot reloads & clears dirty & preserves live secrets
            old_router = plugin._router
            applied_a = await ctrl.handle_profiles_apply({"id": prof_a_id})
            self.assertTrue(old_router.closed)
            self.assertEqual(plugin._cfg.decision_backend, "gemini")
            self.assertEqual(len(plugin._cfg.agents), 2)
            self.assertEqual(plugin.config["gemini_api_key"], "AIza-live-secret")
            self.assertEqual(applied_a["active_profile_id"], prof_a_id)
            self.assertFalse(applied_a["dirty"])

            # 6. Export, duplicate, rename, import, delete
            exported = await ctrl.handle_profiles_export(prof_a_id, include_secrets=False)
            self.assertEqual(exported["config"]["gemini_api_key"], "")

            dup = await ctrl.handle_profiles_duplicate({"id": prof_a_id})
            self.assertIn("副本", dup["profile"]["name"])

            renamed = await ctrl.handle_profiles_rename(
                {"id": prof_b_id, "name": "Jev 方案改", "description": "desc"}
            )
            self.assertTrue(any(p["name"] == "Jev 方案改" for p in renamed["profiles"]))

            imported = await ctrl.handle_profiles_import(
                {"payload": exported, "name": "外部导入", "apply_now": False}
            )
            self.assertEqual(imported["profile"]["name"], "外部导入")

            deleted = await ctrl.handle_profiles_delete({"id": prof_b_id})
            self.assertFalse(any(p["id"] == prof_b_id for p in deleted["profiles"]))

            ctrl.unregister_routes()
            self.assertEqual(plugin.context.registered_web_apis, [])

    def test_native_astrbot_view_discovery_and_constraints(self) -> None:
        from astrbot.core.star.star import StarMetadata
        from astrbot.core.star.star_manager import PluginManager
        from astrbot.dashboard.services.plugin_page_service import PluginPageService

        i18n = PluginManager._load_plugin_i18n(str(REPO_ROOT))
        self.assertEqual(i18n["zh-CN"]["views"]["console"]["title"], "配置面板")
        self.assertEqual(i18n["en-US"]["views"]["console"]["title"], "Config Panel")

        # Verify PluginPageService discovers views/console/index.html cleanly
        fake_pm = SimpleNamespace(
            reserved_plugin_path=str(REPO_ROOT.parent),
            plugin_store_path=str(REPO_ROOT.parent),
        )
        svc = PluginPageService(fake_pm, config={})
        star_md = StarMetadata(
            name="astrbot_plugin_snippet_router",
            author="maolbsMd",
            desc="test",
            version="1.1.0",
            root_dir_name=REPO_ROOT.name,
            reserved=False,
        )
        pages = asyncio.run(svc.discover_plugin_pages(star_md))
        self.assertEqual([p.name for p in pages], ["console"])

        html = (REPO_ROOT / "views" / "console" / "index.html").read_text(encoding="utf-8")
        processed = svc.process_plugin_page_html(
            html,
            theme="dark",
            extra_query_params={"asset_token": "tok", "theme": "dark"},
        )
        self.assertIn('data-theme="dark"', processed)
        self.assertIn("bridge-sdk.js?asset_token=tok&theme=dark", processed)

        # Verify iframe sandbox compliance and main.py line-count constraint
        app_js = (REPO_ROOT / "views" / "console" / "app.js").read_text(encoding="utf-8")
        for forbidden in ("window.alert(", "window.confirm(", "window.prompt(", " alert(", " confirm(", " prompt(", "localStorage"):
            self.assertNotIn(forbidden, app_js)

        main_lines = (REPO_ROOT / "main.py").read_text(encoding="utf-8").splitlines()
        self.assertLess(len(main_lines), 250)


if __name__ == "__main__":
    unittest.main()
