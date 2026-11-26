"""Unit and local aiohttp.web server tests for decision backends (F9) & M2 exports."""

from __future__ import annotations

import asyncio
import json
import math
import subprocess
import sys
import unittest
from pathlib import Path
from typing import Any

from aiohttp import web

if __package__ is None:
    _repo_root = Path(__file__).resolve().parent.parent
    if str(_repo_root) not in sys.path:
        sys.path.insert(0, str(_repo_root))

import tests  # noqa: F401, E402

import router_core  # noqa: E402
from router_core import (  # noqa: E402
    CircuitBreaker,
    DecisionBackend,
    DecisionRouter,
    GeminiBackend,
    JevBackend,
    MAX_GEMINI_OPTIONS,
    MAX_RESPONSE_BYTES,
    MediaBlock,
    normalize_confidence,
    parse_config,
    sanitize_gemini_option_key,
)


class _FakeClock:
    def __init__(self, initial: float = 0.0) -> None:
        self.now = initial

    def __call__(self) -> float:
        return self.now

    def advance(self, delta: float) -> None:
        self.now += delta


class _ListLogger:
    def __init__(self) -> None:
        self.warnings: list[str] = []
        self.debugs: list[str] = []

    def warning(self, msg: str, *args: Any) -> None:
        self.warnings.append(msg % args if args else msg)

    def debug(self, msg: str, *args: Any) -> None:
        self.debugs.append(msg % args if args else msg)


class TestExportsAndPureHelpers(unittest.TestCase):
    def test_router_core_exports_and_no_astrbot_import(self) -> None:
        expected = {
            "addressed_to_bot",
            "has_routable_media",
            "should_route",
            "collect_media",
            "build_state_text",
            "DecisionBackend",
            "DecisionRouter",
            "GeminiBackend",
            "JevBackend",
            "normalize_confidence",
            "sanitize_gemini_option_key",
        }
        for sym in expected:
            self.assertTrue(hasattr(router_core, sym), msg=f"missing export {sym}")
            self.assertIn(sym, router_core.__all__)

        # Subprocess check without setting ASTRBOT_ROOT confirms router_core never imports astrbot
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys, router_core; assert 'astrbot' not in sys.modules",
            ],
            cwd=str(tests.REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)

    def test_protocol_conformance(self) -> None:
        cfg = parse_config({})
        self.assertIsInstance(JevBackend(cfg), DecisionBackend)
        self.assertIsInstance(GeminiBackend(cfg), DecisionBackend)
        self.assertIsInstance(DecisionRouter(cfg), DecisionBackend)

    def test_normalize_confidence_edge_cases(self) -> None:
        self.assertAlmostEqual(normalize_confidence(0.0), 0.0)
        self.assertAlmostEqual(normalize_confidence(0.75), 0.75)
        self.assertAlmostEqual(normalize_confidence(1.0), 1.0)
        self.assertAlmostEqual(normalize_confidence(85), 0.85)
        self.assertAlmostEqual(normalize_confidence("92.5"), 0.925)
        self.assertAlmostEqual(normalize_confidence("0.6"), 0.6)

        for bad in (None, True, False, "bad", "", math.nan, math.inf, -math.inf, -0.1, 100.1):
            self.assertEqual(normalize_confidence(bad), 0.0, msg=repr(bad))

    def test_sanitize_gemini_option_key_and_collision_avoidance(self) -> None:
        self.assertEqual(sanitize_gemini_option_key("coder-1_a", 0, set()), "coder-1_a")
        self.assertEqual(sanitize_gemini_option_key("中文代理", 2, set()), "a2")
        self.assertEqual(sanitize_gemini_option_key("x" * 65, 3, set()), "a3")

        # Collision: agent[0] literally named "a1", agent[1] is non-ASCII "中文"
        used = {"a1"}
        key1 = sanitize_gemini_option_key("中文", 1, used)
        self.assertEqual(key1, "a1_1")
        used.add(key1)
        key2 = sanitize_gemini_option_key("a1", 1, used)
        self.assertEqual(key2, "a1_2")


class TestBackendsWithLocalServer(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.handler = self._default_handler
        self.app = web.Application()
        self.app.router.add_post("/v1/systemone", self._dispatch)
        self.app.router.add_post("/v1beta/decisions", self._dispatch)
        self.runner = web.AppRunner(self.app)
        await self.runner.setup()
        self.site = web.TCPSite(self.runner, "127.0.0.1", 0)
        await self.site.start()
        self.port = self.site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
        self.base_url = f"http://127.0.0.1:{self.port}"

    async def asyncTearDown(self) -> None:
        await self.runner.cleanup()

    async def _default_handler(self, request: web.Request, body: dict[str, Any]) -> web.StreamResponse:
        return web.json_response({"answers": {"agent": {"choice": "coder", "confidence": 0.9}}})

    async def _dispatch(self, request: web.Request) -> web.StreamResponse:
        raw_body = await request.read()
        parsed = json.loads(raw_body) if raw_body else {}
        self.requests.append(
            {
                "path": request.path,
                "query": dict(request.query),
                "headers": dict(request.headers),
                "body": parsed,
            }
        )
        return await self.handler(request, parsed)

    async def test_jev_single_agent_chunked_and_dict_parsing_variants(self) -> None:
        async def chunked_handler(request: web.Request, body: dict[str, Any]) -> web.StreamResponse:
            resp = web.StreamResponse(status=200, headers={"Content-Type": "application/json"})
            await resp.prepare(request)
            payload = json.dumps({"answers": {"agent": {"value": "coder", "score": 88}}}).encode()
            # Split across multiple small chunks to prove iter_chunked does not truncate at 1st chunk
            for i in range(0, len(payload), 5):
                await resp.write(payload[i : i + 5])
                await asyncio.sleep(0)
            await resp.write_eof()
            return resp

        self.handler = chunked_handler
        cfg = parse_config(
            {
                "decision_backend": "jev",
                "typesafe_api_key": "jev-secret-123",
                "api_url": f"{self.base_url}/v1",
                "agents": [{"name": "coder", "desc": "Coding tasks"}],
            }
        )
        router = DecisionRouter(cfg)
        try:
            choice, conf = await router.decide("fix bug")
        finally:
            await router.close()

        self.assertEqual(choice, "coder")
        self.assertAlmostEqual(conf, 0.88)
        self.assertEqual(len(self.requests), 1)
        self.assertEqual(self.requests[0]["headers"]["Authorization"], "Bearer jev-secret-123")
        self.assertEqual(self.requests[0]["body"]["questions"]["agent"]["criteria"], {"coder": "Coding tasks"})

        # String answer -> confidence 1.0
        async def str_handler(request: web.Request, body: dict[str, Any]) -> web.Response:
            return web.json_response({"answers": {"agent": "coder"}})

        self.handler = str_handler
        router2 = DecisionRouter(cfg)
        try:
            self.assertEqual(await router2.decide("fix"), ("coder", 1.0))
        finally:
            await router2.close()

        # Malformed confidence string in dict must yield 0.0 (not 1.0)
        async def bad_conf_handler(request: web.Request, body: dict[str, Any]) -> web.Response:
            return web.json_response({"answers": {"agent": {"choice": "coder", "confidence": "bad"}}})

        self.handler = bad_conf_handler
        router3 = DecisionRouter(cfg)
        try:
            self.assertEqual(await router3.decide("fix"), ("coder", 0.0))
        finally:
            await router3.close()

        # Absent confidence / None -> defaults to 1.0
        async def none_conf_handler(request: web.Request, body: dict[str, Any]) -> web.Response:
            return web.json_response({"answers": {"agent": {"choice": "coder", "confidence": None}}})

        self.handler = none_conf_handler
        router4 = DecisionRouter(cfg)
        try:
            self.assertEqual(await router4.decide("fix"), ("coder", 1.0))
        finally:
            await router4.close()

    async def test_gemini_protocol_less_than_two_skip_cap_255_and_block_reason(self) -> None:
        # < 2 agents -> skips HTTP without tripping breaker
        cfg_one = parse_config(
            {
                "decision_backend": "gemini",
                "gemini_api_key": "gem-key-xyz",
                "gemini_api_url": f"{self.base_url}/v1beta",
                "agents": [{"name": "only_one", "desc": "single"}],
            }
        )
        router_one = DecisionRouter(cfg_one)
        try:
            self.assertEqual(await router_one.decide("hi"), ("", 0.0))
        finally:
            await router_one.close()
        self.assertEqual(len(self.requests), 0)
        self.assertEqual(router_one.circuit_breaker.fail_count, 0)

        # >255 agents capped to 255, collision-safe key mapping, block_reason clean miss
        many_agents = [{"name": "a1", "desc": "first"}]
        many_agents.append({"name": "中文代理", "desc": "second"})
        for idx in range(2, MAX_GEMINI_OPTIONS + 10):
            many_agents.append({"name": f"agent_{idx}", "desc": f"d{idx}"})

        async def gemini_handler(request: web.Request, body: dict[str, Any]) -> web.Response:
            return web.json_response(
                {"answers": {"agent": {"choice": "a1_1", "probability": 0.82}}}
            )

        self.handler = gemini_handler
        cfg_many = parse_config(
            {
                "decision_backend": "gemini",
                "gemini_api_key": "gem-key-xyz",
                "gemini_model": "models/gemini-decision-1",
                "gemini_api_url": f"{self.base_url}/v1beta",
                "agents": many_agents,
            }
        )
        router_many = DecisionRouter(cfg_many)
        try:
            choice, conf = await router_many.decide("你好")
            self.assertEqual(choice, "中文代理")
            self.assertAlmostEqual(conf, 0.82)
            req_info = self.requests[-1]
            self.assertEqual(req_info["headers"]["x-goog-api-key"], "gem-key-xyz")
            self.assertEqual(req_info["body"]["model"], "gemini-decision-1")
            criteria = req_info["body"]["questions"]["agent"]["criteria"]
            self.assertEqual(len(criteria), MAX_GEMINI_OPTIONS)
            self.assertIn("a1", criteria)
            self.assertIn("a1_1", criteria)

            # block_reason -> clean miss, breaker stays closed with fail_count=0
            async def blocked_handler(request: web.Request, body: dict[str, Any]) -> web.Response:
                return web.json_response({"prompt_feedback": {"block_reason": "SAFETY"}})

            self.handler = blocked_handler
            router_many.circuit_breaker.record_failure()  # fail_count=1
            res = await router_many.decide("blocked")
            self.assertEqual(res, ("", 0.0))
            self.assertEqual(router_many.circuit_breaker.fail_count, 0)
        finally:
            await router_many.close()

    async def test_gemini_multimodal_400_text_only_retry_and_no_retry_without_media(self) -> None:
        call_inputs: list[Any] = []

        async def retry_handler(request: web.Request, body: dict[str, Any]) -> web.Response:
            call_inputs.append(body["input"])
            if isinstance(body["input"], list):
                return web.Response(status=400, text="unsupported media")
            return web.json_response({"answers": {"agent": {"choice": "vision", "confidence": 0.91}}})

        self.handler = retry_handler
        cfg = parse_config(
            {
                "decision_backend": "gemini",
                "gemini_api_key": "gem-key-mm",
                "gemini_api_url": f"{self.base_url}/v1beta",
                "agents": [
                    {"name": "vision", "desc": "image tasks"},
                    {"name": "chat", "desc": "chat tasks"},
                ],
            }
        )
        media = [
            MediaBlock("image/png", "YWJj", 3),
            MediaBlock("audio/wav", "ZGVm", 3),
        ]
        router = DecisionRouter(cfg)
        try:
            choice, conf = await router.decide("describe", media=media)
            self.assertEqual(choice, "vision")
            self.assertAlmostEqual(conf, 0.91)
            self.assertEqual(len(call_inputs), 2)
            self.assertIsInstance(call_inputs[0], list)
            self.assertEqual(call_inputs[0][0], {"type": "text", "text": "describe"})
            self.assertEqual(call_inputs[0][1]["type"], "image")
            self.assertEqual(call_inputs[0][2]["type"], "audio")
            self.assertEqual(call_inputs[1], "describe")
            self.assertEqual(router.circuit_breaker.fail_count, 0)

            # Without media, 400 must NOT retry and trips failure count
            call_inputs.clear()

            async def always_400(request: web.Request, body: dict[str, Any]) -> web.Response:
                call_inputs.append(body["input"])
                return web.Response(status=400, text="bad request")

            self.handler = always_400
            self.assertEqual(await router.decide("text only", media=()), ("", 0.0))
            self.assertEqual(len(call_inputs), 1)
            self.assertEqual(router.circuit_breaker.fail_count, 1)
        finally:
            await router.close()

    async def test_bounded_read_64k_and_secret_redaction_and_breaker(self) -> None:
        secret = "SUPER_SECRET_TOKEN_999"
        log = _ListLogger()

        # 128 KiB 401 echoing secret + query key in URL
        async def giant_401(request: web.Request, body: dict[str, Any]) -> web.Response:
            return web.Response(status=401, text=f"bad key {secret} " + ("Z" * (128 * 1024)))

        self.handler = giant_401
        clock = _FakeClock(10.0)
        breaker = CircuitBreaker(threshold=3, cooldown_sec=60.0, clock=clock)
        cfg = parse_config(
            {
                "decision_backend": "jev",
                "typesafe_api_key": secret,
                "api_url": f"{self.base_url}/v1/systemone?key={secret}",
                "agents": [{"name": "coder", "desc": "code"}],
            }
        )
        router = DecisionRouter(cfg, circuit_breaker=breaker, logger=log)
        try:
            # 3 failures trip the circuit breaker
            for _ in range(3):
                self.assertEqual(await router.decide("hi"), ("", 0.0))
            self.assertTrue(breaker.is_open())

            # While open, no HTTP call is made
            before_count = len(self.requests)
            self.assertEqual(await router.decide("hi"), ("", 0.0))
            self.assertEqual(len(self.requests), before_count)

            # Secret must never appear in logged warnings
            joined_logs = "\n".join(log.warnings)
            self.assertNotIn(secret, joined_logs)
            self.assertIn("***", joined_logs)

            # Advance clock past cooldown; >64 KiB 200 triggers failure without OOM
            clock.advance(60.0)
            self.assertFalse(breaker.is_open())

            async def giant_200(request: web.Request, body: dict[str, Any]) -> web.Response:
                return web.Response(
                    status=200,
                    text='{"answers": {"agent": "coder"}, "pad": "' + ("A" * (MAX_RESPONSE_BYTES + 2048)) + '"}',
                )

            self.handler = giant_200
            self.assertEqual(await router.decide("hi"), ("", 0.0))
            self.assertEqual(breaker.fail_count, 1)

            # Valid JSON 200 resets breaker fail_count
            async def ok_200(request: web.Request, body: dict[str, Any]) -> web.Response:
                return web.json_response({"answers": {"agent": "coder"}})

            self.handler = ok_200
            self.assertEqual(await router.decide("hi"), ("coder", 1.0))
            self.assertEqual(breaker.fail_count, 0)
        finally:
            await router.close()

    async def test_max_concurrency_semaphore_and_empty_key_noop(self) -> None:
        in_flight = 0
        peak = 0

        async def slow_handler(request: web.Request, body: dict[str, Any]) -> web.Response:
            nonlocal in_flight, peak
            in_flight += 1
            peak = max(peak, in_flight)
            await asyncio.sleep(0.05)
            in_flight -= 1
            return web.json_response({"answers": {"agent": "coder"}})

        self.handler = slow_handler
        cfg = parse_config(
            {
                "decision_backend": "jev",
                "typesafe_api_key": "k",
                "api_url": f"{self.base_url}/v1",
                "max_concurrency": 2,
                "agents": [{"name": "coder", "desc": "code"}],
            }
        )
        router = DecisionRouter(cfg)
        try:
            results = await asyncio.gather(*(router.decide(f"q{i}") for i in range(6)))
        finally:
            await router.close()

        self.assertEqual(results, [("coder", 1.0)] * 6)
        self.assertLessEqual(peak, 2)

        # Empty API key returns ("", 0.0) with zero HTTP calls
        cfg_no_key = parse_config(
            {
                "decision_backend": "jev",
                "typesafe_api_key": "",
                "api_url": f"{self.base_url}/v1",
                "agents": [{"name": "coder", "desc": "code"}],
            }
        )
        router_no_key = DecisionRouter(cfg_no_key)
        try:
            self.assertEqual(await router_no_key.decide("q"), ("", 0.0))
        finally:
            await router_no_key.close()
        self.assertEqual(len(self.requests), 6)


class TestEventLoopRecreation(unittest.TestCase):
    def test_exception_message_secret_redaction(self) -> None:
        secret = "SECRET_EXC_KEY_777"
        log = _ListLogger()
        cfg = parse_config(
            {
                "decision_backend": "jev",
                "typesafe_api_key": secret,
                "api_url": f"http://127.0.0.1:1/v1/systemone?api_key={secret}",
                "jev_timeout": 0.5,
                "agents": [{"name": "coder", "desc": "code"}],
            }
        )
        router = DecisionRouter(cfg, logger=log)

        async def _run() -> tuple[str, float]:
            try:
                return await router.decide("hello")
            finally:
                await router.close()

        self.assertEqual(asyncio.run(_run()), ("", 0.0))
        self.assertGreater(len(log.warnings), 0)
        joined = "\n".join(log.warnings)
        self.assertNotIn(secret, joined)
        self.assertIn("***", joined)

    def test_decision_router_across_two_asyncio_run_loops(self) -> None:
        import threading

        ready = threading.Event()
        stop_holder: dict[str, Any] = {}

        def _server_thread() -> None:
            async def _serve() -> None:
                app = web.Application()

                async def ok(request: web.Request) -> web.Response:
                    return web.json_response({"answers": {"agent": "coder"}})

                app.router.add_post("/v1/systemone", ok)
                runner = web.AppRunner(app)
                await runner.setup()
                site = web.TCPSite(runner, "127.0.0.1", 0)
                await site.start()
                port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
                stop_event = asyncio.Event()
                stop_holder["loop"] = asyncio.get_running_loop()
                stop_holder["stop"] = stop_event
                stop_holder["port"] = port
                ready.set()
                await stop_event.wait()
                await runner.cleanup()

            asyncio.run(_serve())

        t = threading.Thread(target=_server_thread, daemon=True)
        t.start()
        self.assertTrue(ready.wait(timeout=5.0))
        try:
            cfg = parse_config(
                {
                    "decision_backend": "jev",
                    "typesafe_api_key": "loop-key",
                    "api_url": f"http://127.0.0.1:{stop_holder['port']}/v1",
                    "agents": [{"name": "coder", "desc": "code"}],
                }
            )
            router = DecisionRouter(cfg)

            res1 = asyncio.run(router.decide("loop 1"))
            session1 = router._session
            self.assertEqual(res1, ("coder", 1.0))
            self.assertIsNotNone(session1)

            # Second loop recreates session safely and closes old session
            res2 = asyncio.run(router.decide("loop 2"))
            session2 = router._session
            self.assertEqual(res2, ("coder", 1.0))
            self.assertIsNotNone(session2)
            self.assertIsNot(session1, session2)
            self.assertTrue(session1.closed)  # type: ignore[union-attr]

            asyncio.run(router.close())
            self.assertIsNone(router._session)
            self.assertTrue(session2.closed)  # type: ignore[union-attr]
        finally:
            stop_holder["loop"].call_soon_threadsafe(stop_holder["stop"].set)
            t.join(timeout=5.0)


if __name__ == "__main__":
    unittest.main()
