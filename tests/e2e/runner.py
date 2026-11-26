"""CLI verification and execution runner for opaque-box E2E tests."""

from __future__ import annotations

import argparse
import ast
import asyncio
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest

E2E_DIR: Path = Path(__file__).resolve().parent
PLUGIN_ROOT: Path = E2E_DIR.parents[1]
if str(PLUGIN_ROOT) not in sys.path:
    sys.path.insert(0, str(PLUGIN_ROOT))

from tests.e2e import ensure_isolated_astrbot_root  # noqa: E402

ensure_isolated_astrbot_root()

TIER_FILES: dict[str, str] = {
    "1": "test_e2e_tier1_features.py",
    "2": "test_e2e_tier2_boundaries.py",
    "3": "test_e2e_tier3_pairwise.py",
    "4": "test_e2e_tier4_workloads.py",
}


def _iter_e2e_py_files() -> list[Path]:
    return sorted(
        p
        for p in E2E_DIR.rglob("*.py")
        if p.is_file() and "__pycache__" not in p.parts
    )


def _check_syntax() -> list[str]:
    errors: list[str] = []
    for path in _iter_e2e_py_files():
        try:
            src = path.read_text(encoding="utf-8")
            tree = ast.parse(src, filename=str(path))
            compile(tree, str(path), "exec")
        except Exception as exc:
            errors.append(f"{path.name}: {exc}")
    return errors


def _is_forbidden_module_name(name: str | None) -> bool:
    if not name:
        return False
    return name == "router_core" or name.startswith("router_core.")


def _check_zero_router_core_imports() -> list[str]:
    violations: list[str] = []
    for path in _iter_e2e_py_files():
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(path))
        for node in ast.walk(tree):
            rel_path = path.relative_to(E2E_DIR)
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if _is_forbidden_module_name(alias.name):
                        violations.append(
                            f"{rel_path}:{node.lineno}: import {alias.name}"
                        )
            elif isinstance(node, ast.ImportFrom):
                if _is_forbidden_module_name(node.module):
                    violations.append(
                        f"{rel_path}:{node.lineno}: from {node.module} import ..."
                    )
                elif node.level and node.level >= 2 and node.module == "router_core":
                    violations.append(
                        f"{rel_path}:{node.lineno}: relative import of router_core"
                    )
                elif node.level and node.level >= 3:
                    for alias in node.names:
                        if _is_forbidden_module_name(alias.name):
                            violations.append(
                                f"{rel_path}:{node.lineno}: relative import {alias.name}"
                            )
            elif isinstance(node, ast.Call):
                func = node.func
                is_dynamic = False
                if isinstance(func, ast.Name) and func.id in ("__import__", "import_module"):
                    is_dynamic = True
                elif isinstance(func, ast.Attribute) and func.attr in (
                    "__import__",
                    "import_module",
                ):
                    is_dynamic = True
                if is_dynamic:
                    target_nodes: list[ast.expr] = []
                    if node.args:
                        target_nodes.append(node.args[0])
                    for kw in node.keywords:
                        if kw.arg == "name":
                            target_nodes.append(kw.value)
                    for target in target_nodes:
                        if isinstance(target, ast.Constant) and isinstance(target.value, str):
                            if _is_forbidden_module_name(target.value):
                                rel_path = path.relative_to(E2E_DIR)
                                violations.append(
                                    f"{rel_path}:{node.lineno}: dynamic import {target.value!r}"
                                )
    return violations


def _snapshot_astrbot_data(data_dir: Path) -> dict[str, float]:
    snapshot: dict[str, float] = {}
    if not data_dir.exists():
        return snapshot
    plugin_resolved = PLUGIN_ROOT.resolve()
    for root, dirs, files in os.walk(data_dir):
        root_path = Path(root).resolve()
        # Exclude the plugin directory itself from the AstrBot data check.
        if root_path == plugin_resolved or plugin_resolved in root_path.parents:
            dirs[:] = []
            continue
        for d in list(dirs):
            child = (root_path / d).resolve()
            if child == plugin_resolved:
                dirs.remove(d)
                continue
            snapshot[str(child)] = child.stat().st_mtime
        for f in files:
            fpath = (root_path / f).resolve()
            snapshot[str(fpath)] = fpath.stat().st_mtime
    return snapshot


def _check_astrbot_root_isolation() -> list[str]:
    errors: list[str] = []
    data_dir = PLUGIN_ROOT.parent.parent  # e.g. D:\file\AstrBot\data
    before = _snapshot_astrbot_data(data_dir)

    child_env = dict(os.environ)
    child_env.pop("ASTRBOT_ROOT", None)

    probe_code = (
        "import os, sys, tempfile; "
        f"sys.path.insert(0, {str(PLUGIN_ROOT)!r}); "
        "import tests.e2e; "
        "import tests.e2e.harness; "
        "from astrbot.api.star import Context; "
        "root = os.environ.get('ASTRBOT_ROOT', ''); "
        "print('ISOLATED_ASTRBOT_ROOT=' + root)"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe_code],
        env=child_env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    if proc.returncode != 0:
        errors.append(
            f"Subprocess isolation check failed (rc={proc.returncode}): "
            f"{proc.stderr.strip() or proc.stdout.strip()}"
        )
        return errors

    isolated_root = ""
    for line in proc.stdout.splitlines():
        if line.startswith("ISOLATED_ASTRBOT_ROOT="):
            isolated_root = line.split("=", 1)[1].strip()
            break
    if not isolated_root:
        errors.append("Subprocess did not report ISOLATED_ASTRBOT_ROOT")
        return errors

    iso_path = Path(isolated_root).resolve()
    tmp_root = Path(tempfile.gettempdir()).resolve()
    try:
        iso_path.relative_to(tmp_root)
    except ValueError:
        errors.append(
            f"ISOLATED_ASTRBOT_ROOT ({iso_path}) is not inside temp dir ({tmp_root})"
        )

    if data_dir.exists():
        try:
            iso_path.relative_to(data_dir.resolve())
            errors.append(
                f"ISOLATED_ASTRBOT_ROOT ({iso_path}) is inside AstrBot data dir ({data_dir})"
            )
        except ValueError:
            pass

    if iso_path.exists():
        errors.append(
            f"Isolated ASTRBOT_ROOT temp dir was not cleaned up on subprocess exit: {iso_path}"
        )

    after = _snapshot_astrbot_data(data_dir)
    if before != after:
        added = sorted(set(after) - set(before))
        removed = sorted(set(before) - set(after))
        modified = sorted(
            k for k in set(before) & set(after) if before[k] != after[k]
        )
        errors.append(
            f"AstrBot data dir mutated outside plugin: added={added}, removed={removed}, modified={modified}"
        )

    return errors


def _iter_test_cases(suite: unittest.TestSuite) -> list[unittest.TestCase]:
    cases: list[unittest.TestCase] = []
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            cases.extend(_iter_test_cases(item))
        else:
            cases.append(item)
    return cases


def _check_tier1_discovery() -> tuple[list[str], dict[str, int], int]:
    errors: list[str] = []
    loader = unittest.TestLoader()
    suite = loader.discover(
        start_dir=str(E2E_DIR),
        pattern="test_e2e_tier1_features.py",
        top_level_dir=str(PLUGIN_ROOT),
    )
    if loader.errors:
        errors.extend(str(e) for e in loader.errors)
        return errors, {}, 0

    cases = _iter_test_cases(suite)
    counts: dict[str, int] = {f"F{idx:02d}": 0 for idx in range(1, 14)}
    for case in cases:
        cls_name = case.__class__.__name__
        if cls_name == "_FailedTest":
            errors.append(f"Discovery failure in test_e2e_tier1_features.py: {case.id()}")
            continue
        matched = False
        for idx in range(1, 14):
            tag = f"F{idx:02d}"
            if cls_name.startswith(f"Test{tag}"):
                counts[tag] += 1
                matched = True
                break
        if not matched:
            errors.append(
                f"Test case {case.id()} class {cls_name!r} does not start with TestF01..TestF13"
            )

    total = len(cases)
    if total < 65:
        errors.append(f"Expected >= 65 Tier 1 tests, found {total}")
    for tag, count in counts.items():
        if count < 5:
            errors.append(f"Feature {tag} has {count} tests (< 5 required)")
    return errors, counts, total


async def _run_mock_server_selftest() -> list[str]:
    import aiohttp
    from tests.e2e.harness import MockDecisionServer

    errors: list[str] = []
    srv = await MockDecisionServer().start()
    base_url = srv.base_url
    try:
        srv.set_default_jev("coder", 0.91)
        srv.set_default_gemini("vision_helper", 0.87)

        async with aiohttp.ClientSession() as session:
            async with session.post(
                srv.jev_url,
                json={"model": "jev-latest", "state": "write python"},
                headers={"Authorization": "Bearer secret-jev"},
            ) as resp:
                if resp.status != 200:
                    errors.append(f"Jev default returned {resp.status}")
                body = await resp.json()
                if body.get("answers", {}).get("agent", {}).get("choice") != "coder":
                    errors.append(f"Unexpected Jev JSON body: {body}")

            if not srv.jev_requests or srv.jev_requests[-1].header("Authorization") != "Bearer secret-jev":
                errors.append("Jev request capture missing expected Authorization header")

            async with session.post(
                srv.gemini_url,
                json={"model": "gemini-decision-1", "input": "describe image"},
                headers={"x-goog-api-key": "secret-gem"},
            ) as resp:
                if resp.status != 200:
                    errors.append(f"Gemini default returned {resp.status}")
                body = await resp.json()
                if body.get("answers", {}).get("agent", {}).get("choice") != "vision_helper":
                    errors.append(f"Unexpected Gemini JSON body: {body}")

            if not srv.gemini_requests or srv.gemini_requests[-1].header("x-goog-api-key") != "secret-gem":
                errors.append("Gemini request capture missing expected x-goog-api-key header")

            # Fault injection check
            srv.enqueue_response("/v1/systemone", status=500, json_body={"error": "boom"})
            srv.enqueue_response("/v1beta/decisions", status=400, json_body={"error": "bad media"})
            async with session.post(srv.jev_url, json={"state": "fail"}) as resp:
                if resp.status != 500:
                    errors.append(f"Expected injected 500, got {resp.status}")
            async with session.post(srv.gemini_url, json={"input": []}) as resp:
                if resp.status != 400:
                    errors.append(f"Expected injected 400, got {resp.status}")

            # Concurrency telemetry check
            srv.clear_requests()
            srv.enqueue_response("/v1/systemone", status=200, json_body={"ok": 1}, delay_sec=0.12)
            srv.enqueue_response("/v1/systemone", status=200, json_body={"ok": 2}, delay_sec=0.12)

            async def _post(payload: dict[str, int]) -> int:
                async with session.post(srv.jev_url, json=payload) as resp:
                    await resp.read()
                    return resp.status

            t0 = time.monotonic()
            statuses = await asyncio.gather(_post({"n": 1}), _post({"n": 2}))
            elapsed = time.monotonic() - t0
            if any(s != 200 for s in statuses):
                errors.append(f"Unexpected concurrent selftest statuses: {statuses}")
            if srv.max_observed_concurrent < 2:
                errors.append(
                    f"Expected max_observed_concurrent >= 2, got {srv.max_observed_concurrent}"
                )
            if elapsed < 0.09:
                errors.append(f"Expected delayed concurrent elapsed >= 0.09s, got {elapsed:.3f}s")
    finally:
        await srv.stop()

    # Verify clean shutdown rejects subsequent connections.
    async with aiohttp.ClientSession() as session:
        try:
            async with session.post(f"{base_url}/v1/systemone", json={}):
                errors.append("MockDecisionServer still accepted connections after stop()")
        except aiohttp.ClientConnectorError:
            pass
        except Exception as exc:
            errors.append(f"Unexpected error connecting to stopped server: {exc!r}")

    return errors


def run_verify_suite() -> int:
    print("=== E2E Suite Verification (--verify-suite) ===")

    syntax_errors = _check_syntax()
    if syntax_errors:
        print("[FAIL] 1. Syntax check:")
        for err in syntax_errors:
            print(f"  - {err}")
        return 1
    print("[PASS] 1. Syntax check passed for all tests/e2e/*.py")

    import_violations = _check_zero_router_core_imports()
    if import_violations:
        print("[FAIL] 2. Opaque-box AST import check:")
        for err in import_violations:
            print(f"  - {err}")
        return 1
    print("[PASS] 2. Opaque-box AST import check: zero internal router_core imports")

    iso_errors = _check_astrbot_root_isolation()
    if iso_errors:
        print("[FAIL] 3. ASTRBOT_ROOT subprocess isolation check:")
        for err in iso_errors:
            print(f"  - {err}")
        return 1
    print("[PASS] 3. ASTRBOT_ROOT subprocess isolation & cleanup verified")

    disc_errors, counts, total = _check_tier1_discovery()
    breakdown = ", ".join(f"{k}:{v}" for k, v in counts.items())
    print(f"       Tier 1 breakdown -> {breakdown} (Total: {total})")
    if disc_errors:
        print("[FAIL] 4. Tier 1 unittest discovery & count check:")
        for err in disc_errors:
            print(f"  - {err}")
        return 1
    print(f"[PASS] 4. Tier 1 unittest discovery verified ({total} tests across F01-F13)")

    srv_errors = asyncio.run(_run_mock_server_selftest())
    if srv_errors:
        print("[FAIL] 5. Live MockDecisionServer self-test:")
        for err in srv_errors:
            print(f"  - {err}")
        return 1
    print("[PASS] 5. Live MockDecisionServer HTTP/fault/concurrency/shutdown self-test passed")

    print("=== ALL 5 VERIFICATION CHECKS PASSED ===")
    return 0


def run_tiers(tier: str, verbosity: int) -> int:
    loader = unittest.TestLoader()
    master_suite = unittest.TestSuite()

    if tier == "all":
        patterns = [TIER_FILES[k] for k in sorted(TIER_FILES)]
        existing = [p for p in patterns if (E2E_DIR / p).is_file()]
        if not existing:
            print(f"Error: no tier test files found in {E2E_DIR}", file=sys.stderr)
            return 2
        for pattern in existing:
            master_suite.addTests(
                loader.discover(
                    start_dir=str(E2E_DIR),
                    pattern=pattern,
                    top_level_dir=str(PLUGIN_ROOT),
                )
            )
    else:
        filename = TIER_FILES[tier]
        target = E2E_DIR / filename
        if not target.is_file():
            print(f"Error: tier file not found: {target}", file=sys.stderr)
            return 2
        master_suite.addTests(
            loader.discover(
                start_dir=str(E2E_DIR),
                pattern=filename,
                top_level_dir=str(PLUGIN_ROOT),
            )
        )

    if loader.errors:
        for err in loader.errors:
            print(err, file=sys.stderr)
        return 1

    runner = unittest.TextTestRunner(verbosity=verbosity)
    result = runner.run(master_suite)
    if result.testsRun == 0:
        print("Error: 0 tests executed", file=sys.stderr)
        return 1
    return 0 if result.wasSuccessful() else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Opaque-box E2E test verification & execution runner"
    )
    parser.add_argument(
        "--verify-suite",
        action="store_true",
        help="Run structural, AST opaque-box, ASTRBOT_ROOT isolation, discovery, and mock server checks.",
    )
    parser.add_argument(
        "--tier",
        choices=["1", "2", "3", "4", "all"],
        default="all",
        help="E2E test tier to execute (default: all).",
    )
    parser.add_argument(
        "--verbosity",
        type=int,
        choices=[0, 1, 2],
        default=2,
        help="unittest verbosity level (default: 2).",
    )
    args = parser.parse_args(argv)

    if args.verify_suite:
        return run_verify_suite()
    return run_tiers(args.tier, args.verbosity)


if __name__ == "__main__":
    raise SystemExit(main())
