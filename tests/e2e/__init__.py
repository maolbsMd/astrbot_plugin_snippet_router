"""E2E opaque-box test package initialization and ASTRBOT_ROOT isolation guard.

This module MUST isolate ``os.environ["ASTRBOT_ROOT"]`` into a dedicated
temporary directory before any ``astrbot`` module is imported, and clean up
background singletons and temp directories on process exit.
"""

from __future__ import annotations

import atexit
import os
import shutil
import sys
import tempfile
from pathlib import Path

E2E_DIR: Path = Path(__file__).resolve().parent
PLUGIN_ROOT: Path = E2E_DIR.parents[1]
_ASTRBOT_DATA_DIR: Path = PLUGIN_ROOT.parent.parent  # e.g. D:\file\AstrBot\data

_ASTRBOT_TMP_DIR: tempfile.TemporaryDirectory[str] | None = None
_ATEXIT_REGISTERED: bool = False


def _is_inside(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def _cleanup_astrbot_root() -> None:
    """Stop AstrBot singletons (scheduler/DB) and remove the isolated temp dir."""
    global _ASTRBOT_TMP_DIR
    if "astrbot.core" in sys.modules:
        core_mod = sys.modules["astrbot.core"]
        sp = getattr(core_mod, "sp", None)
        scheduler = getattr(sp, "_scheduler", None)
        if scheduler is not None:
            try:
                if getattr(scheduler, "running", False):
                    scheduler.shutdown(wait=False)
            except Exception:
                pass
        db_helper = getattr(core_mod, "db_helper", None)
        engine = getattr(db_helper, "engine", None)
        if engine is not None:
            sync_engine = getattr(engine, "sync_engine", None)
            if sync_engine is not None:
                try:
                    sync_engine.dispose()
                except Exception:
                    pass

    if _ASTRBOT_TMP_DIR is not None:
        tmp_path = Path(_ASTRBOT_TMP_DIR.name)
        try:
            _ASTRBOT_TMP_DIR.cleanup()
        except Exception:
            pass
        if tmp_path.exists():
            shutil.rmtree(tmp_path, ignore_errors=True)
        _ASTRBOT_TMP_DIR = None


def ensure_isolated_astrbot_root() -> Path:
    """Ensure ``ASTRBOT_ROOT`` points to an isolated temp directory."""
    global _ASTRBOT_TMP_DIR, _ATEXIT_REGISTERED

    current = os.environ.get("ASTRBOT_ROOT", "").strip()
    needs_new = True
    if current:
        cur_path = Path(current)
        if (
            not _is_inside(cur_path, _ASTRBOT_DATA_DIR)
            and not _is_inside(cur_path, PLUGIN_ROOT)
        ):
            needs_new = False

    if needs_new:
        if _ASTRBOT_TMP_DIR is None:
            _ASTRBOT_TMP_DIR = tempfile.TemporaryDirectory(prefix="astrbot_e2e_")
        os.environ["ASTRBOT_ROOT"] = _ASTRBOT_TMP_DIR.name
        if not _ATEXIT_REGISTERED:
            atexit.register(_cleanup_astrbot_root)
            _ATEXIT_REGISTERED = True

    return Path(os.environ["ASTRBOT_ROOT"]).resolve()


def get_astrbot_root() -> Path:
    """Return the active isolated ``ASTRBOT_ROOT`` path."""
    return ensure_isolated_astrbot_root()


ensure_isolated_astrbot_root()
