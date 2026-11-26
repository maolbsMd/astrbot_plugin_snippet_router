"""Test suite initialization with isolated ASTRBOT_ROOT before any astrbot import."""

from __future__ import annotations

import atexit
import gc
import os
import shutil
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

_CREATED_ASTRBOT_ROOT: str | None = None


def _cleanup_astrbot_root() -> None:
    global _CREATED_ASTRBOT_ROOT
    if not _CREATED_ASTRBOT_ROOT:
        return
    try:
        core_mod = sys.modules.get("astrbot.core")
        db_helper = getattr(core_mod, "db_helper", None)
        engine = getattr(db_helper, "engine", None)
        sync_engine = getattr(engine, "sync_engine", None)
        if sync_engine is not None:
            sync_engine.dispose()
    except Exception:
        pass
    gc.collect()
    shutil.rmtree(_CREATED_ASTRBOT_ROOT, ignore_errors=True)
    _CREATED_ASTRBOT_ROOT = None


if not os.environ.get("ASTRBOT_ROOT") and "astrbot.core" not in sys.modules:
    _CREATED_ASTRBOT_ROOT = tempfile.mkdtemp(prefix="snippet_router_astrbot_")
    os.environ["ASTRBOT_ROOT"] = _CREATED_ASTRBOT_ROOT
    atexit.register(_cleanup_astrbot_root)
