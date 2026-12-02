"""Loaded by pytest before the test files, so it runs before they import main.

main.py calls setup_logging() when it's imported, which would send every test's
prompts and tracebacks to the real logs/app.log, and anything that doesn't pick
a db would use the real telemetry.db. Point both at a temporary folder instead.
"""

import atexit
import os
import shutil
import tempfile
import warnings
from pathlib import Path

import log_setup

_tmp = Path(tempfile.mkdtemp(prefix="token-minimizer-tests-"))
atexit.register(shutil.rmtree, _tmp, ignore_errors=True)  # don't leave a folder behind per run
log_setup.LOG_DIR = _tmp / "logs"
os.environ.setdefault("TELEMETRY_DB_PATH", str(_tmp / "telemetry.db"))
# Off unless a test turns it on (test_semantic_cache.py does), so the other
# tests see only the exact cache
os.environ["SEMANTIC_CACHE_ENABLED"] = "false"


import pytest  # noqa: E402

from cache import semantic  # noqa: E402


@pytest.fixture(autouse=True)
def no_semantic_cache(monkeypatch):
    """Tests never touch Redis or load the embedding model: every lookup
    misses, nothing is stored and server startup doesn't load the model. Tests of the cache itself patch these again."""
    monkeypatch.setattr(semantic, "lookup", lambda prompt, model, settings="": None)
    monkeypatch.setattr(semantic, "store", lambda prompt, model, settings, answer: None)
    monkeypatch.setattr(semantic, "warm_up", lambda: None)


@pytest.fixture(autouse=True)
def no_parse_timeout_warning():
    """compressor.code sets Tree-sitter parse timeouts, which py-tree-sitter
    0.25 deprecates, and ignores the warning that gives with a filter added
    when it's imported. pytest resets the warning filters for each test, so add
    the filter again for each, after any -W option."""
    warnings.filterwarnings(
        "ignore", message=r"Use the progress_callback in parse\(\)", category=DeprecationWarning,
        module=r"compressor\.code\Z",
    )
