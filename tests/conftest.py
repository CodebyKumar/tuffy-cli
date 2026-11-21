"""Shared pytest setup.

Keeps the suite off the network: tuffy_core.create_session() prewarms
memory's embedding model (see src/embedder.py), which on a machine that has
never run Tuffy means a ~67MB Hugging Face download. No test runs an actual
turn, so nothing here needs a real embedder - and a test suite that
downloads a model on a cold clone is a test suite that fails in CI.
"""

import os
import tempfile

import pytest

os.environ.setdefault("TUFFY_SKIP_EMBEDDER_PREWARM", "1")
# Tests must never touch the real ~/.tuffy (memory, settings, workspace). Set before any
# src import, since src.paths reads it once.
os.environ["TUFFY_HOME"] = tempfile.mkdtemp(prefix="tuffy-test-home-")

from src.tools.registry import registry  # noqa: E402


@pytest.fixture
def clean_registry():
    """Tools register into a module-level singleton; restore it after each test."""
    saved = (dict(registry.functions), list(registry.schemas), dict(registry.groups))
    yield registry
    registry.functions, registry.schemas, registry.groups = saved
