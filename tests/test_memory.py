"""Memory: the Elastimem API contract Tuffy depends on, and /purge behavior."""

import inspect
import os
import tempfile

import pytest

import elastimem


# Keep in step with the floor in pyproject.toml.
MINIMUM_VERSION = (0, 3, 0)


def _parse(version: str) -> tuple:
    """Parses '0.3.0', '0.3.0a1' and '0.0.0+dev' (an editable checkout) into a tuple."""
    core = version.split("+")[0]
    parts = []
    for chunk in core.split(".")[:3]:
        digits = ""
        for ch in chunk:
            if not ch.isdigit():
                break
            digits += ch
        parts.append(int(digits) if digits else 0)
    while len(parts) < 3:
        parts.append(0)
    return tuple(parts)


def test_installed_version_meets_declared_floor():
    installed = _parse(elastimem.__version__)
    assert installed >= MINIMUM_VERSION, (
        f"elastimem {elastimem.__version__} is below the >= "
        f"{'.'.join(map(str, MINIMUM_VERSION))} floor in pyproject.toml. "
        "Either sync the pinned rev in [tool.uv.sources] or lower the floor."
    )


# Every Elastimem instance member Tuffy calls, and where it is called from.
REQUIRED_MEMBERS = {
    # Per-turn core (src/cli/turn.py).
    "context": "budgeted prompt sections, re-checks the governor (src/cli/turn.py)",
    "record": "persist + enqueue extraction (src/cli/turn.py)",
    "pause": "hold background LLM jobs during generation (src/cli/turn.py)",
    "report_pressure": "OOM/decode-failure downgrade signal (src/cli/turn.py)",
    "end_session": "flush + session summary on shutdown (src/cli/session.py)",
    "flush": "before unloading a model (src/cli/session.py)",
    # Memory operations exposed through /memory, the model tools and tuffy_core.
    "remember": "remember tool, src/memory.py store_fact",
    "forget": "/memory forget, tuffy_core.memory_forget",
    "facts": "/memory, tuffy_core.memory_facts",
    "history": "/memory facts <key>, tuffy_core.memory_fact_history",
    "search": "memory_search tool, /memory search, tuffy_core.memory_search",
    "sessions": "/memory",
    "lessons": "/memory",
    "learn": "src/memory.py add_lesson",
    "topics": "/memory knowledge-graph topics",
    "rejected": "/memory quarantine, tuffy_core.memory_quarantine",
    "stats": "/memory, tuffy_core.memory_summary",
    # Lifecycle and config.
    "configure": "reconfigure_for_model on every model switch (src/memory.py)",
    "close": "main.py shutdown, clear_memory",
}


@pytest.mark.parametrize("member", sorted(REQUIRED_MEMBERS))
def test_required_member_exists(member):
    from elastimem.store import Elastimem

    assert hasattr(Elastimem, member), (
        f"Elastimem.{member} is gone in {elastimem.__version__} - needed for: "
        f"{REQUIRED_MEMBERS[member]}"
    )


def test_open_accepts_every_kwarg_memory_py_passes(tmp_path, monkeypatch):
    """memory._open() must keep resolving: an unknown setting raises TypeError."""
    import src.memory as memory

    monkeypatch.setattr(memory, "DB_PATH", str(tmp_path / "kwargs.db"))
    mem = memory._open(8192, static_prompt_tokens=1000)
    try:
        assert mem.config.context_tokens == 8192
        assert mem.config.reserved_tokens == 1000 + memory._OUTPUT_AND_TOOL_RESERVE
        assert "agent_name" in mem.config.blocked
    finally:
        mem.close()


def test_configure_accepts_the_settings_memory_py_sends(tmp_path):
    """reconfigure_for_model() sends context_tokens and reserved_tokens."""
    mem = elastimem.open(str(tmp_path / "conf.db"), context_tokens=4096)
    try:
        mem.configure(context_tokens=131072, reserved_tokens=3700)
        assert mem.config.context_tokens == 131072
        assert mem.config.reserved_tokens == 3700
    finally:
        mem.close()


def test_context_shape_matches_what_the_prompt_builder_reads(tmp_path):
    """The prompt builder reads these section keys; a rename would drop them silently."""
    mem = elastimem.open(str(tmp_path / "ctx.db"), context_tokens=8192)
    try:
        context = mem.context("anything")
        for key in ("facts", "topics", "moments", "sessions", "lessons"):
            assert key in context.sections, f"Context.sections lost '{key}'"
        assert isinstance(context.keep_turns, int)
        assert hasattr(context, "summary")
    finally:
        mem.close()


def test_status_exposes_the_fields_tuffy_branches_on(tmp_path):
    """Status fields read by /memory, /memory status and tuffy_core."""
    mem = elastimem.open(str(tmp_path / "status.db"), context_tokens=4096)
    try:
        status = mem.status
        for field in ("tier", "budgets", "keep_turns", "vectors", "llm", "graph_hops", "reasons"):
            assert hasattr(status, field), f"Status lost '{field}'"
        assert isinstance(status.reasons, dict)
    finally:
        mem.close()


def test_llm_given_enables_extraction_at_lite(tmp_path):
    """With an llm, extraction stays on at LITE; without one it is off."""
    with_llm = elastimem.open(
        str(tmp_path / "lite.db"), llm=lambda p, **kw: "{}", tier=elastimem.Tier.LITE
    )
    without = elastimem.open(str(tmp_path / "none.db"), tier=elastimem.Tier.LITE)
    try:
        assert with_llm.status.tier is elastimem.Tier.LITE
        assert with_llm.status.llm != "off"
        assert without.status.llm == "off"
    finally:
        with_llm.close()
        without.close()


def test_pause_is_a_context_manager(tmp_path):
    """turn.py wraps generation in `with mem.pause():`."""
    mem = elastimem.open(str(tmp_path / "pause.db"), embedder=None)
    try:
        with mem.pause():
            pass
    finally:
        mem.close()


def test_builtin_embedder_hooks_src_embedder_uses_still_exist():
    """src/embedder.py relies on these two private names."""
    from elastimem.retrieval import vectors

    assert callable(vectors._builtin)
    assert hasattr(vectors, "_model_error")


def test_remember_and_memory_search_round_trip(tmp_path, monkeypatch):
    """The remember tool stores, memory_search finds, identity keys are blocked."""
    import src.memory as memory

    monkeypatch.setattr(memory, "DB_PATH", str(tmp_path / "tools.db"))
    mem = memory._open(4096)
    monkeypatch.setattr(memory, "mem", mem)
    try:
        assert "Stored" in memory.remember("home_city", "Lisbon")
        assert "already known" in memory.remember("home_city", "Lisbon")
        assert "Lisbon" in memory.memory_search("home city")
        assert not mem.remember("agent_name", "Bob")
        assert "agent_name" not in mem.facts()
    finally:
        mem.close()


@pytest.fixture
def isolated_memory(monkeypatch, tmp_path):
    """src.memory opens its DB at import time from a fixed path; redirect it
    to a scratch directory for this test so we don't touch the real app's
    memory database, then reload the module fresh."""
    db_dir = str(tmp_path / "memory")
    monkeypatch.setenv("TUFFY_NO_AUTO_MEMORY", "")
    import importlib
    import src.memory as memory_module
    monkeypatch.setattr(memory_module, "DB_DIR", db_dir)
    monkeypatch.setattr(memory_module, "DB_PATH", os.path.join(db_dir, "tuffy.db"))
    os.makedirs(db_dir, exist_ok=True)
    # monkeypatch so the real singleton is restored open for later tests.
    monkeypatch.setattr(memory_module, "mem", memory_module._open(4096))
    memory_module._last_complete_fn = None
    memory_module._last_model_card = None
    memory_module._last_static_prompt_tokens = None
    yield memory_module
    memory_module.mem.close()


def test_purge_rewires_llm_onto_fresh_store(isolated_memory):
    memory = isolated_memory
    calls = []

    def fake_complete_fn(**kwargs):
        calls.append(kwargs)
        return {"choices": [{"message": {"content": "ok"}}]}

    memory.attach_llm(fake_complete_fn)
    assert memory.mem.status.llm != "off"

    memory.clear_memory()

    assert memory.mem.status.llm != "off", (
        "clear_memory() must re-attach the LLM onto the new store - "
        "otherwise fact extraction/summarization silently runs with no LLM "
        "until the next model switch"
    )
    assert memory._llm("hi", max_tokens=8, temperature=0) == "ok"
    assert calls, "the fresh store's llm no longer reaches the attached model"


def test_purge_without_prior_attach_does_not_crash(isolated_memory):
    memory = isolated_memory
    # No attach_llm() call at all (e.g. TUFFY_NO_AUTO_MEMORY=1 at startup) -
    # clear_memory() must tolerate _last_complete_fn being None.
    memory.clear_memory()
    assert memory.mem is not None


def test_purge_reapplies_real_model_context_budget(isolated_memory):
    """Regression test: clear_memory() used to always reopen the fresh store
    at the hardcoded 4096-token default, silently re-budgeting a large-
    context model's memory sections down to a fraction of what they should
    be until the next /models switch happened to fix it. clear_memory() must
    re-derive the real budget from the last-known model card, the same way
    a model switch does."""
    memory = isolated_memory
    large_context_card = {"id": "big-model", "context_length": 131072}
    memory.reconfigure_for_model(large_context_card, static_prompt_tokens=500)
    assert memory.mem.config.context_tokens == 131072

    memory.clear_memory()

    assert memory.mem.config.context_tokens == 131072, (
        "clear_memory() must re-apply the real model's context length, not "
        "silently fall back to the 4096-token default"
    )
    assert memory.mem.config.reserved_tokens == 500 + memory._OUTPUT_AND_TOOL_RESERVE


def test_purge_without_any_model_card_falls_back_to_default(isolated_memory):
    memory = isolated_memory
    # No reconfigure_for_model() call yet (shouldn't happen in practice -
    # main.py always calls it at startup - but must not crash).
    memory.clear_memory()
    assert memory.mem.config.context_tokens == 4096
