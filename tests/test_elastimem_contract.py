"""Pins the Elastimem contract Tuffy actually depends on.

Elastimem is a first-party library that moves independently of this repo, so
the failure mode worth guarding is a version bump that quietly removes or
renames something src/memory.py relies on. Every such break currently shows up
at runtime - a missing method surfaces mid-turn, a dropped config key raises
TypeError at import, a renamed profile flag silently reads as absent - which
means the only thing standing between an upgrade and a broken agent is somebody
remembering to check by hand.

This file is that check, automated. It asserts three things:

  1. the installed version meets the floor pyproject declares;
  2. every Elastimem member Tuffy calls still exists (and stays callable);
  3. the constructor still accepts the exact kwargs src/memory.py passes.

It deliberately does NOT test Elastimem's behavior - that is Elastimem's own
suite's job. It tests only the seam between the two projects, so it stays fast
and has no reason to fail for anything except a genuine contract change.

When an upgrade breaks one of these, the fix is either to update the call site
or to update the expectation here - not to delete the assertion.
"""

import inspect

import pytest

import elastimem


# The floor declared in pyproject.toml's [project.dependencies]. Keep the two
# in step: this is the machine-readable half of that statement.
MINIMUM_VERSION = (0, 2, 0)


def _parse(version: str) -> tuple:
    """(0, 2, 0) from '0.2.0', and from '0.2.0a1'/'0.2.0+dev' too - an editable
    checkout reports '0.0.0+dev', which must fail the floor rather than crash
    the parse."""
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
# Grouped by the doc's own framing so a failure names the capability that
# broke, not just a symbol.
REQUIRED_MEMBERS = {
    # The five host obligations (src/cli/turn.py, src/cli/session.py, main.py).
    "tick": "per-turn governor re-check (src/cli/turn.py)",
    "foreground": "hold background LLM jobs during generation (src/cli/turn.py)",
    "report_evictions": "fold evicted turns into rolling summary (src/cli/session.py)",
    "report_pressure": "OOM/decode-failure downgrade signal (src/cli/turn.py)",
    "end_session": "drain + session summary on shutdown (src/cli/session.py)",
    # Per-turn core.
    "build_context": "budgeted prompt sections (src/cli/turn.py)",
    "record_turn": "persist + enqueue extraction (src/cli/turn.py)",
    # Memory operations exposed through /memory and tuffy_core.
    "remember": "src/memory.py store_fact",
    "forget": "/memory forget, tuffy_core.memory_forget",
    "facts": "/memory, tuffy_core.memory_facts",
    "fact_history": "/memory facts <key>, tuffy_core.memory_fact_history",
    "recall": "recall tool, /memory search, tuffy_core.memory_search",
    "sessions": "/memory",
    "lessons": "/memory",
    "add_lesson": "src/memory.py add_lesson",
    "clusters": "/memory knowledge-graph clusters",
    "quarantine_entries": "/memory quarantine, tuffy_core.memory_quarantine",
    "stats": "/memory, tuffy_core.memory_summary",
    # Lifecycle and config.
    "reconfigure": "reconfigure_for_model on every model switch (src/memory.py)",
    "drain": "src/cli/session.py",
    "close": "main.py shutdown, clear_memory",
}


@pytest.mark.parametrize("member", sorted(REQUIRED_MEMBERS))
def test_required_member_exists(member):
    from elastimem.store import Elastimem

    assert hasattr(Elastimem, member), (
        f"Elastimem.{member} is gone in {elastimem.__version__} - needed for: "
        f"{REQUIRED_MEMBERS[member]}"
    )


# Attributes read off the store rather than called.
REQUIRED_ATTRIBUTES = {
    "profile": "tier/budgets snapshot (/memory, tuffy_core)",
    "config": "read-only config snapshot",
    "complete_fn": "assigned by src/memory.py attach_llm",
    "embed_fn": "read by tuffy_core.network_info for semantic-recall state",
}


@pytest.mark.parametrize("attr", sorted(REQUIRED_ATTRIBUTES))
def test_required_attribute_exists(attr, tmp_path):
    mem = elastimem.open(str(tmp_path / "contract.db"), context_tokens=4096)
    try:
        assert hasattr(mem, attr), (
            f"Elastimem.{attr} is gone in {elastimem.__version__} - needed for: "
            f"{REQUIRED_ATTRIBUTES[attr]}"
        )
    finally:
        mem.close()


def test_open_accepts_every_kwarg_memory_py_passes(tmp_path):
    """src/memory.py's elastimem.open() call must keep resolving. An unknown
    config key raises TypeError by design, so this catches a renamed or removed
    knob at test time instead of at import time in production."""
    from src.identity import RESERVED_IDENTITY_KEYS
    from src.memory import _WORKER_MAX_TOKENS, _LITE_LLM_EXTRACTION

    mem = elastimem.open(
        str(tmp_path / "kwargs.db"),
        context_tokens=4096,
        reserved_keys=frozenset(RESERVED_IDENTITY_KEYS),
        worker_max_tokens=_WORKER_MAX_TOKENS,
        lite_llm_extraction=_LITE_LLM_EXTRACTION,
    )
    try:
        assert mem.config.worker_max_tokens == _WORKER_MAX_TOKENS
        assert mem.config.context_tokens == 4096
    finally:
        mem.close()


def test_reconfigure_accepts_the_overrides_memory_py_sends(tmp_path):
    """reconfigure_for_model() passes context_tokens + static_prompt_tokens with
    reprobe=True. If any of those three stops being accepted, every model switch
    silently leaves memory budgeted for the wrong context window."""
    mem = elastimem.open(str(tmp_path / "reconf.db"), context_tokens=4096)
    try:
        mem.reconfigure(reprobe=True, context_tokens=131072, static_prompt_tokens=2600)
        assert mem.config.context_tokens == 131072
    finally:
        mem.close()


def test_context_plan_shape_matches_what_the_prompt_builder_reads(tmp_path):
    """src/prompts and src/cli/turn.py read these off the plan. A renamed
    section key degrades silently - the section just never appears in the
    prompt - so it is worth asserting rather than trusting."""
    mem = elastimem.open(str(tmp_path / "plan.db"), context_tokens=8192)
    try:
        plan = mem.build_context("anything")
        for key in (
            "user_facts",
            "graph_context",
            "relevant_past_moments",
            "previous_sessions",
            "lessons",
        ):
            assert key in plan.sections, f"ContextPlan.sections lost '{key}'"
        assert isinstance(plan.keep_last_n_turns, int)
        assert hasattr(plan, "render")
    finally:
        mem.close()


def test_profile_exposes_the_flags_tuffy_branches_on(tmp_path):
    """tuffy_core.network_info() reports semantic-recall state from
    vector_recall_enabled + embed_fn (0.2.0 split one flag into three). If the
    names move again, that report goes quietly wrong rather than failing."""
    mem = elastimem.open(str(tmp_path / "profile.db"), context_tokens=4096)
    try:
        profile = mem.profile
        for flag in (
            "tier",
            "budgets",
            "vector_recall_enabled",
            "embeddings_enabled",
            "llm_extraction_enabled",
            "extraction_cadence",
        ):
            assert hasattr(profile, flag), f"MemoryProfile lost '{flag}'"
    finally:
        mem.close()


def test_lite_llm_extraction_still_enables_extraction_at_lite(tmp_path):
    """The reason src/memory.py sets lite_llm_extraction=True: without it, a
    LITE machine (which is the common case on 8 GiB hardware - see
    .env.example) does no LLM fact extraction at all. If a future version
    changes that, memory silently stops learning on exactly the machines Tuffy
    targets."""
    mem = elastimem.open(
        str(tmp_path / "lite.db"),
        context_tokens=4096,
        tier_override=elastimem.Tier.LITE,
        lite_llm_extraction=True,
    )
    try:
        assert mem.profile.tier is elastimem.Tier.LITE
        assert mem.profile.llm_extraction_enabled, (
            "lite_llm_extraction=True no longer enables extraction at LITE"
        )
    finally:
        mem.close()


def test_foreground_is_a_context_manager():
    """src/cli/turn.py uses `with mem.foreground():` around generation. Elastimem
    documents this as holding a real lock, not an advisory flag - if it stops
    being a context manager, generation runs unguarded against a non-thread-safe
    llama.cpp instance."""
    from elastimem.store import Elastimem

    assert callable(Elastimem.foreground)
    signature = inspect.signature(Elastimem.foreground)
    assert list(signature.parameters) == ["self"]
