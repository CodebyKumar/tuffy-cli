"""Long-term memory adapter wrapping the Elastimem framework."""

import logging
import os
import re
from datetime import datetime

from src import embedder

# The embedder reads its cache/env settings on first use, so configure them before
# anything can run a turn; every consumer imports this module.
embedder.configure_env()

import elastimem

from src.identity import RESERVED_IDENTITY_KEYS
from src.tools.registry import registry

# The persona makes the model open every reply with <think>...; strip it (and a
# trailing unclosed one, since background calls get a tight max_tokens) before
# elastimem stores or re-injects the text.
_THINK_PATTERN = re.compile(r"<think>\s*.*?\s*</think>", re.DOTALL)
_UNCLOSED_THINK_PATTERN = re.compile(r"<think>.*$", re.DOTALL)

# Resolved from this file, not the cwd, so every consumer shares one store.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_DIR = os.path.join(_REPO_ROOT, "data", "memory")
os.makedirs(DB_DIR, exist_ok=True)
DB_PATH = os.path.join(DB_DIR, "tuffy.db")

# reserved_tokens = the measured static prompt + output (512) + tool (600) headroom.
_OUTPUT_AND_TOOL_RESERVE = 512 + 600

log = logging.getLogger("tuffy.memory")


def _on_tier(old, new) -> None:
    log.info("memory tier %s -> %s", old.name, new.name)


def _llm(prompt, *, max_tokens, temperature):
    """The llm= for every store; calls whichever model is attached right now."""
    if _last_complete_fn is None:
        return ""
    return _adapt(_last_complete_fn)(prompt, max_tokens=max_tokens, temperature=temperature)


def _open(context_tokens: int, static_prompt_tokens: int = 0):
    return elastimem.open(
        DB_PATH,
        llm=None if os.environ.get("TUFFY_NO_AUTO_MEMORY") == "1" else _llm,
        context_tokens=context_tokens,
        reserved_tokens=static_prompt_tokens + _OUTPUT_AND_TOOL_RESERVE,
        blocked=frozenset(RESERVED_IDENTITY_KEYS),
        on_tier=_on_tier,
    )


mem = _open(4096)

def _adapt(agent_complete):
    def llm(prompt, *, max_tokens, temperature):
        r = agent_complete(
            messages=[{"role": "user", "content": prompt}],
            max_tokens=max_tokens,
            temperature=temperature
        )
        content = r["choices"][0]["message"]["content"] or ""
        content = _THINK_PATTERN.sub("", content)
        content = _UNCLOSED_THINK_PATTERN.sub("", content)
        return content.strip()
    return llm

_last_complete_fn = None    # the model _llm() delegates to (survives clear_memory())
_last_model_card = None     # remembered so clear_memory() can re-apply real budgets
_last_static_prompt_tokens = None


def attach_llm(complete_fn):
    global _last_complete_fn
    _last_complete_fn = complete_fn

def reconfigure_for_model(model_card: dict, static_prompt_tokens: int = None) -> None:
    """Rebuilds memory's token budgets for the model card's real context length and the
measured static prompt size. Call on every model load or switch; configure() also
re-reads the hardware, so the tier reflects memory pressure after the load."""
    global _last_model_card, _last_static_prompt_tokens
    _last_model_card = model_card
    _last_static_prompt_tokens = static_prompt_tokens
    context_length = model_card.get("context_length") or 4096
    mem.configure(
        context_tokens=context_length,
        reserved_tokens=(static_prompt_tokens or 0) + _OUTPUT_AND_TOOL_RESERVE,
    )

def store_fact(key: str, value: str) -> bool:
    return mem.remember(key, value)

def add_lesson(lesson: str) -> None:
    mem.learn(lesson)

def clear_memory() -> None:
    """Closes, archives the DB file, and opens a fresh memory database."""
    global mem
    mem.close()
    if os.path.exists(DB_PATH):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_dir = os.path.join(DB_DIR, "backups")
        os.makedirs(backup_dir, exist_ok=True)
        archive_path = os.path.join(backup_dir, f"tuffy.db.{timestamp}.bak")
        try:
            os.rename(DB_PATH, archive_path)
            print(f"Archived memory database to {archive_path}")
        except Exception as e:
            print(f"Error archiving memory database: {e}")
            try:
                os.remove(DB_PATH)
            except Exception:
                pass
    # A fresh store starts at the 4096 default; re-apply the active model's budget.
    context_tokens = (
        (_last_model_card.get("context_length") or 4096)
        if _last_model_card is not None else 4096
    )
    mem = _open(context_tokens, _last_static_prompt_tokens or 0)

# --- Register tools ---

@registry.register(
    name="remember",
    description="Persist a fact about the user to long-term memory, keyed by a short label. Use when the user explicitly asks you to remember something, or tells you a clearly important personal fact. Never call this to store facts about yourself (your own name/model/role) — that's fixed, not memory.",
    parameters={
        "key": {"type": "string", "description": "Short snake_case label for the fact, e.g. 'name', 'favorite_color'."},
        "value": {"type": "string", "description": "The fact to store."}
    },
    required=["key", "value"],
    group="memory",
)
def remember(key: str, value: str) -> str:
    if store_fact(key, value):
        return f"Stored '{key}' = '{value}' in long-term memory."
    return f"Didn't store it: '{key}' is already known with that value (or is not a storable key)."

@registry.register(
    name="memory_search",
    description=(
        "Search long-term memory (past conversations and stored facts) for something specific "
        "the user is asking you to remember or bring back up — e.g. 'what do you know about me', "
        "'did I mention my birthday', 'what did we talk about last time', or any question about "
        "something from an earlier session that isn't already visible in the current conversation. "
        "Don't call this for facts already stated earlier in THIS conversation (you can already see "
        "those) or for general world knowledge (use web_search for that instead)."
    ),
    parameters={
        "query": {"type": "string", "description": "What to search for, in the user's own words — short queries work fine."}
    },
    required=["query"],
    group="memory",
)
def memory_search(query: str) -> str:
    hits = mem.search(query)
    if not hits:
        return "nothing found in long-term memory for that"
    lines = []
    for hit in hits:
        lines.append(f"- [{hit.date}] {hit.text}")
    return "\n".join(lines)
