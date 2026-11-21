"""Tuffy's entry point: wires up skills/MCP discovery, then hands off to the
CLI's input loop. See src/cli/ for the banner, commands, and turn loop —
this file only owns process startup/shutdown."""

import argparse
import os
import sys
import traceback

# ELASTIMEM_TIER must land in os.environ before `import src.memory` below —
# elastimem.open() reads Tier.from_env() once, at construction time, so
# setting this any later (e.g. inside src/memory.py itself) would be too
# late. Read straight out of .env here rather than requiring the user to
# export it in their shell every session; a real exported var still wins,
# matching src/llm/openai_compatible_provider.py's same dotenv-fallback
# convention for API keys.
if "ELASTIMEM_TIER" not in os.environ:
    _dotenv_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
    if os.path.isfile(_dotenv_path):
        with open(_dotenv_path, encoding="utf-8") as _f:
            for _line in _f:
                _line = _line.strip()
                if not _line or _line.startswith("#") or "=" not in _line:
                    continue
                _key, _, _value = _line.partition("=")
                if _key.strip() == "ELASTIMEM_TIER":
                    _value = _value.strip().strip("'\"")
                    if _value:
                        os.environ["ELASTIMEM_TIER"] = _value
                    break

from src.models import API_STARTUP_MODEL, DEFAULT_MODEL, FALLBACK_MODEL
from src.models.registry import registry as model_registry
from src.settings import get_default_model
from src import network_mode as netmode
from src.skills.loader import discover_skills, mcp_configs_from_skills
from src.tools.mcp_client import connect_mcp_servers
import src.tools  # noqa: F401 - registers tools (editing/coding/research/system) as a side effect of import
import src.memory  # noqa: F401 - registers the 'remember' tool
import src.skills  # noqa: F401 - registers the read_skill tool

from src.cli import repl
from src.cli.session import Session
from src.cli.display import print_logo, print_session_info, C_DIM, C_RESET


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(prog="tuffy", description="Tuffy: a local-first terminal agent.")
    parser.add_argument("--voice", action="store_true", help="start in voice mode")
    parser.add_argument("--trace", action="store_true", help="show full tool-call details")
    return parser.parse_args(argv)


def _startup_model() -> str:
    """Tuffy always starts offline, on the persisted local default (or the built-in one)."""
    wanted = get_default_model()
    if wanted in model_registry.list_ids() and model_registry.get(wanted)["provider"] == "llama_cpp":
        return wanted
    return DEFAULT_MODEL


def _open_session(model_id: str) -> Session:
    """Loads the startup model. If it cannot load (missing weights), tries the built-in local
    model, then the Groq model when an API key is set, and otherwise explains how to fix it."""
    tried = []
    for candidate in (model_id, FALLBACK_MODEL, API_STARTUP_MODEL):
        if candidate in tried:
            continue
        tried.append(candidate)
        try:
            return Session(candidate)
        except Exception as e:
            print(f"{C_DIM}Couldn't load '{candidate}': {e}{C_RESET}")
    print("\nNo model could be loaded. Either download the local model "
          "(scripts/install.sh --model local) or add a Groq key (scripts/install.sh --model api).")
    sys.exit(1)


def main():
    args = _parse_args()
    print_logo()

    # Offline at startup: loads the memory embedder from cache here, where a message is safe to
    # print, rather than inside the first turn. An API model switches the process online later.
    from src import embedder
    embedder.prepare(offline=True, announce=lambda line: print(f"{C_DIM}{line}{C_RESET}"))

    # Skills first (their tools and mcp.json must exist before the first system prompt),
    # then MCP servers, so every tool is listed from turn one.
    discover_skills()
    connect_mcp_servers(extra_configs=mcp_configs_from_skills())

    session = _open_session(_startup_model())
    session.trace = args.trace

    import src.memory as memory
    from src.prompts import build_system_prompt
    memory.attach_llm(session.agent.complete)
    model_card = model_registry.get(session.current_model_id)
    static_tokens = len(build_system_prompt(model_card=model_card)) // 4
    memory.reconfigure_for_model(model_card, static_prompt_tokens=static_tokens)

    if not args.voice:
        print_session_info(model_card, session.agent.supports_vision, netmode.get_mode())
    repl.run(session, voice=args.voice)


if __name__ == "__main__":
    # Exit via os._exit on every path — clean or crashed — so llama.cpp's
    # Metal backend never runs its C++ static destructors, which trip a
    # harmless-but-scary GGML_ASSERT backtrace during atexit teardown.
    # Everything real (model, mtmd context, KV cache) is freed by unload().
    exit_code = 0
    try:
        main()
    except Exception:
        traceback.print_exc()
        exit_code = 1
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        import src.memory as memory
        memory.mem.close()
        os._exit(exit_code)
