"""Slash commands: one cmd_* function each, and the COMMANDS table that maps a
typed command to its handler. A new command is a cmd_* function, a COMMANDS entry
and a row in _HELP_SECTIONS; the REPL needs no change."""

import difflib
import os
import re
import shutil

import src.memory as memory
from src.tools.registry import registry, group_title
from src.tools.mcp_client import connected_servers, connect_one_server, disconnect_server, MCP_CONFIG_PATH
from src.tools.mcp_install import resolve_server_config, append_server_config, remove_server_config, MCPInstallError
from src.models.registry import registry as model_registry
from src.settings import set_default_model
from src import network_mode as netmode
from src.skills.loader import list_skills
from src.vision import encode_image_to_data_uri
from src.cli.session import Session, estimate_tokens
from src.cli.display import (
    C_DIM, C_SUCCESS, C_WARN, C_RESET,
    column_width, print_fields, print_heading, print_rows,
    rate_limits_line, select_one,
)

# --- /help -------------------------------------------------------------

# Grouped by what a row acts on, most used first and most drastic last.
_HELP_SECTIONS = [
    ("Chat", [
        ("/new", "start a fresh conversation (keeps long-term memory)"),
        ("/clear", "wipe the current conversation history (keeps long-term memory)"),
        ("/image <path>", "attach an image to your next message (vision models only)"),
        ("/mode [text|voice]", "show or switch input mode (text or voice)"),
    ]),
    ("Models", [
        ("/models", "pick the active model with ↑/↓ and Enter"),
        ("/models default", "pick a local model to start with next time"),
        ("/models info", "show a model's full card (capabilities, context, endpoint)"),
    ]),
    ("Memory", [
        ("/memory", "show summary, facts, sessions, and lessons from memory"),
        ("/memory search <query>", "search past conversations and facts"),
        ("/memory facts <key>", "show the full version history of one fact key"),
        ("/memory quarantine", "show recently rejected/quarantined auto-extractions"),
        ("/memory status", "debug: why memory's tier, vector search and LLM extraction are on or off"),
        ("/memory forget <key>", "forget one fact key (non-destructive tombstone)"),
        ("/purge", "wipe the long-term memory database (archives the old one first)"),
    ]),
    ("Inspect", [
        ("/status", "active model, vision support, turn count, context use, turn health"),
        ("/tools", "list every tool the agent can call, grouped by domain"),
        ("/skills", "list installed skills (drop new ones in ~/.tuffy/skills/<name>/)"),
        ("/trace [on|off]", "show or hide full tool-call details (default: one-line summaries)"),
        ("/mcp", "list connected MCP servers and the tools they registered"),
        ("/mcp add <github-url> [name]", "resolve a GitHub repo to an MCP server, add it to config, connect now"),
        ("/mcp remove <name>", "disconnect an MCP server and remove it from config"),
    ]),
    ("Session", [
        ("/help", "show this message"),
        ("/exit, /quit", "save session memory and terminate"),
    ]),
]


def cmd_help(session: Session):
    print(f"{C_DIM}Commands (type any of these, or just chat normally):{C_RESET}")
    # One width for every section, not one per section: with a per-section
    # width the description column restarted at a different indent under each
    # heading, so the four blocks read as four unrelated lists.
    width = column_width(name for _title, rows in _HELP_SECTIONS for name, _desc in rows)
    for title, rows in _HELP_SECTIONS:
        print_heading(title)
        print_rows(rows, width=width)
    print()


# --- /new / /clear -------------------------------------------------------

def cmd_new(session: Session):
    session.messages = [session.system_message()]
    print(f"{C_SUCCESS}Started a new conversation. Long-term memory is unchanged.{C_RESET}\n")


def cmd_clear(session: Session):
    session.messages = [session.system_message()]
    print(f"{C_SUCCESS}Conversation history cleared. Long-term memory is unchanged.{C_RESET}\n")


def cmd_purge(session: Session):
    memory.clear_memory()
    session.messages = [session.system_message()]
    print(f"{C_SUCCESS}Memory database cleared and archived. Conversation history reset.{C_RESET}\n")


# --- /memory -------------------------------------------------------------

def cmd_memory(session: Session, arg: str = ""):
    arg = arg.strip()
    if not arg:
        stats = memory.mem.stats()
        facts = memory.mem.facts()
        sessions = memory.mem.sessions(n=5)
        lessons = memory.mem.lessons()
        
        status = memory.mem.status
        print_heading("Memory store")
        print_fields([
            ("tier", status.tier.name),
            ("facts", str(stats.get("facts", 0))),
            ("sessions", str(stats.get("sessions", 0))),
            ("lessons", str(stats.get("lessons", 0))),
            ("database", f"{stats.get('path')} ({stats.get('db_bytes', 0) / 1024:.1f} KB)"),
        ])

        print_heading("Facts about you")
        if facts:
            print_rows(facts.items())
        else:
            print(f"  {C_DIM}(none yet — they accumulate as you chat){C_RESET}")

        if sessions:
            print_heading("Recent sessions")
            print_rows(
                (
                    (f"[{s.get('ended_at') or 'active'}]", _one_line(s["summary"], 120))
                    for s in reversed(sessions) if s.get("summary")
                ),
                name_color=C_DIM,
            )

        if lessons:
            print_heading("Lessons learned")
            for lesson in lessons:
                print(f"  {lesson}")

        topics = memory.mem.topics()
        if topics:
            print_heading("Knowledge graph topics")
            print_rows(
                (
                    topic.get("name") or f"topic {topic['id']}",
                    _one_line(", ".join(topic["members"][:8]), 120),
                )
                for topic in topics[:10]
            )
        print()
        return

    parts = arg.split(" ", 1)
    subcmd = parts[0].lower()
    subarg = parts[1].strip() if len(parts) > 1 else ""

    if subcmd == "search":
        if not subarg:
            print(f"{C_WARN}Usage: /memory search <query>{C_RESET}\n")
            return
        hits = memory.mem.search(subarg)
        print_heading(f"Memory search: '{subarg}'")
        if not hits:
            print(f"  {C_DIM}No relevant memories found.{C_RESET}")
        print_rows(
            (
                (f"[{hit.date}] {hit.kind}",
                 f"{_one_line(hit.text)} {C_DIM}(score {hit.score:.2f}){C_RESET}")
                for hit in hits
            ),
            name_color=C_DIM,
        )
        print()

    elif subcmd == "facts":
        if not subarg:
            print(f"{C_WARN}Usage: /memory facts <key>{C_RESET}\n")
            return
        history = memory.mem.history(subarg)
        print_heading(f"Fact history: '{subarg}'")
        if not history:
            print(f"  {C_DIM}No fact found with key '{subarg}'.{C_RESET}")
        print_rows(
            (
                (
                    f"[{fact.since}]",
                    f"{fact.value} {C_DIM}({'invalidated' if fact.until else 'active'}){C_RESET}",
                )
                for fact in history
            ),
            name_color=C_DIM,
        )
        print()

    elif subcmd == "forget":
        if not subarg:
            print(f"{C_WARN}Usage: /memory forget <key>{C_RESET}\n")
            return
        found = memory.mem.forget(subarg)
        if found:
            print(f"{C_SUCCESS}Fact '{subarg}' has been tombstoned (forgotten).{C_RESET}\n")
        else:
            print(f"{C_WARN}Fact '{subarg}' was not found.{C_RESET}\n")
            
    elif subcmd == "status":
        status = memory.mem.status
        print_heading("Memory status", "elastimem Status.reasons")
        print_fields([
            ("tier", status.tier.name),
            ("keep_turns", str(status.keep_turns)),
            ("graph_hops", str(status.graph_hops)),
            *status.reasons.items(),
        ])
        print()

    elif subcmd == "quarantine":
        entries = memory.mem.rejected(20)
        print_heading("Quarantined extractions", "rejected before reaching memory")
        if not entries:
            print(f"  {C_DIM}No quarantined entries.{C_RESET}")
        print_rows(
            (
                (
                    f"[{entry.get('ts')}] {entry.get('key')}",
                    f"'{_one_line(entry.get('value'), 60)}' {C_DIM}— {entry.get('reason')} "
                    f"(source: {entry.get('source')}){C_RESET}",
                )
                for entry in entries
            ),
            name_color=C_DIM,
        )
        print()
    else:
        print(f"{C_WARN}Unknown memory subcommand: {subcmd}. Use search, facts, forget, status, or quarantine.{C_RESET}\n")


# --- /models ---------------------------------------------------------------

_PROVIDER_LABELS = {
    "llama_cpp": "local (llama.cpp)",
    "openai_compatible": "OpenAI-compatible API",
}


def _api_key_state(api_key_env: str) -> str:
    """'<VAR> (set)' / '<VAR> (NOT SET)', resolved the way the providers
    themselves resolve a key: environment first, then a .env fallback (see
    src/llm/openai_compatible_provider._read_dotenv_key). Reading os.environ
    alone would report NOT SET for the very common case of a key that lives
    only in .env. Used by '/models info'."""
    from src.llm.openai_compatible_provider import _read_dotenv_key

    present = bool(os.environ.get(api_key_env) or _read_dotenv_key(api_key_env))
    state = f"{C_SUCCESS}set{C_RESET}" if present else f"{C_WARN}NOT SET{C_RESET}"
    return f"{api_key_env} ({state})"


def _ordered_model_ids() -> list[str]:
    """Every registered model id, local models first, registration order kept."""
    return sorted(model_registry.list_ids(), key=lambda m: model_registry.get(m)["provider"] != "llama_cpp")


def _model_row_labels(model_ids: list[str]) -> list[str]:
    """One padded line per model: id, name, provider, capabilities."""
    cards = [model_registry.get(model_id) for model_id in model_ids]
    names = [card["name"] for card in cards]
    providers = [_PROVIDER_LABELS.get(card["provider"], card["provider"]) for card in cards]

    id_width = column_width(model_ids)
    name_width = column_width(names)
    provider_width = column_width(providers)

    capabilities = [", ".join(card["capabilities"]) for card in cards]
    caps_width = column_width(capabilities)

    # Rows must not wrap: the selector redraws by counting lines.
    # On a narrow window the least informative columns are dropped first.
    columns = shutil.get_terminal_size(fallback=(80, 24)).columns
    room = columns - 6   # selector's own "  <marker> " gutter, plus a margin
    show_caps = id_width + name_width + provider_width + caps_width + 6 <= room
    show_provider = id_width + name_width + provider_width + 4 <= room
    if not show_provider:
        name_width = max(12, room - id_width - 2)

    labels = []
    for model_id, name, provider, caps in zip(model_ids, names, providers, capabilities):
        cells = [model_id.ljust(id_width), name.ljust(name_width)[:name_width]]
        if show_provider:
            cells.append(provider.ljust(provider_width))
        if show_caps:
            cells.append(caps.ljust(caps_width))
        # Plain, uniformly padded text: the selector paints the selected row in reverse video.
        labels.append("  ".join(cells))
    return labels


def _pick_model(session: Session, prompt: str, local_only: bool = False) -> str | None:
    """Arrow-key model picker: the list IS the selector, so '/models' no
    longer needs a paired '/models switch <id>' to act on what it just
    printed. Returns the chosen id, or None if the user cancelled (Ctrl-C /
    EOF), which must leave the session exactly as it was."""
    model_ids = [m for m in _ordered_model_ids()
                 if not local_only or model_registry.get(m)["provider"] == "llama_cpp"]
    if not model_ids:
        print(f"{C_WARN}No models are registered — see docs/configure-models.md.{C_RESET}\n")
        return None
    try:
        return select_one(prompt, model_ids, session.current_model_id,
                          labels=_model_row_labels(model_ids))
    except (KeyboardInterrupt, EOFError):
        print(f"\n{C_DIM}Cancelled — still on '{session.current_model_id}'.{C_RESET}\n")
        return None


def _print_model_card(model_id: str):
    try:
        card = model_registry.get(model_id)
    except ValueError as e:
        print(f"{C_WARN}{e}{C_RESET}\n")
        return
    fields = [
        (field.replace("_", " "), "—" if card[field] is None else str(card[field]))
        for field in ("id", "family", "parameters", "quantization", "context_length", "provider")
    ]
    fields.append(("capabilities", ", ".join(card["capabilities"])))
    fields += [(field, str(card[field])) for field in ("license", "source", "description")]
    if card["provider"] == "llama_cpp":
        fields.append(("weights path", card["path"]))
    else:
        cfg = card["provider_config"]
        fields += [
            ("base url", cfg["base_url"]),
            ("model name", cfg["model_name"]),
            ("api key", _api_key_state(cfg["api_key_env"])),
        ]
        limits = card.get("rate_limits") or {}
        if limits:
            fields.append(("rate limits", rate_limits_line(limits)))
    print_heading(card["name"])
    print_fields(fields)
    print()


def _switch_model(session: Session, requested_id: str, make_default: bool = False):
    """Loads `requested_id` (the network mode follows the model: local is offline, an API
    model is online) and optionally persists it as the startup default."""
    try:
        card = model_registry.get(requested_id)
    except ValueError as e:
        print(f"{C_WARN}{e}{C_RESET}\n")
        return
    if make_default and card["provider"] != "llama_cpp":
        print(f"{C_WARN}Tuffy always starts offline, so the startup default must be a local model.{C_RESET}\n")
        return

    was_offline = netmode.is_offline()
    if requested_id == session.current_model_id:
        print(f"{C_DIM}Model '{requested_id}' is already active.{C_RESET}\n")
    else:
        try:
            session.switch_model(requested_id)
        except Exception as e:
            print(f"{C_WARN}Couldn't switch to '{requested_id}': {e}{C_RESET}")
            print(f"{C_DIM}Staying on '{session.current_model_id}'.{C_RESET}\n")
            return
        print(f"{C_SUCCESS}Switched to model '{requested_id}'.{C_RESET}")
        if was_offline != netmode.is_offline():
            state = "offline (local model)" if netmode.is_offline() else "online (API model)"
            print(f"{C_DIM}Now {state}: web tools are {'off' if netmode.is_offline() else 'on'}.{C_RESET}")
        print()

    if make_default:
        set_default_model(requested_id)
        print(f"{C_SUCCESS}'{requested_id}' is now the startup model.{C_RESET}\n")


def cmd_models(session: Session, arg: str):
    """'/models' picks a model with the arrow keys; 'default' and 'info' take
    an optional id and otherwise pick one the same way.
    """
    arg = arg.strip()

    if not arg:
        chosen = _pick_model(session, "Select a model — ↑/↓ to move, Enter to load, Esc to cancel:")
        if chosen:
            _switch_model(session, chosen)
        return

    keyword, _, rest = arg.partition(" ")
    keyword = keyword.lower()
    rest = rest.strip()

    if keyword == "info":
        model_id = rest or _pick_model(session, "Which model's card? — ↑/↓, Enter to show, Esc to cancel:")
        if model_id:
            _print_model_card(model_id)
        return

    if keyword == "default":
        model_id = rest or _pick_model(session, "Select the startup model — ↑/↓, Enter to set, Esc to cancel:", local_only=True)
        if model_id:
            _switch_model(session, model_id, make_default=True)
        return

    if keyword == "switch":
        model_id = rest or _pick_model(session, "Select a model — ↑/↓ to move, Enter to load, Esc to cancel:")
        if model_id:
            _switch_model(session, model_id)
        return

    _switch_model(session, arg)


# --- /image ------------------------------------------------------------

def cmd_image(session: Session, image_path: str):
    if not image_path:
        print(f"{C_DIM}Usage: /image <path-to-image>{C_RESET}\n")
        return
    if not session.agent.supports_vision:
        print(f"{C_DIM}Model '{session.current_model_id}' has no vision capability. Switch models with /models switch <id>.{C_RESET}\n")
        return
    try:
        session.pending_image_data_uri = encode_image_to_data_uri(image_path)
    except PermissionError:
        print(
            f"{C_DIM}macOS blocked access to '{image_path}'. Grant your terminal "
            f"access in System Settings → Privacy & Security → Files and Folders "
            f"(or Full Disk Access), or move the file somewhere accessible.{C_RESET}\n"
        )
        return
    except (ValueError, OSError) as e:
        print(f"{C_DIM}Couldn't load image: {e}{C_RESET}\n")
        return
    print(f"{C_SUCCESS}Image loaded — it will be attached to your next message.{C_RESET}\n")


# --- /tools / /skills ------------------------------------------------------

def _one_line(text, limit: int = 100) -> str:
    """Collapses whitespace and ellipsizes, so a value can share a padded row.

    Stored episodic chunks are whole exchanges - newlines, markdown lists and
    all - and printing one raw into a two-column row spills every line after
    the first into the name column, wrecking the alignment for the entire
    block. '/memory search' is a locator, not a reader: it says which memory
    matched, and the conversation itself is where the full text belongs."""
    collapsed = " ".join(str(text).split())
    if len(collapsed) > limit:
        collapsed = collapsed[: limit - 1].rstrip() + "…"
    return collapsed


def _summarize(description: str, limit: int = 100) -> str:
    """First sentence of a tool description, for listings.

    Tool descriptions are written for the model, not for this listing: several
    run to five or six sentences of calling guidance, which wrapped across
    three terminal rows each and buried the name column no matter how neatly
    it was padded. The full text is still one '/tools'-adjacent question away
    (the model gets all of it; nothing is lost from the agent's side)."""
    text = " ".join(description.split())
    # Split on ".!?" only when what follows starts a new sentence (whitespace
    # then a capital), so "(e.g. 'in 10 days')" and "U.S. English" stay whole
    # instead of being cut at an abbreviation's period.
    return _one_line(re.split(r"(?<=[.!?])\s+(?=[A-Z])", text, maxsplit=1)[0], limit)


def cmd_tools(session: Session):
    print(f"{C_DIM}Tools the agent can call:{C_RESET}")
    groups = registry.tools_by_group()
    # One name column across every group, same reasoning as /help and
    # /models: the groups are one list, split by heading, not separate lists.
    width = column_width(
        schema["function"]["name"] for _group, schemas in groups for schema in schemas
    )
    for group, schemas in groups:
        print_heading(group_title(group))
        print_rows(
            ((schema["function"]["name"], _summarize(schema["function"]["description"]))
             for schema in schemas),
            width=width,
        )
    print()


def cmd_skills(session: Session):
    skills = list_skills()
    if not skills:
        print(f"{C_DIM}No skills installed. Drop a folder with a SKILL.md into ~/.tuffy/skills/<name>/ and restart.{C_RESET}\n")
        return
    print_heading("Installed skills", "~/.tuffy/skills/<name>/")
    print_rows((name, info["description"]) for name, info in skills.items())
    print()


# --- /mcp --------------------------------------------------------------

def cmd_mcp(session: Session, arg: str = ""):
    arg = arg.strip()
    if arg.startswith("add"):
        _cmd_mcp_add(arg[len("add"):].strip())
        return
    if arg.startswith("remove"):
        _cmd_mcp_remove(arg[len("remove"):].strip())
        return

    servers = connected_servers()
    if not servers:
        print(
            f"{C_DIM}No MCP servers connected. Run '/mcp add <github-url>' to add one "
            f"automatically, or create {MCP_CONFIG_PATH} by hand — "
            f"see docs/configure-mcp.md for the config shape and examples.{C_RESET}\n"
        )
        return

    print(f"{C_DIM}Connected MCP servers:{C_RESET}")
    mcp_groups = [(g, s) for g, s in registry.tools_by_group() if g.startswith("mcp:")]
    width = column_width(
        schema["function"]["name"] for _group, schemas in mcp_groups for schema in schemas
    )
    for group, schemas in mcp_groups:
        print_heading(group[len("mcp:"):], f"{len(schemas)} tool(s)")
        print_rows(
            ((schema["function"]["name"], _summarize(schema["function"]["description"]))
             for schema in schemas),
            width=width,
        )
    print()


def _cmd_mcp_add(arg: str):
    if not arg:
        print(f"{C_WARN}Usage: /mcp add <github-url> [name]{C_RESET}\n")
        return
    parts = arg.split()
    github_url = parts[0]
    custom_name = parts[1] if len(parts) > 1 else None

    print(f"{C_DIM}Resolving '{github_url}'...{C_RESET}")
    try:
        config = resolve_server_config(github_url, name=custom_name)
    except MCPInstallError as e:
        print(f"{C_WARN}{e}{C_RESET}\n")
        return

    try:
        append_server_config(config)
    except MCPInstallError as e:
        print(f"{C_WARN}{e}{C_RESET}\n")
        return

    print(
        f"{C_SUCCESS}Added '{config['name']}' to {MCP_CONFIG_PATH} "
        f"({config['command']} {' '.join(config['args'])}).{C_RESET}"
    )

    print(f"{C_DIM}Connecting now...{C_RESET}")
    try:
        connect_one_server(config)
    except Exception as e:
        print(
            f"{C_WARN}Saved to config but couldn't connect this session: {e}{C_RESET}\n"
            f"{C_DIM}It will be retried automatically next time Tuffy starts.{C_RESET}\n"
        )
        return
    print(f"{C_SUCCESS}Connected — its tools are available now, no restart needed. Run /mcp to see them.{C_RESET}\n")


def _cmd_mcp_remove(name: str):
    if not name:
        print(f"{C_WARN}Usage: /mcp remove <name>{C_RESET}\n")
        return

    was_in_config = remove_server_config(name)
    was_connected = disconnect_server(name)
    removed_tools = registry.unregister_group(f"mcp:{name}")

    if not was_in_config and not was_connected:
        print(f"{C_WARN}No MCP server named '{name}' found (checked both {MCP_CONFIG_PATH} and this session's live connections).{C_RESET}\n")
        return

    parts = []
    if was_in_config:
        parts.append(f"removed from {MCP_CONFIG_PATH}")
    if was_connected:
        parts.append("disconnected")
    if removed_tools:
        parts.append(f"{len(removed_tools)} tool(s) unregistered")
    print(f"{C_SUCCESS}'{name}': {', '.join(parts)}.{C_RESET}\n")


# --- /status -------------------------------------------------------------

def cmd_status(session: Session):
    card = model_registry.get(session.current_model_id)
    vision = "yes" if session.agent.supports_vision else "no"
    turns = sum(1 for m in session.messages if m["role"] == "user")
    used_tokens = estimate_tokens(session.messages)
    context_length = card.get("context_length")
    if context_length:
        pct = used_tokens / context_length * 100
        context_used = f"~{used_tokens:,} / {context_length:,} tok {C_DIM}({pct:.1f}%, estimated){C_RESET}"
    else:
        context_used = f"~{used_tokens:,} tok {C_DIM}(estimated; model has no declared max){C_RESET}"

    fields = [
        ("model", f"{card['name']} {C_DIM}({session.current_model_id}){C_RESET}"),
        ("provider", card["provider"]),
        ("network", netmode.get_mode()),
        ("vision", vision),
        ("turns so far", str(turns)),
        ("pending image", "yes" if session.pending_image_data_uri else "no"),
        ("recent health", session.health.summary()),
        ("context used", context_used),
    ]
    limits = card.get("rate_limits") or {}
    if limits:
        fields.append(("rate limits", rate_limits_line(limits)))
    print_heading("Session status")
    print_fields(fields)
    print()


# --- /trace ------------------------------------------------------------

def cmd_trace(session: Session, arg: str = ""):
    arg = arg.strip().lower()
    if arg not in ("", "on", "off"):
        print(f"{C_WARN}Usage: /trace [on|off]{C_RESET}\n")
        return
    session.trace = (arg == "on") if arg else not session.trace
    state = "full tool-call details" if session.trace else "one-line tool summaries"
    print(f"{C_SUCCESS}Trace {'on' if session.trace else 'off'}: showing {state}.{C_RESET}\n")


# --- dispatch ----------------------------------------------------------

# Every slash command in one place: dispatch, tab completion and "did you mean"
# all read this. /exit, /quit and /mode are handled by the REPL (src/cli/repl.py).
COMMANDS = {
    "/new": lambda s, a: cmd_new(s),
    "/clear": lambda s, a: cmd_clear(s),
    "/help": lambda s, a: cmd_help(s),
    "/purge": lambda s, a: cmd_purge(s),
    "/memory": cmd_memory,
    "/status": lambda s, a: cmd_status(s),
    "/models": cmd_models,
    "/image": cmd_image,
    "/tools": lambda s, a: cmd_tools(s),
    "/skills": lambda s, a: cmd_skills(s),
    "/mcp": cmd_mcp,
    "/trace": cmd_trace,
}
REPL_COMMANDS = ("/exit", "/quit", "/mode")
SLASH_COMMANDS = sorted([*COMMANDS, *REPL_COMMANDS])


def suggest_command(typed: str) -> str | None:
    """The closest known command to a mistyped one, if any is close enough."""
    close = difflib.get_close_matches(typed.lower(), SLASH_COMMANDS, n=1, cutoff=0.6)
    return close[0] if close else None


def handle_command(session: Session, stripped: str) -> str:
    """Returns 'exit', 'handled', or 'unhandled' (caller decides what to do
    with an unrecognized command)."""
    name, _, arg = stripped.partition(" ")
    name = name.lower()
    if name in ("/exit", "/quit"):
        return "exit"
    handler = COMMANDS.get(name)
    if handler is None:
        return "unhandled"
    handler(session, arg.strip())
    return "handled"
