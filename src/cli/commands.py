"""Slash commands: one function per command, plus the dispatch table that
maps a typed command to its handler. Registering a new command means adding
a COMMANDS entry and a cmd_* function — main.py's input loop never needs to
change."""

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
from src.settings import set_network_mode
from src.skills.loader import list_skills
from src.vision import encode_image_to_data_uri
from src.cli.session import Session, estimate_tokens
from src.cli.display import (
    C_DIM, C_SUCCESS, C_WARN, C_RESET,
    column_width, print_fields, print_heading, print_rows,
    rate_limits_line, select_one,
)

# --- /help -------------------------------------------------------------

# Grouped by what a row acts on, and ordered within a group from the most
# used to the most drastic - so "/new" is the first thing read under Chat and
# "/purge" (which throws away everything the agent has learned) is the last.
# Memory has its own group rather than sitting under Chat: those rows act on
# the long-term store, which outlives every conversation. Same for Network,
# which decides what the whole session may reach.
_HELP_SECTIONS = [
    ("Chat", [
        ("/new", "start a fresh conversation (keeps long-term memory)"),
        ("/clear", "wipe the current conversation history (keeps long-term memory)"),
        ("/image <path>", "attach an image to your next message (vision models only)"),
        ("/mode [text|voice]", "show or switch input mode (text or voice)"),
    ]),
    ("Models", [
        ("/models", "pick the active model with ↑/↓ and Enter"),
        ("/models default", "pick a model and remember it as the startup default"),
        ("/models info", "show a model's full card (capabilities, context, endpoint)"),
    ]),
    ("Network", [
        ("/network [online|offline]", "show or switch network mode (offline restricts to local models, disables web tools)"),
        ("/network info", "what the current mode controls: models, credentials, tools, memory embedder, voice"),
    ]),
    ("Memory", [
        ("/memory", "show summary, facts, sessions, and lessons from memory"),
        ("/memory search <query>", "search past conversations and facts"),
        ("/memory facts <key>", "show the full version history of one fact key"),
        ("/memory quarantine", "show recently rejected/quarantined auto-extractions"),
        ("/memory forget <key>", "forget one fact key (non-destructive tombstone)"),
        ("/purge", "wipe the long-term memory database (archives the old one first)"),
    ]),
    ("Inspect", [
        ("/status", "active model, vision support, turn count, context use, turn health"),
        ("/tools", "list every tool the agent can call, grouped by domain"),
        ("/skills", "list installed skills (drop new ones in ./.tuffy/skills/<name>/)"),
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
        
        profile = memory.mem.profile
        print_heading("Memory store")
        print_fields([
            ("tier", profile.tier.name),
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

        clusters = memory.mem.clusters()
        if clusters:
            print_heading("Knowledge graph clusters")
            print_rows(
                (
                    cluster.get("label") or f"cluster {cluster['cluster_id']}",
                    _one_line(", ".join(cluster["members"][:8]), 120),
                )
                for cluster in clusters[:10]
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
        hits = memory.mem.recall(subarg)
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
        history = memory.mem.fact_history(subarg)
        print_heading(f"Fact history: '{subarg}'")
        if not history:
            print(f"  {C_DIM}No fact found with key '{subarg}'.{C_RESET}")
        print_rows(
            (
                (
                    f"[{fact.valid_from}]",
                    f"{fact.value} {C_DIM}("
                    f"{'archived' if fact.archived else ('invalidated' if fact.invalidated_at else 'active')}"
                    f"){C_RESET}",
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
            
    elif subcmd == "quarantine":
        entries = memory.mem.quarantine_entries(20)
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
        print(f"{C_WARN}Unknown memory subcommand: {subcmd}. Use search, facts, forget, or quarantine.{C_RESET}\n")


# --- /models ---------------------------------------------------------------

_PROVIDER_LABELS = {
    "llama_cpp": "local (llama.cpp)",
    "anthropic": "Anthropic API",
    "openai_compatible": "OpenAI-compatible API",
}
# Display order: local first, then Claude (this codebase's primary API
# provider), then other OpenAI-compatible providers. Any provider not listed
# here (shouldn't happen - KNOWN_PROVIDERS is the source of truth) sorts last.
_PROVIDER_DISPLAY_ORDER = ["llama_cpp", "anthropic", "openai_compatible"]


def _api_key_state(api_key_env: str) -> str:
    """'<VAR> (set)' / '<VAR> (NOT SET)', resolved the way the providers
    themselves resolve a key: environment first, then a .env fallback (see
    src/llm/openai_compatible_provider._read_dotenv_key). Reading os.environ
    alone would report NOT SET for the very common case of a key that lives
    only in .env. Shared by '/models info' and '/network info' so the two
    can never disagree about the same key."""
    from src.llm.openai_compatible_provider import _read_dotenv_key

    present = bool(os.environ.get(api_key_env) or _read_dotenv_key(api_key_env))
    state = f"{C_SUCCESS}set{C_RESET}" if present else f"{C_WARN}NOT SET{C_RESET}"
    return f"{api_key_env} ({state})"


def _ordered_model_ids() -> list[str]:
    """Every registered model id, local first, then Anthropic, then other
    OpenAI-compatible providers, preserving registration order within each."""
    return sorted(
        model_registry.list_ids(),
        key=lambda model_id: _PROVIDER_DISPLAY_ORDER.index(model_registry.get(model_id)["provider"])
        if model_registry.get(model_id)["provider"] in _PROVIDER_DISPLAY_ORDER
        else len(_PROVIDER_DISPLAY_ORDER),
    )


def _model_row_labels(model_ids: list[str]) -> list[str]:
    """One padded line per model: id, name, provider, capabilities.

    Four columns instead of provider-grouped headings, because the picker
    below has to show every model as a single selectable line - a heading is
    not selectable, so grouping by heading would put unselectable rows in the
    middle of an arrow-key list. The provider moves into its own column,
    which reads the same way and stays uniform for every model.

    Widths come from the plain text, then the color is wrapped around the
    already-padded cell: ANSI codes are zero-width on screen but not to
    len(), so padding a pre-colored string mis-aligns every row that carries
    a different amount of markup.
    """
    cards = [model_registry.get(model_id) for model_id in model_ids]
    names = [card["name"] for card in cards]
    providers = [_PROVIDER_LABELS.get(card["provider"], card["provider"]) for card in cards]

    id_width = column_width(model_ids)
    name_width = column_width(names)
    provider_width = column_width(providers)

    capabilities = [", ".join(card["capabilities"]) for card in cards]
    caps_width = column_width(capabilities)

    # Rows must not wrap: the selector redraws by counting lines (see
    # select_one), so one wrapped row throws off every later frame's clear and
    # smears the list across the terminal. On a narrow window the least
    # informative column goes first - capabilities, then provider - rather
    # than letting the whole thing wrap.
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
        # Plain text, no color of its own, and padded to a uniform length
        # rather than right-stripped: the selector paints the highlighted row
        # in reverse video, which only reads as a bar if every row is the same
        # width, and any color baked in here would fight the dim it applies to
        # the rows that aren't selected.
        labels.append("  ".join(cells))
    return labels


def _pick_model(session: Session, prompt: str) -> str | None:
    """Arrow-key model picker: the list IS the selector, so '/models' no
    longer needs a paired '/models switch <id>' to act on what it just
    printed. Returns the chosen id, or None if the user cancelled (Ctrl-C /
    EOF), which must leave the session exactly as it was."""
    model_ids = _ordered_model_ids()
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
    """Loads `requested_id`, following the network mode where the model
    requires it, and (optionally) persists it as the startup default."""
    try:
        card = model_registry.get(requested_id)
    except ValueError as e:
        print(f"{C_WARN}{e}{C_RESET}\n")
        return

    # The model decides the network mode, not the other way around: asking
    # for an API model IS asking to be online, so switch the mode instead of
    # refusing the switch and making the user type '/network online' first.
    # Only this direction is implied — a local model works perfectly well
    # online (it's the default startup combination), so picking one never
    # forces offline.
    network_followed_model = netmode.is_offline() and card["provider"] != "llama_cpp"
    if network_followed_model:
        apply_network_mode("online")

    if requested_id == session.current_model_id:
        print(f"{C_DIM}Model '{requested_id}' is already active.{C_RESET}\n")
    else:
        try:
            session.switch_model(requested_id)
        except Exception as e:
            if network_followed_model:
                # The mode was only changed to serve a switch that didn't
                # happen — leaving it online would silently re-enable web
                # tools and API models for a session still running the same
                # local model the user was offline with.
                apply_network_mode("offline")
                print(f"{C_DIM}Stayed in offline mode.{C_RESET}")
            print(f"{C_WARN}Couldn't switch to '{requested_id}': {e}{C_RESET}")
            print(f"{C_DIM}Staying on '{session.current_model_id}'.{C_RESET}\n")
            return
        print(f"{C_SUCCESS}Switched to model '{requested_id}'.{C_RESET}")
        if network_followed_model:
            print(
                f"{C_SUCCESS}Network mode followed: now online, since '{requested_id}' "
                f"is an API model.{C_RESET}"
            )
        print()

    if make_default:
        set_default_model(requested_id)
        print(f"{C_SUCCESS}'{requested_id}' is now the default model — it will load "
              f"automatically next time Tuffy starts.{C_RESET}\n")


def cmd_models(session: Session, arg: str):
    """'/models' picks a model with the arrow keys; 'default' and 'info' take
    an optional id and otherwise pick one the same way.

    A bare id ('/models <id>', '/models switch <id>') still works and is what
    the picker falls back to when stdin isn't a terminal (piped input, a
    script), but it is no longer the documented path - the picker shows the
    ids, so nothing has to be memorized or copied.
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
        model_id = rest or _pick_model(session, "Select the startup default — ↑/↓, Enter to set, Esc to cancel:")
        if model_id:
            _switch_model(session, model_id, make_default=True)
        return

    if keyword == "switch":
        model_id = rest or _pick_model(session, "Select a model — ↑/↓ to move, Enter to load, Esc to cancel:")
        if model_id:
            _switch_model(session, model_id)
        return

    _switch_model(session, arg)


# --- /network ------------------------------------------------------------

def apply_network_mode(mode: str) -> None:
    """Makes `mode` the live network mode: in-memory value, persisted
    setting, and memory's embedder policy.

    The single place those three are kept in step, because the mode is now
    changed from two directions — the user typing '/network <mode>', and a
    model switch implying one (see cmd_models: picking an API model means
    online). Callers own their own announcements; this function prints only
    what the embedder itself has to say (a first-run download line, or the
    'keyword search for now' notice when offline with nothing cached).
    """
    netmode.set_mode(mode)
    set_network_mode(mode)
    # Applied before the next turn can trigger the embedder lazily: going
    # offline gates its downloads off, going online lifts that gate and (if
    # it was never fetched) downloads it here, where a progress line is safe
    # to print - not mid-turn under the spinner. See src/embedder.py.
    from src import embedder
    embedder.prepare(
        offline=(mode == "offline"),
        announce=lambda line: print(f"{C_DIM}{line}{C_RESET}"),
    )


def cmd_network(session: Session, arg: str):
    from src.models import FALLBACK_MODEL

    arg = arg.strip().lower()
    if not arg:
        print(f"{C_DIM}Current network mode: {netmode.get_mode()}. Use '/network online', "
              f"'/network offline', or '/network info'.{C_RESET}\n")
        return

    if arg == "info":
        cmd_network_info(session)
        return

    if arg not in ("online", "offline"):
        print(f"{C_DIM}Unknown mode: {arg}. Use '/network online', '/network offline', or '/network info'.{C_RESET}\n")
        return

    if arg == netmode.get_mode():
        print(f"{C_DIM}Already in {arg} mode.{C_RESET}\n")
        return

    apply_network_mode(arg)

    if arg == "offline":
        previous_model_id = session.current_model_id
        card = model_registry.get(previous_model_id)
        if card["provider"] != "llama_cpp":
            try:
                session.switch_model(FALLBACK_MODEL)
                print(
                    f"{C_SUCCESS}Switched to offline mode — moved to local model "
                    f"'{FALLBACK_MODEL}' since '{previous_model_id}' needs the network.{C_RESET}\n"
                )
                return
            except Exception as e:
                print(f"{C_WARN}Switched to offline mode, but couldn't load local fallback model: {e}{C_RESET}\n")
                return
        print(f"{C_SUCCESS}Switched to offline mode.{C_RESET}\n")
    else:
        print(
            f"{C_SUCCESS}Switched to online mode. Current model '{session.current_model_id}' "
            f"still active — use '/models switch <id>' to pick an API model if you want one.{C_RESET}\n"
        )


def cmd_network_info(session: Session):
    """Everything the current network mode actually controls, in one place.

    'online'/'offline' is a single word that silently decides four unrelated
    things — which models may load, which tools the model is even told
    exist, whether memory's embedder may download, and which TTS voice the
    voice CLI uses. Each was previously only discoverable by triggering it.
    """
    from src import embedder
    from src.models import FALLBACK_MODEL
    from src.settings import get_network_mode
    from src.tools.research import OFFLINE_UNAVAILABLE_TOOLS

    mode = netmode.get_mode()
    offline = netmode.is_offline()
    persisted = get_network_mode() or "(none yet)"
    card = model_registry.get(session.current_model_id)
    is_local_model = card["provider"] == "llama_cpp"

    mode_color = C_WARN if offline else C_SUCCESS

    network_fields = [
        ("current mode", f"{mode_color}{mode}{C_RESET}"),
        ("persisted", f"{persisted} {C_DIM}(restored at next startup){C_RESET}"),
        ("switch with", "/network online | /network offline"),
    ]

    model_fields = [
        ("active model", f"{session.current_model_id} {C_DIM}({'local' if is_local_model else 'API'}, "
                         f"provider: {card['provider']}){C_RESET}"),
    ]
    if not is_local_model:
        # A key being present says nothing about it being valid — that only
        # shows up as a 401 on the first turn — so the row stays honest about
        # what was actually checked.
        model_fields.append((
            "credentials",
            f"{_api_key_state(card['provider_config']['api_key_env'])} "
            f"{C_DIM}— validity is only known once a request is sent{C_RESET}",
        ))
    if offline:
        model_fields += [
            ("API models", "blocked — switching to one turns this session online automatically"),
            ("going online", "keeps this model; use '/models switch <id>' to pick an API model"),
        ]
    else:
        model_fields += [
            ("API models", "allowed"),
            ("going offline", "keeps this model" if is_local_model
             else f"falls back to local '{FALLBACK_MODEL}' (this one needs the network)"),
        ]

    network_tools = ", ".join(sorted(OFFLINE_UNAVAILABLE_TOOLS))
    tool_fields = [(
        "network tools",
        f"{network_tools} — "
        + ("hidden from the model and refused if called" if offline else "available"),
    )]

    # Semantic recall quality depends on this model being present; when it
    # isn't, elastimem falls back to FTS5/keyword search and says nothing.
    if embedder.is_ready():
        embedder_status = f"{C_SUCCESS}loaded — semantic recall active{C_RESET}"
    elif embedder.is_downloaded():
        embedder_status = "downloaded, loads on first use"
    else:
        embedder_status = f"{C_WARN}not downloaded — memory uses keyword search{C_RESET}"
    embedder_fields = [
        ("status", embedder_status),
        ("model", "BAAI/bge-small-en-v1.5 (~67MB, ONNX via fastembed)"),
        ("cache", embedder.cache_dir()),
        ("downloads", "blocked while offline" if offline else "allowed"),
    ]

    voice_fields = [
        ("text-to-speech", "Piper (local)" if offline else "Maya (hosted), Piper when offline"),
    ]

    blocks = [
        ("Network mode", network_fields),
        ("Models", model_fields),
        ("Tools", tool_fields),
        ("Memory embedder", embedder_fields),
        ("Voice", voice_fields),
    ]
    # One label column for all five blocks: this command exists to be read
    # top to bottom as a single report, so the values must line up across
    # blocks and not restart at a new indent under every heading.
    width = column_width(label for _title, fields in blocks for label, _value in fields)
    for title, fields in blocks:
        print_heading(title)
        print_fields(fields, width=width)
    print()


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
        print(f"{C_DIM}No skills installed. Drop a folder with a SKILL.md into ./.tuffy/skills/<name>/ and restart.{C_RESET}\n")
        return
    print_heading("Installed skills", "./.tuffy/skills/<name>/")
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


# --- dispatch ----------------------------------------------------------

def handle_command(session: Session, stripped: str) -> str:
    """Returns 'exit', 'handled', or 'unhandled' (caller decides what to do
    with an unrecognized command)."""
    command = stripped.lower()

    if command in ("/exit", "/quit"):
        return "exit"

    if command == "/new":
        cmd_new(session)
        return "handled"

    if command == "/clear":
        cmd_clear(session)
        return "handled"

    if command == "/help":
        cmd_help(session)
        return "handled"

    if command == "/purge":
        cmd_purge(session)
        return "handled"

    if command == "/memory" or stripped.lower().startswith("/memory "):
        cmd_memory(session, stripped[len("/memory"):].strip())
        return "handled"

    if command == "/status":
        cmd_status(session)
        return "handled"

    if command == "/models" or command.startswith("/models "):
        cmd_models(session, stripped[len("/models"):].strip())
        return "handled"

    if command == "/network" or command.startswith("/network "):
        cmd_network(session, stripped[len("/network"):].strip())
        return "handled"

    if command == "/image" or command.startswith("/image "):
        cmd_image(session, stripped[len("/image"):].strip())
        return "handled"

    if command == "/tools":
        cmd_tools(session)
        return "handled"

    if command == "/skills":
        cmd_skills(session)
        return "handled"

    if command == "/mcp" or command.startswith("/mcp "):
        cmd_mcp(session, stripped[len("/mcp"):].strip())
        return "handled"

    return "unhandled"
