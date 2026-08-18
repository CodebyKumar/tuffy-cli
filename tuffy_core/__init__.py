"""Public package surface for external consumers (e.g. tuffy-ui/backend).

Everything under src/ is internal — this is the only supported import path
from outside the tuffy-cli repo:

    from tuffy_core import create_session, AgentSession, run_turn_stream

No new dependencies are introduced here; this module only wraps existing
src.cli.session.Session / src.cli.turn / src.engine.turn_engine machinery
that main.py already assembles ad hoc for the terminal.
"""

import logging
from typing import Iterator, Optional

from src.engine.events import TurnEvent

import src.tools  # noqa: F401 - registers tools (editing/coding/research/system) as a side effect of import
import src.memory as _memory_module  # noqa: F401 - registers the 'remember' tool
import src.skills  # noqa: F401 - registers the read_skill tool

_log = logging.getLogger("tuffy_core")

_discovery_done = False


def _ensure_skills_and_mcp_discovered() -> None:
    """Runs skill discovery and MCP server connection exactly once per
    process. main.py (the terminal entry point) does this at module import
    time before its first system prompt is built; any other consumer that
    imports tuffy_core directly (e.g. tuffy-ui/backend) never executes
    main.py, so without this, skills and MCP servers configured in
    ./.tuffy/ would silently never load for that consumer — same tools
    registry, same config files, just never triggered. Called from
    create_session() so it always runs before the first session exists."""
    global _discovery_done
    if _discovery_done:
        return
    from src.skills.loader import discover_skills, mcp_configs_from_skills
    from src.tools.mcp_client import connect_mcp_servers

    discover_skills()
    connect_mcp_servers(extra_configs=mcp_configs_from_skills())
    _discovery_done = True

__all__ = [
    "create_session",
    "AgentSession",
    "run_turn_stream",
    "list_tools",
    "memory_summary",
    "memory_search",
    "memory_facts",
    "memory_fact_history",
    "memory_forget",
    "memory_quarantine",
    "list_skills",
    "skill_detail",
    "list_models",
    "model_info",
    "get_default_model",
    "set_default_model",
    "get_network_mode",
    "set_network_mode",
    "network_info",
    "embedder_status",
    "WhisperSTT",
    "PiperTTS",
    "MayaTTS",
    "MayaTTSError",
    "create_tts_engine",
]


class AgentSession:
    """Thin public wrapper around src.cli.session.Session, exposing only
    what an external caller needs — not Session's internal fields
    (agent, pending_image_data_uri, captured_images, health)."""

    def __init__(self, session):
        self._session = session

    @property
    def history(self) -> list:
        """The live chat history list. Callers should treat this as
        read-only — run_turn_stream mutates the same underlying list as
        it streams, which is what lets tool-call scaffolding and the
        final answer land in history without a separate write-back step."""
        return self._session.messages

    def switch_model(self, model_id: str) -> None:
        self._session.switch_model(model_id)

    def run_command(self, text: str) -> dict:
        """Runs a slash command exactly as the terminal would
        (src/cli/commands.py's handle_command), capturing its stdout instead
        of printing to a real terminal - this is the single generic entry
        point a UI needs for the whole command set (/memory, /mcp, /models,
        /tools, /skills, /status, /purge, /new, /clear, /image, ...) rather
        than one bespoke REST endpoint per command. Returns
        {"output": str, "exit": bool} - "exit" is True for /exit or /quit,
        which the terminal handles by tearing down the process; a UI caller
        decides what that means for itself (e.g. ignore it, since a desktop
        app shouldn't quit just because the user typed /exit in a chat box).
        Raises ValueError if `text` isn't recognized as a slash command."""
        import contextlib
        import io
        import re

        from src.cli.commands import handle_command

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            result = handle_command(self._session, text.strip())
        if result == "unhandled":
            raise ValueError(f"Unknown command: {text}")
        # Strip ANSI color codes (src/cli/display.py's C_* constants) - they
        # style a real terminal, but a UI caller renders this text in HTML,
        # where raw escape sequences would show up as garbage characters.
        output = re.sub(r"\x1b\[[0-9;]*m", "", buf.getvalue())
        return {"output": output, "exit": result == "exit"}

    def system_message(self, context_plan=None) -> dict:
        return self._session.system_message(context_plan=context_plan)

    def attach_image(self, data_uri: str) -> None:
        """Stages an already-encoded image data URI to attach to the next
        user turn — same effect as the terminal's /image command
        (src/cli/commands.py's cmd_image), minus the file-path decode step
        since a UI caller already has the data URI (e.g. from a browser
        FileReader). Raises ValueError if the active model has no vision
        capability, matching cmd_image's own guard."""
        if not self._session.agent.supports_vision:
            raise ValueError(
                f"Model '{self._session.current_model_id}' has no vision capability."
            )
        self._session.pending_image_data_uri = data_uri

    @property
    def mcp_servers(self) -> list[dict]:
        """Connected MCP servers this session sees, as
        [{"name": str, "tool_count": int}, ...] - mirrors /mcp's listing."""
        from src.tools.registry import registry as tool_registry

        servers: dict[str, int] = {}
        for group, schemas in tool_registry.tools_by_group():
            if not group.startswith("mcp:"):
                continue
            servers[group[len("mcp:"):]] = len(schemas)
        return [{"name": name, "tool_count": count} for name, count in servers.items()]

    def status(self) -> dict:
        """Session status snapshot - mirrors /status's fields exactly
        (src/cli/commands.py's cmd_status), as a dict instead of print()s."""
        from src.cli.session import estimate_tokens
        from src.models.registry import registry as model_registry

        session = self._session
        card = model_registry.get(session.current_model_id)
        turns = sum(1 for m in session.messages if m["role"] == "user")
        used_tokens = estimate_tokens(session.messages)
        context_length = card.get("context_length")
        return {
            "active_model_id": session.current_model_id,
            "model_name": card["name"],
            "provider": card["provider"],
            "vision_enabled": session.agent.supports_vision,
            "turn_count": turns,
            "pending_image": bool(session.pending_image_data_uri),
            "recent_outcomes": session.health.recent_outcomes(),
            "used_tokens": used_tokens,
            "context_length": context_length,
            "context_usage_pct": (
                round(used_tokens / context_length * 100, 1) if context_length else None
            ),
        }

    def end(self) -> None:
        """Frees the loaded model and writes this session into episodic
        memory. Callers embedding tuffy in a longer-lived process (e.g. a
        backend server) must call this before process exit — see main.py's
        own shutdown path for why (llama.cpp's Metal static destructors)."""
        self._session.end()


def create_session(model_id: Optional[str] = None) -> AgentSession:
    """Builds a ready-to-use session: loads the given model (or the
    persisted/default model if none given), attaches it to Elastimem, and
    reconfigures Elastimem's token budget for it — the same sequence
    main.py performs inline at startup and Session.switch_model repeats on
    every model change.

    Unlike main.py's startup path, this does not silently fall back to a
    different model on failure — that's terminal UX policy, not core
    session construction. Callers here get a raised exception and decide
    their own fallback behavior, if any."""
    from src.models import DEFAULT_MODEL
    from src.settings import get_default_model
    from src.cli.session import Session
    from src.models.registry import registry as model_registry
    from src.prompts import build_system_prompt
    import src.memory as memory

    _ensure_skills_and_mcp_discovered()

    # Same reason main.py does this at startup: memory's embedder otherwise
    # loads (and downloads, once) inside the first turn's retrieval, so an
    # external consumer's first request would block on it with no way to
    # report progress. Logged rather than printed here — a backend has no
    # terminal to announce into. See src/embedder.py.
    from src import embedder, network_mode as netmode
    embedder.prepare(offline=netmode.is_offline(), announce=_log.info)

    resolved_model_id = model_id or get_default_model() or DEFAULT_MODEL
    session = Session(resolved_model_id)

    memory.attach_llm(session.agent.complete)
    model_card = model_registry.get(session.current_model_id)
    static_tokens = len(build_system_prompt(model_card=model_card)) // 4
    memory.reconfigure_for_model(model_card, static_prompt_tokens=static_tokens)

    return AgentSession(session)


def run_turn_stream(session: AgentSession, text: str) -> Iterator[TurnEvent]:
    """Runs one user turn against `session`, yielding each TurnEvent as it
    happens. Same history-trimming/health-tracking/memory-recording/
    rollback-on-failure behavior as the terminal's run_turn — this calls
    the exact same shared generator, just without stdout rendering."""
    from src.cli.turn import _run_turn_events

    yield from _run_turn_events(session._session, text)


def list_tools() -> list[dict]:
    """All registered tools grouped by category, as a flat list of
    {"name", "group", "description"} - mirrors /tools' CLI output
    (src/cli/commands.py's cmd_tools) without the print()s."""
    from src.tools.registry import registry as tool_registry

    tools = []
    for group, schemas in tool_registry.tools_by_group():
        for schema in schemas:
            fn = schema["function"]
            tools.append({"name": fn["name"], "group": group, "description": fn["description"]})
    return tools


def memory_summary() -> dict:
    """Long-term memory status - mirrors /memory's no-argument output
    (src/cli/commands.py's cmd_memory) as a dict."""
    import src.memory as memory

    stats = memory.mem.stats()
    profile = memory.mem.profile
    return {
        "tier": profile.tier.name,
        "fact_count": stats.get("facts", 0),
        "session_count": stats.get("sessions", 0),
        "lesson_count": stats.get("lessons", 0),
        "db_path": stats.get("path"),
        "db_size_bytes": stats.get("db_bytes", 0),
    }


def memory_search(query: str) -> list[dict]:
    """Semantic search over past conversations + facts - mirrors
    /memory search <query>'s output as a list of
    {"text", "kind", "date", "score"}."""
    import src.memory as memory

    hits = memory.mem.recall(query)
    return [
        {"text": hit.text, "kind": hit.kind, "date": hit.date, "score": hit.score}
        for hit in hits
    ]


def memory_facts() -> dict[str, str]:
    """Current facts about the user, key -> value - mirrors the "Facts about
    you" section of /memory's no-argument output."""
    import src.memory as memory

    return memory.mem.facts()


def memory_fact_history(key: str) -> list[dict]:
    """Version history for one fact key - mirrors /memory facts <key>'s
    output (src/cli/commands.py's cmd_memory, "facts" subcommand) as a list
    of {"value", "valid_from", "status"} ("active" | "invalidated" |
    "archived"), newest revision last."""
    import src.memory as memory

    history = memory.mem.fact_history(key)
    return [
        {
            "value": fact.value,
            "valid_from": fact.valid_from,
            "status": "archived" if fact.archived else ("invalidated" if fact.invalidated_at else "active"),
        }
        for fact in history
    ]


def memory_forget(key: str) -> bool:
    """Tombstones a fact key (non-destructive) - mirrors /memory forget <key>.
    Returns whether a fact with that key was found."""
    import src.memory as memory

    return memory.mem.forget(key)


def memory_quarantine(n: int = 20) -> list[dict]:
    """Recently rejected/quarantined auto-extractions - mirrors
    /memory quarantine's output as a list of
    {"ts", "key", "value", "reason", "source"}."""
    import src.memory as memory

    return memory.mem.quarantine_entries(n)


def list_skills() -> list[dict]:
    """Installed skills - mirrors /skills' output
    (src/cli/commands.py's cmd_skills) as a list of {"name", "description"}."""
    from src.skills.loader import list_skills as _list_skills

    return [
        {"name": name, "description": info["description"]}
        for name, info in _list_skills().items()
    ]


def skill_detail(name: str) -> dict:
    """One skill's full detail - mirrors list_skills() but also reports
    whether the skill ships its own tools.py or mcp.json, since /skills'
    plain listing doesn't distinguish a pure-guidance skill from one that
    extends the tool/MCP surface. Raises ValueError if `name` isn't
    installed."""
    import os
    from src.skills.loader import list_skills as _list_skills

    skills = _list_skills()
    if name not in skills:
        raise ValueError(f"Unknown skill: {name}")
    info = skills[name]
    return {
        "name": name,
        "description": info["description"],
        "has_tools": os.path.isfile(os.path.join(info["path"], "tools.py")),
        "has_mcp": os.path.isfile(os.path.join(info["path"], "mcp.json")),
    }


def list_models() -> list[dict]:
    """All available model cards (local + API) - mirrors /models' listing
    (src/cli/commands.py's cmd_models, no-argument branch)."""
    from src.models.registry import registry as model_registry

    return [model_registry.get(mid) for mid in model_registry.list_ids()]


def model_info(model_id: str) -> dict:
    """One model's full card - mirrors /models info <id>'s output
    (src/cli/commands.py's cmd_models, "info" branch), including rate
    limits for API-provider models. Raises ValueError if `model_id` isn't
    registered."""
    from src.models.registry import registry as model_registry

    return model_registry.get(model_id)


def get_default_model() -> Optional[str]:
    """The user's persisted default model id, or None if never set - mirrors
    what '/models default <id>' writes and what create_session() falls back
    through. Distinct from the *active* model, which is per-session and read
    from AgentSession.status()["active_model_id"]."""
    from src.settings import get_default_model as _get

    return _get()


def set_default_model(model_id: str) -> None:
    """Persists `model_id` as the default for future sessions - mirrors
    '/models default <id>'. Does NOT switch the active model of any live
    session; call AgentSession.switch_model() for that. Raises ValueError if
    `model_id` isn't registered, so a UI can't persist a default that would
    then fail every subsequent startup."""
    from src.models.registry import registry as model_registry
    from src.settings import set_default_model as _set

    model_registry.get(model_id)  # raises if unknown
    _set(model_id)


def get_network_mode() -> str:
    """The live network mode for this process, 'online' or 'offline'.

    This is the in-memory value everything actually reads during a session,
    which is not necessarily the persisted one (a UI may have changed mode
    mid-session without it having been saved yet, or never applied the
    persisted value at startup). network_info() reports both.
    """
    from src import network_mode as netmode

    return netmode.get_mode()


def set_network_mode(mode: str, session: Optional["AgentSession"] = None) -> dict:
    """Switches the live network mode and keeps everything it governs in
    step - the terminal's '/network online|offline', minus the print()s.

    Offline is enforced, not advisory: it decides which models may load,
    which tools the model is told exist, whether memory's embedder may
    download, and which TTS engine create_tts_engine() returns. Pass
    `session` to have that enforcement applied to a live session - going
    offline while an API model is active moves it to FALLBACK_MODEL, exactly
    as cmd_network does, because leaving a network-dependent model selected
    in offline mode is a turn that can only fail. Without `session` the mode
    still changes, but no running session is corrected.

    Returns {"mode", "previous_mode", "model_switched", "active_model_id",
    "previous_model_id", "embedder"} - "model_switched" is True only when a
    session was actually moved to the local fallback. Raises ValueError on an
    unknown mode.
    """
    from src import embedder, network_mode as netmode
    from src.models import FALLBACK_MODEL
    from src.models.registry import registry as model_registry
    from src.settings import set_network_mode as _persist

    previous_mode = netmode.get_mode()
    netmode.set_mode(mode)  # raises ValueError on anything but online/offline
    _persist(mode)

    # Same ordering rationale as cmd_network: apply the embedder's policy
    # before any turn can trigger it lazily. Logged, not printed - a backend
    # has no terminal to announce into (see create_session).
    embedder_state = embedder.prepare(offline=(mode == "offline"), announce=_log.info)

    result = {
        "mode": mode,
        "previous_mode": previous_mode,
        "model_switched": False,
        "active_model_id": None,
        "previous_model_id": None,
        "embedder": embedder_state,
    }

    if session is None:
        return result

    active_id = session._session.current_model_id
    result["active_model_id"] = active_id
    result["previous_model_id"] = active_id

    if mode == "offline" and model_registry.get(active_id)["provider"] != "llama_cpp":
        session.switch_model(FALLBACK_MODEL)
        result["model_switched"] = True
        result["active_model_id"] = session._session.current_model_id

    return result


def network_info(session: Optional["AgentSession"] = None) -> dict:
    """Everything the current network mode actually controls - the dict form
    of '/network info' (src/cli/commands.py's cmd_network_info).

    'online'/'offline' is one word that silently decides four unrelated
    things, each otherwise discoverable only by tripping over it. Pass
    `session` to include the active model's standing under the current mode.
    """
    from src import embedder, network_mode as netmode
    from src.models import FALLBACK_MODEL
    from src.models.registry import registry as model_registry
    from src.settings import get_network_mode as _persisted
    from src.tools.research import OFFLINE_UNAVAILABLE_TOOLS
    import src.memory as memory

    offline = netmode.is_offline()
    info = {
        "mode": netmode.get_mode(),
        "persisted": _persisted(),
        "models_allowed": "local only (llama_cpp)" if offline else "local + API",
        "local_fallback_model": FALLBACK_MODEL,
        "tools_disabled": sorted(OFFLINE_UNAVAILABLE_TOOLS) if offline else [],
        "embedder_may_download": not offline,
        # elastimem 0.2.0 split one embeddings flag into three. "Can this
        # search semantically right now?" is vector_recall_enabled (True at
        # every tier, over already-indexed chunks) AND an embedder actually
        # being wired - NOT embeddings_enabled, which only answers "may we
        # index new chunks?" and is False at LITE. See the 0.2.0 upgrade
        # notes. Falls back to the on-disk cache check if the store hasn't
        # exposed the flag (older pin).
        "semantic_recall": (
            getattr(memory.mem.profile, "vector_recall_enabled", True)
            and memory.mem.embed_fn is not None
        ),
        "indexing_new_chunks": getattr(
            memory.mem.profile, "embeddings_enabled", None
        ),
        "tts_engine": "piper (local)" if offline else "maya (cloud), piper fallback",
        "active_model_id": None,
        "active_model_allowed": None,
    }

    if session is not None:
        active_id = session._session.current_model_id
        is_local = model_registry.get(active_id)["provider"] == "llama_cpp"
        info["active_model_id"] = active_id
        info["active_model_allowed"] = is_local or not offline

    return info


def embedder_status() -> dict:
    """Whether memory's semantic recall is actually available, and where its
    model lives - the thing that silently decides whether memory_search() does
    embedding search or falls back to keyword search over FTS5.

    Worth exposing because the failure is invisible: with no cached model and
    no network, recall still answers, just worse. See src/embedder.py.
    """
    from src import embedder

    return {
        "downloaded": embedder.is_downloaded(),
        "loaded": embedder.is_ready(),
        "cache_dir": embedder.cache_dir(),
    }


class WhisperSTT:
    """Wrapper for Whisper Speech-to-Text, loaded lazily to avoid import errors
    if voice dependencies are not installed."""

    def __init__(self, model_name: str = "small.en"):
        from src.voice.stt import WhisperSTT as _WhisperSTT
        self._impl = _WhisperSTT(model_name)

    def transcribe(self, pcm) -> str:
        return self._impl.transcribe(pcm)


class PiperTTS:
    """Wrapper for Piper Text-to-Speech, loaded lazily to avoid import errors
    if voice dependencies are not installed. Runs entirely on-device, and is
    the only engine available in offline mode."""

    def __init__(self, voice_id: str = "en_US-lessac-medium"):
        from src.voice.tts import PiperTTS as _PiperTTS
        self._impl = _PiperTTS(voice_id)
        self.sample_rate = self._impl.sample_rate
        self.sample_width = self._impl.sample_width
        self.channels = self._impl.channels

    def synthesize(self, text: str):
        return self._impl.synthesize(text)


class MayaTTSError(RuntimeError):
    """Raised when MAYA_API_KEY is missing, or Maya's API can't be reached.
    Re-exported from src.voice.maya_tts so callers can catch it without
    importing from src/ - see create_tts_engine(), which handles it for you."""


class MayaTTS:
    """Wrapper for Maya Research's cloud Text-to-Speech, used for voice mode
    while online. Interface-identical to PiperTTS (synthesize() yields mono
    PCM16 chunks, plus sample_rate/sample_width/channels), so a caller can
    swap one for the other without touching its playback path.

    Needs MAYA_API_KEY in the environment or in .env at the repo root.
    Raises MayaTTSError from the constructor if it's absent - prefer
    create_tts_engine(), which falls back to Piper instead of raising."""

    def __init__(self, api_key=None, voice=None, language=None):
        from src.voice.maya_tts import MayaTTS as _MayaTTS, MayaTTSError as _Err
        try:
            self._impl = _MayaTTS(api_key=api_key, voice=voice, language=language)
        except _Err as e:
            raise MayaTTSError(str(e)) from e
        self.sample_rate = self._impl.sample_rate
        self.sample_width = self._impl.sample_width
        self.channels = self._impl.channels
        self.voice = self._impl.voice
        self.language = self._impl.language

    def synthesize(self, text: str):
        from src.voice.maya_tts import MayaTTSError as _Err
        try:
            yield from self._impl.synthesize(text)
        except _Err as e:
            raise MayaTTSError(str(e)) from e


def create_tts_engine():
    """Returns the TTS engine matching the live network mode - the same
    choice src/voice/tts_factory.py makes for the terminal, minus its
    print() on fallback (logged instead, for consumers with no terminal).

    Offline always yields Piper; Maya is never even attempted, matching how
    offline blocks API models and network tools. Online prefers Maya and
    falls back to Piper if MAYA_API_KEY is missing or the API is unreachable
    at construction time, so this never raises for a missing key.

    Re-call it after set_network_mode() - the engine is chosen once, at
    construction, and does not follow later mode changes on its own (this is
    what voice_cli.py does on a mid-session '/network' switch).
    """
    from src import network_mode as netmode

    if netmode.is_offline():
        return PiperTTS()

    try:
        return MayaTTS()
    except MayaTTSError as e:
        _log.info("Maya TTS unavailable (%s) - falling back to local Piper TTS.", e)
        return PiperTTS()
