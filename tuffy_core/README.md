# tuffy_core

This package is the **public API surface** for external consumers (e.g., frontend backends like `tuffy-ui/backend` or third-party orchestrators). 

Everything inside the `src/` directory is internal implementation detail. **`tuffy_core` is the only officially supported import path from outside this repository.**

---

## High-Level Purpose

Rather than introducing new dependencies, `tuffy_core` acts as a thin wrapper around the underlying engine and CLI machinery (e.g., `src.cli.session.Session`, `src.engine.turn_engine`, `src.voice`). It exposes clean, structured API objects and returns standard Python datatypes (lists, dicts, iterators of events) instead of formatting and printing to `stdout`.

---

## Key Exports

`tuffy_core` exports the following public classes and helper functions:

### 1. Session & Execution
* **`create_session(model_id: str = None) -> AgentSession`**: Instantiates and returns a ready-to-use session. This handles loading model configs, initializing/attaching the Elastimem database, and computing token budgets.
* **`AgentSession`**: A thin proxy representing the active chat. Exposes methods to run commands, fetch status snapshots, stage image attachments, switch models, and query MCP servers.
* **`run_turn_stream(session: AgentSession, text: str) -> Iterator[TurnEvent]`**: Streams execution events (Thoughts, ToolCalls, Observations, streamed tokens) of a single turn. Callers iterate over this to feed live updates (e.g., to a WebSocket stream).

### 2. Inspecting Registries & Capabilities
* **`list_tools()`**: Returns a list of all registered tools (native, MCP, or skill-based).
* **`list_skills()`**: Returns a list of all installed skill capability packs.
* **`skill_detail(name: str)`**: One skill's full detail, including whether it ships its own `tools.py`/`mcp.json`. Raises `ValueError` if `name` isn't installed.
* **`list_models()`**: Returns all registered local and API model cards.
* **`model_info(model_id: str)`**: One model's full card (license, source, description, rate limits). Raises `ValueError` if `model_id` isn't registered.

### 3. Long-Term Memory
* **`memory_summary()`**: Returns database stats (number of facts, sessions, lessons, path, and size).
* **`memory_search(query: str)`**: Conducts a semantic recall query against the SQLite/Elastimem memory store.
* **`memory_facts()`**: Returns the current facts about the user as a `{key: value}` dict.
* **`memory_fact_history(key: str)`**: Version history for one fact key (value, valid-from timestamp, active/invalidated/archived status).
* **`memory_forget(key: str)`**: Tombstones a fact key (non-destructive). Returns whether a fact with that key was found.
* **`memory_quarantine(n: int = 20)`**: Recently rejected/quarantined automatic fact extractions.

### 4. Network Mode (online / offline)
Offline is enforced, not advisory. One word decides four unrelated things: which models may load,
which tools the model is even told exist, whether memory's embedder may download, and which TTS
engine `create_tts_engine()` returns.

* **`get_network_mode()`**: The live mode for this process, `"online"` or `"offline"`. This is the
  in-memory value everything reads during a session, which is not necessarily the persisted one.
* **`set_network_mode(mode, session=None)`**: Switches the mode and keeps everything it governs in
  step. Pass a live `session` to have the enforcement applied to it - going offline while an API
  model is active moves that session to `FALLBACK_MODEL`, because a network-dependent model in
  offline mode can only produce failing turns. Returns a dict reporting whether a switch happened
  (`model_switched`, `previous_model_id`, `active_model_id`, `embedder`). Raises `ValueError` on an
  unknown mode.
* **`network_info(session=None)`**: The dict form of `/network info` - everything the current mode
  controls, in one place, including which tools are disabled and whether semantic recall is live.

### 5. Settings
* **`get_default_model()` / `set_default_model(model_id)`**: Read and persist the default model for
  *future* sessions (what `/models default <id>` writes). Setting it does not switch any live
  session - use `AgentSession.switch_model()` for that. Raises `ValueError` on an unregistered id,
  so a UI cannot persist a default that would break every subsequent startup.
* **`embedder_status()`**: Whether memory's semantic recall is actually available, and where its
  model is cached. Worth checking because the failure is invisible: with no cached model and no
  network, `memory_search()` still answers, just from keyword search instead of embeddings.

### 6. Voice Services
* **`WhisperSTT`**: Speech-to-Text transcriber wrapper using local Whisper weights.
* **`PiperTTS`**: Local, on-device Text-to-Speech using Piper voices. The only engine available
  offline.
* **`MayaTTS`**: Maya Research's cloud Text-to-Speech, used online. Interface-identical to
  `PiperTTS` (`synthesize()` yields mono PCM16 chunks, plus `sample_rate`/`sample_width`/
  `channels`), so a caller can swap one for the other without touching its playback path. Needs
  `MAYA_API_KEY` in the environment or `.env`; raises `MayaTTSError` from the constructor if absent.
* **`create_tts_engine()`**: Returns the engine matching the live network mode - Piper when
  offline (Maya is never attempted), Maya when online with Piper as fallback. Never raises for a
  missing key. Re-call it after `set_network_mode()`: the engine is chosen at construction and does
  not follow later mode changes on its own.

---

## Lazy-Loading and Dependency Safety

Voice capability is treated as an optional feature. Heavy libraries (like `pywhispercpp` and `piper`) may not be installed on lightweight or text-only client environments.

To prevent `ImportError` when importing `tuffy_core`, **voice classes are designed with lazy imports**:
- Imports of `src.voice` packages are placed inside the constructor (`__init__`) and execution methods rather than at module scope.
- Text-only consumers can import `tuffy_core` and run chat sessions safely without any voice dependencies.
- If an environment tries to instantiate `WhisperSTT` or `PiperTTS` without having the voice packages installed, it will raise a clean `ImportError` at construction time.
