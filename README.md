# Tuffy

Tuffy is a direct, capable personal AI agent. It can run fully offline on local model weights,
or switch to any OpenAI-compatible API model — same tools, same chat loop, same `/models`
command either way.

**Install (macOS and Linux):** [scripts/install.sh](https://raw.githubusercontent.com/CodebyKumar/tuffy-cli/main/scripts/install.sh)

```bash
curl -fsSL https://raw.githubusercontent.com/CodebyKumar/tuffy-cli/main/scripts/install.sh | bash
```

See [ARCHITECTURE.md](ARCHITECTURE.md) for the full design rationale, [src/README.md](src/README.md)
for a map of every package, and [docs/](docs/) for step-by-step configuration guides (models,
MCP servers, skills, tools). Most folders below have their own README with more detail.

---

## Features

- **Local or API models**: Run fully offline on local model weights, or switch to any
  OpenAI-wire-format API model from the `/models` picker — the model registry and chat loop treat
  both the same way. See [docs/configure-models.md](docs/configure-models.md).
- **Grouped tools**: Tools are organized by domain — Editing & Files, Coding & Execution,
  Research & Lookup, System, Memory — shown with headers in `/tools` and the system prompt.
- **Coding & editing**: `edit_file` for targeted changes (not just whole-file overwrites) and
  `run_python`/`run_shell` (sandboxed, allowlisted — no `git`, see
  [src/tools/README.md](src/tools/README.md)) for working on real code in the workspace.
- **Skills**: drop a folder with a `SKILL.md` into `~/.tuffy/skills/<name>/` to teach Tuffy how to
  approach a kind of task (optionally shipping its own tools or an MCP server to connect) — no
  core code changes needed. See `/skills` and [docs/configure-skills.md](docs/configure-skills.md).
- **MCP client**: connect any MCP server (filesystem, GitHub, browser, etc.) by listing it in
  `~/.tuffy/mcp.json` — its tools show up alongside Tuffy's native ones automatically. See `/mcp`
  and [docs/configure-mcp.md](docs/configure-mcp.md).
- **Categorized CLI**: `/help` groups commands by what they act on (Chat, Models, Memory,
  Inspect, Session) instead of one flat list; every command prints through the same
  layout helpers, so padding and color mean the same thing across all of them. `/status` shows the
  session state at a glance.
- **Offline first**: Tuffy always starts offline on a local model. Offline hides the
  network-dependent tools and blocks the memory embedder's download. Picking an API (Groq) model
  switches the session online, and picking a local model switches it back.
- **Clean chat with live traces**: colored step-by-step traces show thoughts, tool calls, and
  responses as they happen, with an animated status spinner while the agent works.
- **Voice Interactive Mode**: Run the CLI in full voice mode using local Whisper STT (Speech-to-Text) and Piper TTS (Text-to-Speech) for hands-free spoken conversations.
- **Long-term memory**: a SQLite-backed store (via the external Elastimem library) with facts,
  episodic recall, session summaries, and lessons learned, extracted by a background worker gated
  to stay off the foreground reply path. Semantic recall runs on a small local embedding model
  fetched once on first online run (~67MB, cached under `~/.cache/tuffy/fastembed`); offline with
  nothing cached, retrieval falls back to keyword search. See [docs/configuration.md](docs/configuration.md).

---

## Available Commands

Run `/help` inside Tuffy for the categorized list, or see
[docs/cli-reference.md](docs/cli-reference.md) for the same commands with full detail.

**Chat**
- `/new` - Start a fresh conversation, keeping long-term memory intact.
- `/clear` - Reset the conversation history (long-term memory is untouched — same as `/new`).
- `/image <path>` - Attach an image file to your next message (requires a vision model).
- `/mode [text|voice]` - View or switch interaction mode (text vs voice).

**Models**
- `/models` - Arrow-key picker: every model on one row (id, name, provider, capabilities); Enter
  loads the highlighted one. Replaces having to type an id.
- `/models default` - Pick a local model to start with next time (Tuffy always starts offline).
- `/models info` - Same picker, then print that model's full card (context length, license,
  endpoint, API-key state, rate limits).

**Memory**
- `/memory` - Show a summary of long-term memory (facts about you, recent sessions, lessons learned).
- `/memory search <query>` - Search past conversations and stored facts.
- `/memory facts <key>` - Full version history of one fact key.
- `/memory forget <key>` - Forget one fact key (a tombstone, not a hard delete).
- `/purge` - Wipe long-term memory: archives the memory database and starts a fresh one.

**Inspect**
- `/status` - Active model, vision support, turn count, estimated context usage, turn health, rate limits.
- `/tools` - List all tools the agent can call, grouped by domain.
- `/skills` - List installed skills (drop new ones in `~/.tuffy/skills/<name>/`).
- `/mcp` - List connected MCP servers and the tools they registered.
- `/mcp add <github-url>` / `/mcp remove <name>` - Add or remove an MCP server without hand-editing config.

**Session**
- `/help` - Show the full command list.
- `/exit` or `/quit` - Save session memory and close the program.

---

## Setup & Running

### Quick install (macOS and Linux)
```bash
curl -fsSL https://raw.githubusercontent.com/CodebyKumar/tuffy-cli/main/scripts/install.sh | bash
# or, from a checkout:
./scripts/install.sh
```
The installer sets up Python tooling (`uv`) and the dependencies, then asks how Tuffy should get
its language model: **download a local one** (Qwen3-VL 2B, ~1.5 GB, works offline), **use a Groq
API key** (stored in `~/.tuffy/.env`, readable only by you), **both**, or **skip**. It also
caches the memory embedding model and creates a `tuffy` command, so afterwards you just run
`tuffy`. Re-running it is safe. Everything can be answered up front for scripted installs:
`./scripts/install.sh --model local --voice --yes` (see `--help`). On a Jetson Orin use
[scripts/setup_jetson.sh](scripts/setup_jetson.sh) instead.

The sections below are the manual route.

### 1. Requirements
- Python 3.10+ (`uv` can fetch it)
- virtualenv (e.g. using `uv` or standard Python `venv`)

### 2. Installation
Set up your virtual environment and install the dependencies:
```bash
# Using uv (recommended)
uv sync

# Or to include optional voice interactive mode packages
uv sync --extra voice

# Or using standard pip
pip install -r pyproject.toml
```

### 3. Pick a model
Five model cards ship registered: two local Qwen3-VL builds
([local.py](src/models/configs/local.py)) and three Groq-hosted models
([api.py](src/models/configs/api.py): GPT-OSS 120B, GPT-OSS 20B, Qwen3.8 27B). Open the `/models` picker to switch between
them, or `/models default` to choose which local model Tuffy starts with.

Tuffy always starts offline on the local `qwen3vl-2b-instruct-q4km` (or the local model you chose
with `/models default`), so it works with zero configuration. Picking a Groq model in `/models`
switches the session online; picking a local one switches it back.

Two things you supply yourself:
- **API keys**, in `~/.tuffy/.env` or a `.env` at the repo root (`GROQ_API_KEY=...`). The
  providers read that file automatically if the variable isn't already exported, so no manual
  `export` is needed. The repo's `.env` is gitignored.
- **Local weight files**, under `src/models/weights/<model_id>/`. That directory is gitignored
  (multi-GB binaries), so a fresh clone has none and the local cards can't load until you put them
  there.

Adding your own model is one `registry.register(...)` call and nothing else. Full walkthrough for
all three provider types: [docs/configure-models.md](docs/configure-models.md).

### 4. (Optional) Connecting MCP servers
See [docs/configure-mcp.md](docs/configure-mcp.md) — create `~/.tuffy/mcp.json` and
list any MCP servers you want connected. Tuffy connects to each one at startup and registers its
tools as `<server>_<tool>`; a server that fails to connect is skipped with a warning and never
blocks startup.

### 5. (Optional) Adding skills
See [docs/configure-skills.md](docs/configure-skills.md) — drop a folder into
`~/.tuffy/skills/<name>/` with a `SKILL.md` (YAML frontmatter with `name`/`description`, plus a
markdown body of guidance). Optionally add a `tools.py` or an `mcp.json`. See
`src/skills/builtin/scratchpad/` for a working example.

### 6. Running the Agent
Run the main script to start your chat session:
```bash
python3 main.py
```

To start directly in Voice Mode, pass the `--voice` flag:
```bash
python3 main.py --voice
```

### 7. (Optional) Running Tuffy from anywhere with a `tuffy` command
The quick installer creates this command for you. To do it by hand, add a shell function to your `~/.zshrc` (or `~/.bashrc`) so typing `tuffy` in any terminal starts
the agent, regardless of your current directory:
```bash
tuffy() {
  local project_dir="/absolute/path/to/tuffy"
  local python_bin="$project_dir/.venv/bin/python3"
  [ -x "$python_bin" ] || python_bin="python3"
  (cd "$project_dir" && "$python_bin" main.py)
}
```
Then `source ~/.zshrc` (or open a new terminal tab) once. It runs in a subshell, so your working
directory is untouched after Tuffy exits, and it prefers the project's own `.venv` python if one
exists.

Note this function calls the venv's python by its direct path (`.venv/bin/python3`) rather than
activating the venv in your shell first — nothing needs deactivating afterward, since your
shell's own environment was never touched. **If you instead run Tuffy by hand with
`source .venv/bin/activate` followed by `python3 main.py`, you must run `deactivate` yourself
once Tuffy exits** — a subprocess (Tuffy, or anything else) can never deactivate a venv that was
activated in its *parent* shell; environment changes only ever flow parent → child, never child →
parent, so there is no way for `main.py` to undo `source .venv/bin/activate` for you. Prefer the
`tuffy()` function above if you want a single command that never leaves your shell in an altered
state.

### 8. (Jetson Orin) One-shot setup
If you're deploying Tuffy on a Jetson Orin (e.g. copied over via a pendrive rather than
`git clone`), run [scripts/setup_jetson.sh](scripts/setup_jetson.sh) instead of steps 2–7 above.
It is the whole of setup on that machine:
```bash
bash scripts/setup_jetson.sh

# or start straight in voice mode - arguments are forwarded to main.py
bash scripts/setup_jetson.sh --voice
```
What it does, in order:
- installs `uv` and the apt build/audio deps (`cmake`, `ninja`, `libportaudio2`, `libsndfile1`,
  `alsa-utils`) if they're missing;
- creates a **Python 3.10** venv, because 3.10 is the one
  interpreter every jetson-ai-lab wheel set builds `onnxruntime-gpu` for (cp311 exists nowhere on
  that index), and that package is what gives both Piper TTS and memory's fastembed embedder GPU
  execution;
- runs `uv sync --extra voice`, holding back the four packages that must be built or sourced
  specially (`llama-cpp-python`, `pywhispercpp`, `onnxruntime`, `piper-tts`);
- source-builds `llama-cpp-python` and `pywhispercpp` with CUDA for SM 8.7 (a wheel built on
  another machine won't have Jetson's GPU backend) - this is the slow part, ~20–30 min;
- installs `onnxruntime-gpu` from the jetson-ai-lab index matching this board's JetPack/CUDA;
- seeds `.env` from `.env.example` so there's a place to put `GROQ_API_KEY`;
- checks that the local model weights are present and warns (without blocking) if they aren't -
  they're gitignored, so git never carries them and the script never downloads them; put
  `Qwen3VL-2B-Instruct-Q4_K_M.gguf` and the shared Q8_0 vision projector under
  `src/models/weights/` yourself;
- caches memory's embedding model (~67 MB) while the network is still available;
- verifies all of the above, writes a `tuffy` shell function into `~/.bashrc`/`~/.zshrc`, and
  launches the app.

Afterwards, `tuffy` starts Tuffy from any directory and `tuffy --voice` starts it in voice mode.
The function runs in a subshell and calls the venv's interpreter directly, so your shell's working
directory and environment are never touched - nothing to `deactivate` when you quit.

Re-run the script any time after pulling new dependencies - it's idempotent, and it skips the CUDA
rebuild unless one of the four native packages' version pins (or the script itself) actually
changed.

**Voice mode fails to start / errors when switching to it on Jetson?** The two most common
causes:
- `setup_jetson.sh` was never run (or its CUDA build step failed) — plain `uv sync --extra voice`
  installs CPU-only `pywhispercpp`/`onnxruntime`/`piper-tts` wheels, which still work but are much
  slower, and can fail to import at all if a previous partial install left a broken native
  extension. Re-run `bash scripts/setup_jetson.sh` and read its "Final validation" section — it
  prints exactly which of `llama-cpp-python` / `pywhispercpp` / `onnxruntime` / `piper-tts` is
  missing CUDA support.
- If Tuffy was copied to the Jetson via pendrive rather than freshly set up, `src/voice/weights/`
  (the cached Whisper `.bin` and Piper `.onnx`/`.onnx.json` files) is gitignored and must be
  copied along with the rest of the repo — otherwise first use of voice mode tries to download
  them from the network, which fails outright on an offline/air-gapped Jetson.

Either way, `/mode voice` (or `--voice`) prints the actual exception ("Error initializing voice
components: ...") and falls back to text mode instead of crashing — that message is the fastest
way to tell which of the two causes above applies. Once voice mode is running, a mic/ALSA failure
mid-session (e.g. a USB microphone unplugged) is also caught and reported per-turn rather than
ending the session.

---

## Project Structure

```
main.py                 Entry point: startup (flags, skills/MCP, model load), then the REPL
src/
  cli/                  Interactive terminal chat: banner, spinner, slash commands, REPL, turn loop
  engine/               Provider-agnostic ReAct tool-calling loop (turn_engine, stream_parser, tool_dispatch)
  identity.py           Fixed self-model (name, capabilities) — never LLM-written
  memory.py             Elastimem-backed long-term memory (facts/episodic/lessons) + the `remember`/`memory_search` tools
  embedder.py           First-run setup for memory's semantic-recall embedding model (cache location, startup prewarm, offline gate)
  network_mode.py       Live online/offline mode for the process; follows the active model (read by tools, memory, prompts)
  paths.py              Every user-data location (settings, MCP config, skills, workspace, memory, logs) under ~/.tuffy
  settings.py           Persisted user settings (~/.tuffy/settings.json) — startup model id
  vision.py             Image encoding + IMAGE_SENTINEL protocol for vision tool results
  voice/                Local Speech-to-Text (Whisper) and Text-to-Speech (Piper) + the voice loop; weights/ holds gitignored voice model weights
  llm/                  Model-provider interface + adapters (local weights, OpenAI-compatible API)
  models/               Model registry; configs/local.py + configs/api.py hold model cards; weights/ holds gitignored model weight files
  prompts/              All system-prompt text: personas.yaml + templates.py
  tools/                Native tools by domain (editing/coding/research/system) + MCP client
  skills/               Skill discovery/loading; builtin/ holds the skills that ship with Tuffy
docs/                   Configuration guides (models, MCP, skills, tools, voice, CLI reference, ~/.tuffy layout)
scripts/                Setup scripts (setup_jetson.sh — bootstrap + run on Jetson Orin)
.env                    API keys (gitignored) — read by the API provider if not already exported
.env.example            Template for .env — copy and fill in your keys

~/.tuffy/               Everything you configure or Tuffy produces, outside the repo (see docs/configuration.md)
```

Every folder above has its own README with more detail — start at [src/README.md](src/README.md)
for the full map, [docs/](docs/) for configuration how-tos, or [ARCHITECTURE.md](ARCHITECTURE.md)
for the design rationale behind the tool/model-provider/skills systems.
