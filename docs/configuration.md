# Where Tuffy keeps your data

Everything you configure, and everything Tuffy produces while it runs, lives in one folder
outside the repository: **`~/.tuffy/`**. Set `TUFFY_HOME` to use a different folder.
The repo contains only source code and the gitignored model weights.

```
~/.tuffy/
  .env                  GROQ_API_KEY (written by scripts/install.sh, readable only by you)
  settings.json         startup model (set by /models default)
  mcp.json              MCP servers to connect (see configure-mcp.md)
  skills/<name>/        your own skills (see configure-skills.md)
  workspace/            the agent's sandbox: file and code tools read and write only here
  memory/
    tuffy.db            long-term memory (SQLite, via Elastimem)
    backups/            old databases archived by /purge
  logs/                 mcp_servers.log (MCP servers' own stderr)
  history               prompt history (up-arrow recall)
  scratchpad_notes.json notes from the bundled scratchpad skill
```

The folder is created on first use. All paths are defined once in
[src/paths.py](../src/paths.py).

## Memory

Long-term memory is one SQLite file managed by Elastimem (see [src/memory.py](../src/memory.py)):
facts about you, past conversations, session summaries and lessons Tuffy learned. Chat history in
the current window is separate.

- `/clear` or `/new` resets the current conversation only.
- `/purge` moves `tuffy.db` to `memory/backups/` with a timestamp and starts a fresh database.

## The workspace

File and code tools (`save_to_file`, `edit_file`, `run_python`, `run_shell`) are confined to
`workspace/`: a path that escapes it is rejected. Camera captures go in `workspace/images/`.

## Skills

Skills shipped with Tuffy live in the source tree (`src/skills/builtin/`). A skill with the same
folder name in `~/.tuffy/skills/` replaces the bundled one.

## Offline first

Tuffy always starts offline on a local model. Picking an API model in `/models` switches the
session online (web tools on, the memory embedder may download once); picking a local model
switches it back. There is no separate network setting.
