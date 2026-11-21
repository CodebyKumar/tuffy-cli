# src/cli/

Everything that turns the agent core into an interactive terminal chat. `main.py` at the
repo root only does startup (flags, skills/MCP, model load) and then hands off to
`repl.run()`.

- [display.py](display.py) - ANSI colors, the startup banner, `Spinner` (the animated
  `AI ❯ thinking...` status line shown while the agent works), the arrow-key selector
  (`select_one`, used by the `/models` picker), and the
  block-layout helpers every command prints through (`print_heading`, `print_rows`,
  `print_fields`, `column_width`) so padding and color are decided in one place.
- [session.py](session.py) - `Session` — owns the active model/agent, chat history, and
  history-trimming rules (`trim_history`, `compact_turn`, `keep_only_latest_image`) that keep
  the rolling conversation under the model's context budget.
- [commands.py](commands.py) - one `cmd_*` function per slash command, the `COMMANDS` table that
  maps a typed command to its handler (dispatch, tab completion and "did you mean" all read it),
  and `handle_command()`.
- [repl.py](repl.py) - the interactive loop shared by text and voice mode: `read_line()` (readline
  history in `~/.tuffy/history`, tab completion, Ctrl-C hint), `dispatch()` (slash commands and
  `/mode`), `context_hint()` and `run()`.
- [turn.py](turn.py) - `run_turn()`: builds the message list for one user turn, drives
  `src.engine.turn_engine.run_turn()`, and renders each `TurnEvent` as it arrives (spinner label,
  trace lines, live answer tokens) before folding tool-call intermediates back out of history
  once the turn completes.

## Adding a new slash command

1. Write a `cmd_<name>(session, arg)` function in `commands.py` that prints whatever it needs to.
2. Add it to the `COMMANDS` table.
3. Add a row to `_HELP_SECTIONS` under the group whose subject it acts on (`Chat`, `Models`,
   `Network`, `Memory`, `Inspect`, `Session`, or a new one). `tests/test_cli_commands.py` fails if
   the table and the help rows drift apart.
4. Print through `display.py`'s helpers rather than hand-rolled `print()` formatting, so the new
   command lines up with the existing ones.

For tab-completing its sub-arguments, add an entry to `_SUBCOMMANDS` in `repl.py`.

## Why this is split out

Nothing in this package is imported by `src/engine/` or the tool/model/skill registries —
only `main.py` reaches into it. That keeps the agent core and its registries usable headless
(e.g. a future web or API frontend) without dragging in `print()`/`input()` terminal code.
