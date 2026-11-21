"""The interactive loop shared by text and voice mode: a prompt with history and tab
completion, slash-command dispatch (including /mode), and the follow-ups after a turn."""

import os
import re

from src.cli.commands import SLASH_COMMANDS, handle_command, suggest_command
from src.cli.display import C_DIM, C_RESET, C_USER, C_WARN
from src.cli.session import Session, estimate_tokens
from src.cli.turn import run_turn
from src.models.registry import registry as model_registry
from src.paths import HISTORY_PATH

try:
    import readline
except ImportError:     # Windows: plain input(), no history or completion
    readline = None

_HISTORY_LENGTH = 1000
_ANSI = re.compile(r"(\033\[[0-9;?]*[a-zA-Z])")
_CONTEXT_WARN_PCT = 85

_SUBCOMMANDS = {
    "/models": ["default", "info"],
    "/memory": ["search", "facts", "forget", "quarantine", "status"],
    "/mcp": ["add", "remove"],
    "/trace": ["on", "off"],
    "/mode": ["text", "voice"],
}


def completions(line: str, text: str) -> list[str]:
    """Tab completions for `text`, the word being typed, given the whole `line`."""
    words = line.split(" ")
    if len(words) <= 1:
        return [c for c in SLASH_COMMANDS if c.startswith(text)] if line.startswith("/") else []
    command, options = words[0].lower(), list(_SUBCOMMANDS.get(words[0].lower(), []))
    if command == "/models":
        options += model_registry.list_ids()
    return [o for o in options if o.startswith(text)]


def setup_readline() -> None:
    if readline is None:
        return
    os.makedirs(os.path.dirname(HISTORY_PATH), exist_ok=True)
    try:
        readline.read_history_file(HISTORY_PATH)
    except OSError:
        pass
    readline.set_history_length(_HISTORY_LENGTH)
    readline.set_completer_delims(" ")
    readline.parse_and_bind("bind ^I rl_complete" if "libedit" in (readline.__doc__ or "") else "tab: complete")
    matches: list[str] = []

    def complete(text, state):
        nonlocal matches
        if state == 0:
            matches = completions(readline.get_line_buffer(), text)
        return matches[state] if state < len(matches) else None

    readline.set_completer(complete)


def save_history() -> None:
    if readline is not None:
        try:
            readline.write_history_file(HISTORY_PATH)
        except OSError:
            pass


_interrupted = False


def read_line(label: str) -> str:
    """One line of input. Ctrl-C clears the line with a hint, and a second Ctrl-C in a
    row (or Ctrl-D) raises EOFError so the caller can exit."""
    global _interrupted
    # Zero-width markers keep readline's cursor math right around the color codes.
    prompt = _ANSI.sub("\001\\1\002", label) if readline else label
    while True:
        try:
            line = input(prompt)
            _interrupted = False
            return line
        except KeyboardInterrupt:
            if _interrupted:
                raise EOFError
            _interrupted = True
            print(f"\n{C_DIM}(Press Ctrl-C again, Ctrl-D or type /exit to quit){C_RESET}")


def dispatch(session: Session, line: str, mode: str) -> str:
    """Runs one non-empty line. Returns 'chat' (not a command), 'handled', 'exit',
    or the mode to switch to ('text' / 'voice')."""
    if not line.startswith("/"):
        return "chat"
    name, _, arg = line.partition(" ")
    if name.lower() == "/mode":
        return _switch_mode(arg.strip().lower(), mode)
    result = handle_command(session, line)
    if result == "unhandled":
        hint = suggest_command(name)
        extra = f" Did you mean {hint}?" if hint else " Type /help for a list."
        print(f"{C_DIM}Unknown command: {name}.{extra}{C_RESET}\n")
        return "handled"
    return result


def _switch_mode(wanted: str, current: str) -> str:
    other = "voice" if current == "text" else "text"
    if not wanted:
        print(f"{C_DIM}Current mode: {current}. Use '/mode {other}' to switch.{C_RESET}\n")
    elif wanted == current:
        print(f"{C_DIM}Already in {current} mode.{C_RESET}\n")
    elif wanted in ("text", "voice"):
        return wanted
    else:
        print(f"{C_DIM}Unknown mode: {wanted}. Use '/mode voice' or '/mode text'.{C_RESET}\n")
    return "handled"


def context_hint(session: Session) -> None:
    """After a turn: warn when the conversation nears the model's context window."""
    limit = model_registry.get(session.current_model_id).get("context_length")
    if limit and estimate_tokens(session.messages) / limit * 100 >= _CONTEXT_WARN_PCT:
        print(f"{C_WARN}Context is nearly full - /new starts a fresh conversation "
              f"(long-term memory is kept).{C_RESET}\n")


def run(session: Session, voice: bool = False) -> None:
    """Runs until the user exits, switching between text and voice on /mode."""
    setup_readline()
    mode = "voice" if voice else "text"
    try:
        while True:
            if mode == "voice":
                from src.voice import start_voice_session
                if start_voice_session(session) == "exit":
                    break
                mode = "text"
                continue
            try:
                line = read_line(f"{C_USER}You ❯{C_RESET} ").strip()
            except EOFError:
                print()
                break
            if not line:
                continue
            action = dispatch(session, line, mode)
            if action == "exit":
                break
            if action == "chat":
                run_turn(session, line)
                context_hint(session)
            elif action in ("text", "voice"):
                mode = action
    finally:
        save_history()
        session.end()
        print(f"{C_DIM}Goodbye!{C_RESET}")
