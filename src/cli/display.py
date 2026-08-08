"""Terminal presentation: ANSI colors, the startup banner, and the animated
status spinner. Nothing in here touches Session state or agent internals —
it only renders strings it's handed."""

import re
import shutil
import sys
import threading
import time

try:
    import termios
    import tty
    _RAW_TERMINAL_SUPPORTED = True
except ImportError:
    # Windows has neither module; arrow-key selection falls back to plain
    # numbered/typed input (see select_one() below).
    _RAW_TERMINAL_SUPPORTED = False

C_AI = "\033[38;2;0;255;180m"   # Mint
C_USER = "\033[96m"             # Cyan
C_DIM = "\033[2m"               # Faded gray
C_SUCCESS = "\033[92m"          # Green
C_WARN = "\033[93m"             # Yellow
C_BLUE = "\033[94m"             # Blue
C_BOLD = "\033[1m"
C_RESET = "\033[0m"
CLEAR_LINE = "\r\033[K"
_ANSI_RE = re.compile(r"\033\[[0-9;]*m")

_BANNER = f"""{C_AI}{C_BOLD}
 ████████╗██╗   ██╗███████╗███████╗██╗   ██╗
 ╚══██╔══╝██║   ██║██╔════╝██╔════╝╚██╗ ██╔╝
    ██║   ██║   ██║█████╗  █████╗   ╚████╔╝
    ██║   ██║   ██║██╔══╝  ██╔══╝    ╚██╔╝
    ██║   ╚██████╔╝██║     ██║        ██║
    ╚═╝    ╚═════╝ ╚═╝     ╚═╝        ╚═╝
{C_RESET}{C_DIM}    A memory framework built for local AI agents{C_RESET}"""


def print_logo():
    """Just the ASCII art — no model/status text baked into it, so startup
    info (which model loaded, whether vision is on) always reads as
    something that happened *after* the banner, not part of it."""
    print(_BANNER)


def print_session_info(model_name: str, vision: bool):
    """Printed once, after the logo and after the model has finished
    loading — a one-line summary of what's active, then a pointer to /help
    (which has the full command list, so this line doesn't need to)."""
    tag = "vision" if vision else "text-only"
    print(f"{C_DIM}Active model: {model_name} ({tag}){C_RESET}")
    print(f"{C_DIM}Type /help to see everything Tuffy can do.{C_RESET}\n")


class Spinner:
    """Terminal spinner for AI status updates."""

    MAX_LABEL = 64

    def __init__(self, label: str = "thinking"):
        self.label = label
        self._stop_event = threading.Event()
        self._thread = None
        self._lock = threading.Lock()
        self._last_rows = 0  # terminal rows the last-drawn frame wrapped onto

    def set_label(self, label: str):
        label = " ".join(str(label).split())

        if len(label) > self.MAX_LABEL:
            label = label[: self.MAX_LABEL - 1] + "…"

        with self._lock:
            self.label = label or "thinking"

    def _clear_last_render(self):
        """Erases every terminal row the previous frame drew on, not just
        the current one. A long label can push 'AI ❯ label...' past the
        terminal width and wrap onto a second row; \\r\\033[K only clears
        the row the cursor is on, so a naive clear leaves the wrapped-over
        remainder (including stray '...' dots) stuck in the scrollback."""
        if self._last_rows > 1:
            sys.stdout.write(f"\033[{self._last_rows - 1}A")
        sys.stdout.write(CLEAR_LINE)
        for _ in range(self._last_rows - 1):
            sys.stdout.write("\033[B\033[K")
        if self._last_rows > 1:
            sys.stdout.write(f"\033[{self._last_rows - 1}A")
        self._last_rows = 0

    def _render(self, text: str):
        self._clear_last_render()
        sys.stdout.write(text)
        sys.stdout.flush()

        cols = shutil.get_terminal_size(fallback=(80, 24)).columns
        visible_len = len(_ANSI_RE.sub("", text))
        self._last_rows = max(1, -(-visible_len // cols))  # ceil div

    def start(self):
        if self._thread is not None:
            return

        self._stop_event.clear()

        sys.stdout.write("\033[?25l")
        sys.stdout.flush()

        def run():
            frames = ["", ".", "..", "..."]

            i = 0
            while not self._stop_event.is_set():
                with self._lock:
                    label = self.label

                self._render(
                    f"{C_AI}AI ❯{C_RESET} "
                    f"{C_DIM}{label}{frames[i % len(frames)]}{C_RESET}"
                )

                i += 1
                time.sleep(0.4)

        self._thread = threading.Thread(target=run, daemon=True)
        self._thread.start()

    def stop(self, show_prompt: bool = True):
        if self._thread is None:
            return

        self._stop_event.set()
        self._thread.join()

        self._thread = None

        sys.stdout.write("\033[?25h")
        sys.stdout.flush()

        if show_prompt:
            self._render(f"{C_AI}AI ❯{C_RESET} ")
        else:
            self._clear_last_render()
            sys.stdout.flush()


def _read_key() -> str:
    """Reads one keypress from stdin (already in raw mode - see select_one,
    which sets it once for the whole selection loop rather than per key),
    resolving arrow-key escape sequences ('\\x1b[A'/'\\x1b[B') to 'up'/'down'.
    Falls back to the raw character for anything else (Enter, Ctrl-C, plain
    letters)."""
    ch = sys.stdin.read(1)
    if ch == "\x1b":
        ch += sys.stdin.read(1)
        ch += sys.stdin.read(1)

    if ch == "\x1b[A":
        return "up"
    if ch == "\x1b[B":
        return "down"
    if ch in ("\r", "\n"):
        return "enter"
    if ch in ("\x03", "\x04"):  # Ctrl-C / Ctrl-D
        return "interrupt"
    return ch


def select_one(prompt: str, options: list[str], current: str) -> str:
    """Interactive arrow-key selector: Up/Down moves the cursor, Enter
    confirms. Starts on 'current' so the prompt always shows what's active
    right now. Falls back to plain typed input (Enter = keep current) on
    platforms without a raw terminal (e.g. Windows, or stdin not a TTY —
    piped input in tests/scripts)."""
    if not _RAW_TERMINAL_SUPPORTED or not sys.stdin.isatty():
        raw = input(f"{prompt} [{current}] \u276f ").strip().lower()
        for opt in options:
            if raw == opt.lower():
                return opt
        return current

    index = options.index(current) if current in options else 0

    def render():
        # \r\n, not \n: stdin is in raw mode for the duration of the
        # selection loop, which also disables ONLCR output translation, so a
        # bare \n would move the cursor down without returning to column 0.
        sys.stdout.write(f"{C_USER}{prompt}{C_RESET}\r\n")
        for i, opt in enumerate(options):
            marker = f"{C_SUCCESS}\u276f{C_RESET}" if i == index else " "
            label = f"{C_BOLD}{opt}{C_RESET}" if i == index else opt
            current_tag = f" {C_DIM}(current){C_RESET}" if opt == current else ""
            sys.stdout.write(f"  {marker} {label}{current_tag}\r\n")
        sys.stdout.flush()

    def clear(n_lines: int):
        sys.stdout.write(f"\033[{n_lines}A")
        for _ in range(n_lines):
            sys.stdout.write("\033[K\033[B")
        sys.stdout.write(f"\033[{n_lines}A")
        sys.stdout.flush()

    n_lines = len(options) + 1
    fd = sys.stdin.fileno()
    old_settings = termios.tcgetattr(fd)
    sys.stdout.write("\033[?25l")  # hide cursor
    render()
    try:
        tty.setraw(fd)
        while True:
            key = _read_key()
            if key == "up":
                index = (index - 1) % len(options)
            elif key == "down":
                index = (index + 1) % len(options)
            elif key == "enter":
                break
            elif key == "interrupt":
                clear(n_lines)
                sys.stdout.write("\033[?25h")
                sys.stdout.flush()
                raise KeyboardInterrupt
            else:
                continue
            clear(n_lines)
            render()
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
        sys.stdout.write("\033[?25h")  # show cursor

    clear(n_lines)
    chosen = options[index]
    sys.stdout.write(f"{C_USER}{prompt}{C_RESET} {C_SUCCESS}{chosen}{C_RESET}\n")
    sys.stdout.flush()
    return chosen
