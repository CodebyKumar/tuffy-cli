"""Terminal presentation: ANSI colors, the startup banner, and the animated
status spinner. Nothing in here touches Session state or agent internals —
it only renders strings it's handed."""

import os
import re
import select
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

# How long to wait for the rest of an escape sequence before treating the
# Escape byte as the user pressing Esc. Terminals send the whole sequence in
# one burst, so anything still unread after this is not part of one.
_ESCAPE_TIMEOUT = 0.05

_BANNER = f"""{C_AI}{C_BOLD}
 ████████╗██╗   ██╗███████╗███████╗██╗   ██╗
 ╚══██╔══╝██║   ██║██╔════╝██╔════╝╚██╗ ██╔╝
    ██║   ██║   ██║█████╗  █████╗   ╚████╔╝
    ██║   ██║   ██║██╔══╝  ██╔══╝    ╚██╔╝
    ██║   ╚██████╔╝██║     ██║        ██║
    ╚═╝    ╚═════╝ ╚═╝     ╚═╝        ╚═╝
{C_RESET}"""


def print_logo():
    """Just the ASCII art — no model/status text baked into it, so startup
    info (which model loaded, whether vision is on) always reads as
    something that happened *after* the banner, not part of it."""
    print(_BANNER)


# --- block layout ---
# Every slash command prints blocks of name/description or label/value rows; these
# helpers alone decide padding, separators and color so all commands look alike.
# Colors: blue+bold headings, green identifiers and success, yellow warnings,
# dim labels and hints. Callers pass a shared name width (see column_width).

_GUTTER = "  "   # separates a padded name/label from its description/value


def column_width(names) -> int:
    """The padded name-column width for a set of names, computed on visible
    length (ANSI codes are zero-width but count in len())."""
    return max((len(_ANSI_RE.sub("", n)) for n in names), default=0)


def print_heading(title: str, note: str = ""):
    """A block heading, always preceded by one blank line so consecutive
    blocks are separated identically no matter which command printed them."""
    suffix = f"{_GUTTER}{C_DIM}{note}{C_RESET}" if note else ""
    print(f"\n{C_BOLD}{C_BLUE}{title}{C_RESET}{suffix}")


def print_rows(rows, width: int = None, name_color: str = C_SUCCESS, indent: str = "  "):
    """Name/description rows: `  <name padded>  <description>`.

    `rows` is an iterable of (name, description). No bullet, no dash - the
    padded column is what separates the two halves, and a dash only adds a
    second, redundant separator that shifts with every name length.
    """
    rows = list(rows)
    if width is None:
        width = column_width(name for name, _ in rows)
    for name, description in rows:
        padded = name + " " * (width - len(_ANSI_RE.sub("", name)))
        print(f"{indent}{name_color}{padded}{C_RESET}{_GUTTER}{description}")


def print_fields(fields, width: int = None, indent: str = "  "):
    """Label/value rows: `  <label padded> : <value>`, for the details of one
    thing (a model card, session status). `fields` is an iterable of
    (label, value); the colon sits in one column for the whole block."""
    fields = list(fields)
    if width is None:
        width = column_width(label for label, _ in fields)
    for label, value in fields:
        print(f"{indent}{C_DIM}{label.ljust(width)}{C_RESET} : {value}")


def rate_limits_line(limits: dict) -> str:
    """Renders whichever published rate limits a model card actually carries."""
    labels = [
        ("requests_per_minute", "req/min"),
        ("requests_per_day", "req/day"),
        ("tokens_per_minute", "tok/min"),
        ("tokens_per_day", "tok/day"),
    ]
    parts = [f"{limits[key]:,} {unit}" for key, unit in labels if limits.get(key)]
    return ", ".join(parts)


def print_session_info(model_card: dict, vision: bool, network_mode: str):
    """Printed once, after the logo and after the model has finished loading:
    what this session is running, as one key/value block in the same shape
    every command uses, then a pointer to /help."""
    fields = [
        ("mode", network_mode),
        ("model", model_card["name"]),
        ("provider", model_card["provider"]),
        ("vision", "on" if vision else "off"),
    ]
    if model_card.get("context_length"):
        fields.append(("context", f"{model_card['context_length']:,} tok"))
    limits = rate_limits_line(model_card.get("rate_limits") or {})
    if limits:
        fields.append(("rate limits", limits))
    print_fields(fields)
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
    resolving arrow-key escape sequences ('\\x1b[A'/'\\x1b[B') to 'up'/'down'
    and a bare Escape to 'cancel'. Falls back to the raw character for
    anything else (Enter, Ctrl-C, plain letters)."""
    fd = sys.stdin.fileno()
    ch = os.read(fd, 1).decode(errors="ignore")
    if ch == "\x1b":
        ready, _, _ = select.select([fd], [], [], _ESCAPE_TIMEOUT)
        if not ready:
            return "cancel"
        ch += os.read(fd, 2).decode(errors="ignore")

    if ch == "\x1b[A":
        return "up"
    if ch == "\x1b[B":
        return "down"
    if ch in ("\r", "\n"):
        return "enter"
    if ch in ("\x03", "\x04"):  # Ctrl-C / Ctrl-D
        return "interrupt"
    return ch


def _truncate(text: str, cols: int) -> str:
    """Cuts plain text to `cols` visible characters, ending in an ellipsis."""
    return text if len(text) <= cols else text[: max(cols - 1, 1)] + "…"


def _window(index: int, total: int, rows: int, start: int) -> int:
    """First visible option, moved the minimum needed to keep `index` in view."""
    if total <= rows:
        return 0
    start = min(start, total - rows)
    if index < start:
        return index
    if index >= start + rows:
        return index - rows + 1
    return start


def select_one(prompt: str, options: list[str], current: str, labels: list[str] = None) -> str:
    """Arrow-key selector: ↑/↓ (or k/j) moves, Enter confirms, Esc/Ctrl-C backs out
    (KeyboardInterrupt). Starts on `current`. The list scrolls to fit the terminal
    height and every row is cut to the width, so a redraw is always a fixed number
    of lines. Without a raw terminal (Windows, piped stdin) it falls back to typed input."""
    shown = labels if labels is not None else options
    if not _RAW_TERMINAL_SUPPORTED or not sys.stdin.isatty():
        for option, label in zip(options, shown):
            marker = f"{C_SUCCESS}*{C_RESET}" if option == current else " "
            print(f"  {marker} {label}")
        raw = input(f"{C_DIM}{prompt}{C_RESET} [{current}] \u276f ").strip().lower()
        for opt in options:
            if raw == opt.lower():
                return opt
        return current

    index = options.index(current) if current in options else 0
    start = 0
    drawn = 0   # lines the last frame occupied

    def erase():
        if drawn:
            sys.stdout.write(f"\033[{drawn}A\r")
        sys.stdout.write("\033[J")

    def render():
        nonlocal start, drawn
        size = shutil.get_terminal_size(fallback=(80, 24))
        width = max(size.columns - 1, 10)
        rows = max(1, min(len(options), size.lines - 3))
        start = _window(index, len(options), rows, start)
        lines = [f"{C_DIM}{_truncate(prompt, width)}{C_RESET}"]
        for i in range(start, start + rows):
            selected = i == index
            tag = " (current)" if options[i] == current else ""
            head = f"  {'❯' if selected else ' '} "
            text = head + _truncate(shown[i], width - len(head) - len(tag)) + tag
            lines.append(f"{C_SUCCESS}{C_BOLD}{text}{C_RESET}" if selected else f"{C_DIM}{text}{C_RESET}")
        if rows < len(options):
            lines.append(f"{C_DIM}  {start + 1}-{start + rows} of {len(options)}{C_RESET}")
        # \r\n: raw mode turns off output newline translation.
        erase()
        sys.stdout.write("".join(f"\033[2K{line}\r\n" for line in lines))
        sys.stdout.flush()
        drawn = len(lines)

    fd = sys.stdin.fileno()
    old_settings = termios.tcgetattr(fd)
    sys.stdout.write("\033[?25l")
    try:
        tty.setraw(fd)
        render()
        while True:
            key = _read_key()
            if key in ("up", "k"):
                index = (index - 1) % len(options)
            elif key in ("down", "j"):
                index = (index + 1) % len(options)
            elif key == "enter":
                break
            elif key in ("interrupt", "cancel"):
                erase()
                raise KeyboardInterrupt
            else:
                continue
            render()
        erase()
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
        sys.stdout.write("\033[?25h")
        sys.stdout.flush()
    return options[index]
