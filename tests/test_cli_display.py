"""The arrow-key selector: pure windowing helpers, plus a real pseudo-terminal run
at a small size (the case that used to leave the prompt line behind on every key)."""

import fcntl
import os
import pty
import select
import struct
import subprocess
import sys
import termios
import time

import pytest

from src.cli.display import _truncate, _window


def test_truncate_keeps_short_text_and_ellipsizes_long_text():
    assert _truncate("abc", 10) == "abc"
    assert _truncate("abcdefghij", 5) == "abcd…"


def test_window_keeps_the_index_visible_and_moves_minimally():
    assert _window(0, 20, 5, 0) == 0
    assert _window(5, 20, 5, 0) == 1      # one past the bottom scrolls by one
    assert _window(2, 20, 5, 3) == 2      # above the top scrolls up to it
    assert _window(19, 20, 5, 0) == 15
    assert _window(3, 4, 5, 0) == 0       # everything fits: no scrolling


_CODE = """
import sys
from src.cli.display import select_one
options = [f"model-{i}" for i in range(12)]
try:
    print("RESULT=" + select_one("Pick one", options, "model-0", [o + " " + "x" * 60 for o in options]))
except KeyboardInterrupt:
    print("RESULT=cancelled")
"""


def _drive(keys: bytes, rows=8, cols=40) -> str:
    master, slave = pty.openpty()
    fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", rows, cols, 0, 0))
    proc = subprocess.Popen([sys.executable, "-c", _CODE], stdin=slave, stdout=slave, stderr=slave,
                            start_new_session=True, cwd=os.getcwd())
    os.close(slave)
    out, deadline = b"", time.time() + 15
    sent = False
    while time.time() < deadline:
        if select.select([master], [], [], 0.2)[0]:
            try:
                chunk = os.read(master, 4096)
            except OSError:
                break
            if not chunk:
                break
            out += chunk
        if not sent and b"Pick one" in out:
            os.write(master, keys)
            sent = True
        if proc.poll() is not None and not select.select([master], [], [], 0.1)[0]:
            break
    proc.kill()
    os.close(master)
    return out.decode(errors="ignore")


@pytest.mark.skipif(sys.platform == "win32", reason="needs a pty")
class TestSelectorInASmallTerminal:
    def test_down_arrows_and_enter_select_that_option(self):
        assert "RESULT=model-3" in _drive(b"\x1b[B\x1b[B\x1b[B\r")

    def test_up_from_the_first_row_wraps_to_the_last(self):
        assert "RESULT=model-11" in _drive(b"\x1b[A\r")

    def test_vim_keys_move(self):
        assert "RESULT=model-2" in _drive(b"jj\r")

    def test_escape_cancels(self):
        assert "RESULT=cancelled" in _drive(b"\x1b")
