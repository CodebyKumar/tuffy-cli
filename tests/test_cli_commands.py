"""Slash-command table, dispatch, tab completion and the REPL's /mode handling."""

import re

import pytest

from src.cli import repl
from src.cli.commands import COMMANDS, REPL_COMMANDS, SLASH_COMMANDS, _HELP_SECTIONS, handle_command, suggest_command


class _Session:
    trace = False


def test_every_help_row_names_a_real_command_and_every_command_has_a_row():
    documented = {part.split()[0] for _t, rows in _HELP_SECTIONS for name, _ in rows
                  for part in name.split(",")}
    assert documented <= set(SLASH_COMMANDS)
    assert set(SLASH_COMMANDS) <= documented


def test_repl_commands_are_not_in_the_dispatch_table():
    assert not set(REPL_COMMANDS) & set(COMMANDS)


def test_unknown_commands_are_unhandled_and_exit_is_recognized():
    assert handle_command(_Session(), "/nope") == "unhandled"
    assert handle_command(_Session(), "/exit") == "exit"
    assert handle_command(_Session(), "/QUIT") == "exit"


def test_trace_toggles_and_accepts_on_off(capsys):
    s = _Session()
    assert handle_command(s, "/trace") == "handled" and s.trace is True
    handle_command(s, "/trace off")
    assert s.trace is False
    handle_command(s, "/trace on")
    assert s.trace is True
    handle_command(s, "/trace maybe")
    assert s.trace is True and "Usage" in capsys.readouterr().out


def test_suggest_command_finds_close_typos_only():
    assert suggest_command("/modle") == "/mode"
    assert suggest_command("/memry") == "/memory"
    assert suggest_command("/zzzzzz") is None


class TestCompletions:
    def test_slash_commands_complete_at_line_start(self):
        assert "/models" in repl.completions("/mo", "/mo")
        assert repl.completions("hello", "hello") == []

    def test_subcommands_and_model_ids_complete(self):
        assert repl.completions("/trace o", "o") == ["on", "off"]
        assert "default" in repl.completions("/models d", "d")
        assert any(m.startswith("gpt-oss") for m in repl.completions("/models gpt", "gpt"))


class TestDispatch:
    def test_plain_text_is_chat(self):
        assert repl.dispatch(_Session(), "hello there", "text") == "chat"

    def test_mode_switching_and_messages(self, capsys):
        assert repl.dispatch(_Session(), "/mode voice", "text") == "voice"
        assert repl.dispatch(_Session(), "/mode text", "voice") == "text"
        assert repl.dispatch(_Session(), "/mode text", "text") == "handled"
        assert "Already in text mode" in capsys.readouterr().out
        repl.dispatch(_Session(), "/mode", "voice")
        assert "Current mode: voice" in capsys.readouterr().out
        repl.dispatch(_Session(), "/mode banana", "text")
        assert "Unknown mode" in capsys.readouterr().out

    def test_unknown_command_suggests_the_closest(self, capsys):
        assert repl.dispatch(_Session(), "/modle", "text") == "handled"
        assert "Did you mean /mode?" in capsys.readouterr().out

    def test_exit(self):
        assert repl.dispatch(_Session(), "/exit", "text") == "exit"


class TestReadLine:
    def test_first_ctrl_c_hints_and_second_exits(self, monkeypatch, capsys):
        answers = iter([KeyboardInterrupt, KeyboardInterrupt])

        def fake_input(prompt):
            raise next(answers)

        monkeypatch.setattr("builtins.input", fake_input)
        monkeypatch.setattr(repl, "_interrupted", False)
        with pytest.raises(EOFError):
            repl.read_line("> ")
        assert "Ctrl-C again" in capsys.readouterr().out

    def test_a_good_line_resets_the_interrupt_state(self, monkeypatch):
        monkeypatch.setattr(repl, "_interrupted", True)
        monkeypatch.setattr("builtins.input", lambda prompt: "hi")
        assert repl.read_line("> ") == "hi"
        assert repl._interrupted is False
