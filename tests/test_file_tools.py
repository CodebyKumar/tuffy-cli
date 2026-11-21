"""Workspace file tools: run_shell/run_python and save_to_file/edit_file never leak absolute paths."""

import os

import pytest

from src.engine.errors import ToolExecutionError
from src.tools import coding, editing
from src.tools.coding import run_python, run_shell
from src.tools import editing


def test_disallowed_command_raises_tool_execution_error():
    with pytest.raises(ToolExecutionError) as exc_info:
        run_shell("git status")
    assert "git" in str(exc_info.value)
    assert "not allowed" in str(exc_info.value)


def test_allowed_command_still_returns_plain_string():
    result = run_shell("pwd")
    assert isinstance(result, str)
    assert result.startswith("exit code")


class TestRunPythonOutputSanitization:
    @pytest.fixture(autouse=True)
    def isolated_workspace(self, tmp_path, monkeypatch):
        workspace = str(tmp_path / "agent_workspace")
        monkeypatch.setattr(editing, "WORKSPACE_DIR", workspace)
        monkeypatch.setattr(coding, "WORKSPACE_DIR", workspace)

    def test_traceback_absolute_path_is_stripped_to_bare_filename(self):
        editing.save_to_file("broken.py", "def f(:\n    pass\n")  # syntax error
        result = run_python("broken.py")
        assert os.path.abspath(editing.WORKSPACE_DIR) not in result
        assert "broken.py" in result

    def test_successful_run_output_unaffected(self):
        editing.save_to_file("hello.py", "print('hi')")
        result = run_python("hello.py")
        assert "exit code 0" in result
        assert "hi" in result


@pytest.fixture
def isolated_workspace(tmp_path, monkeypatch):
    monkeypatch.setattr(editing, "WORKSPACE_DIR", str(tmp_path / "agent_workspace"))
    yield


class TestSaveToFile:
    def test_success_message_echoes_bare_filename_not_absolute_path(self, isolated_workspace):
        result = editing.save_to_file("triangle.py", "print('*')")
        assert "triangle.py" in result
        assert str(editing.WORKSPACE_DIR) not in result
        assert not os.path.isabs(result.split("'")[1]) if "'" in result else True

    def test_actually_writes_the_file(self, isolated_workspace):
        editing.save_to_file("notes.txt", "hello")
        with open(os.path.join(editing.WORKSPACE_DIR, "notes.txt")) as f:
            assert f.read() == "hello"


class TestEditFile:
    def test_success_message_echoes_bare_filename_not_absolute_path(self, isolated_workspace):
        editing.save_to_file("app.py", "old_line")
        result = editing.edit_file("app.py", "old_line", "new_line")
        assert "app.py" in result
        assert str(editing.WORKSPACE_DIR) not in result


class TestSafeWorkspacePath:
    def test_absolute_path_rejected_with_bare_filename_suggestion(self, isolated_workspace):
        with pytest.raises(ValueError) as exc_info:
            editing.safe_workspace_path("/home/user/scratch/triangle.py")
        message = str(exc_info.value)
        assert "escapes the workspace" in message
        assert "triangle.py" in message  # the corrected suggestion is named inline

    def test_bare_filename_accepted(self, isolated_workspace):
        path = editing.safe_workspace_path("script.py")
        assert path.endswith("script.py")

    def test_path_traversal_rejected(self, isolated_workspace):
        with pytest.raises(ValueError):
            editing.safe_workspace_path("../../etc/passwd")
