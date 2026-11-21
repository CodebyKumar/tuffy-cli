"""Coding & execution tools: run code inside the local workspace sandbox.
Nothing here can touch paths outside WORKSPACE_DIR or run for longer than a
short timeout — a small local model occasionally loops or hangs a script, and
this is a personal machine agent, not a CI runner.
"""

import shlex
import subprocess

from src.engine.errors import ToolExecutionError
from src.tools.registry import registry
from src.tools.editing import WORKSPACE_DIR, safe_workspace_path

_EXEC_TIMEOUT_SECONDS = 20
_MAX_OUTPUT_CHARS = 4000

# Deliberately small and read/version-control-oriented — no rm, mv, curl,
# chmod, etc. This is a fixed allowlist, not a blocklist, so an unexpected
# command name always fails safe.
_ALLOWED_SHELL_COMMANDS = {
    "ls", "cat", "pwd", "echo", "wc", "grep", "find", "head", "tail",
    "python3", "pip", "pytest", "node", "npm", "npx",
}


def _run(args: list[str], cwd: str) -> str:
    import os

    os.makedirs(cwd, exist_ok=True)
    try:
        result = subprocess.run(
            args,
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=_EXEC_TIMEOUT_SECONDS,
        )
        output = (result.stdout or "") + (result.stderr or "")
        # Strip the workspace prefix from tracebacks: the model copies absolute paths into
        # its next tool call, which is then rejected.
        workspace_abs = os.path.abspath(WORKSPACE_DIR)
        output = output.replace(workspace_abs + os.sep, "").replace(workspace_abs, ".")
        output = output.strip() or "(no output)"
        if len(output) > _MAX_OUTPUT_CHARS:
            output = output[:_MAX_OUTPUT_CHARS] + "\n... (truncated)"
        return f"exit code {result.returncode}\n{output}"
    except subprocess.TimeoutExpired:
        return f"Command timed out after {_EXEC_TIMEOUT_SECONDS}s."
    except Exception as e:
        return f"Execution failed: {str(e)}"


@registry.register(
    name="run_python",
    description="Run a Python file that already exists in the workspace and return its stdout/stderr. Write the file with save_to_file first, then run it here.",
    parameters={
        "filename": {"type": "string", "description": "A bare filename only, e.g. 'script.py' — no leading slash, no directory (not '/home/...', not 'scratch/...'). Must be the exact name save_to_file was just called with."},
        "args": {"type": "string", "description": "Optional space-separated command-line arguments to pass to the script."}
    },
    required=["filename"],
    group="coding",
)
def run_python(filename: str, args: str = "") -> str:
    import os

    try:
        file_path = os.path.abspath(safe_workspace_path(filename))
    except ValueError as e:
        return f"Execution failed: {str(e)}"

    extra_args = shlex.split(args) if args.strip() else []
    return _run(["python3", file_path] + extra_args, cwd=WORKSPACE_DIR)


@registry.register(
    name="run_shell",
    description="Run a shell command inside the workspace directory. Only ls, cat, pwd, echo, wc, grep, find, head, tail, python3, pip, pytest, node, npm, npx are allowed — anything else is rejected.",
    parameters={
        "command": {"type": "string", "description": "The full shell command to run, e.g. 'pytest -q' or 'ls -la'."}
    },
    required=["command"],
    group="coding",
)
def run_shell(command: str) -> str:
    try:
        parts = shlex.split(command)
    except ValueError as e:
        return f"Could not parse command: {e}"

    if not parts:
        return "Empty command."
    if parts[0] not in _ALLOWED_SHELL_COMMANDS:
        # Raise, don't return: a returned string looks like successful output and the model
        # may draw conclusions from it. ToolExecutionError marks the call as failed.
        raise ToolExecutionError(
            f"Command '{parts[0]}' is not allowed by this sandbox's policy (not a reflection "
            f"of whether it would succeed outside the sandbox). Allowed commands: "
            f"{sorted(_ALLOWED_SHELL_COMMANDS)}. Tell the user plainly that this command is "
            f"blocked by sandbox policy rather than guessing why it might have failed.",
            tool_name="run_shell",
        )

    return _run(parts, cwd=WORKSPACE_DIR)
