"""Where Tuffy keeps everything that is not source code. One folder, outside the repo:
settings, MCP config, user skills, the agent's workspace, memory, logs and prompt history.
Set TUFFY_HOME to use a different folder."""

import os

TUFFY_HOME = os.path.abspath(os.path.expanduser(os.environ.get("TUFFY_HOME") or "~/.tuffy"))

SETTINGS_PATH = os.path.join(TUFFY_HOME, "settings.json")
MCP_CONFIG_PATH = os.path.join(TUFFY_HOME, "mcp.json")
SKILLS_DIR = os.path.join(TUFFY_HOME, "skills")
WORKSPACE_DIR = os.path.join(TUFFY_HOME, "workspace")
MEMORY_DIR = os.path.join(TUFFY_HOME, "memory")
LOG_DIR = os.path.join(TUFFY_HOME, "logs")
HISTORY_PATH = os.path.join(TUFFY_HOME, "history")

# Skills that ship with Tuffy (read-only, part of the source tree).
BUILTIN_SKILLS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "skills", "builtin")
