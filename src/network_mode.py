"""Live online/offline mode for the current process. Chosen at startup (see
main.py) and changeable at runtime via '/network online|offline'. Persisted
choice lives in .tuffy/settings.json (src/settings.py); this module only
holds the in-memory value everything else reads during the session.

Offline means: only local (llama_cpp) models may be active, and
network-dependent tools (web_search, translate) refuse to run - see
src/tools/research.py and src/prompts/templates.py's tool filtering.
"""

_current_mode = "online"


def get_mode() -> str:
    return _current_mode


def set_mode(mode: str) -> None:
    global _current_mode
    if mode not in ("online", "offline"):
        raise ValueError(f"Unknown network mode '{mode}'. Must be 'online' or 'offline'.")
    _current_mode = mode


def is_offline() -> bool:
    return _current_mode == "offline"
