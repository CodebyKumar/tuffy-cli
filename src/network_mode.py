"""The process-wide online/offline mode. Tuffy starts offline, and the mode follows the
active model: a local model is offline, an API model is online (see Session). Models, tools
and the memory embedder's downloads all read it from here."""

_current_mode = "offline"


def get_mode() -> str:
    return _current_mode


def set_mode(mode: str) -> None:
    global _current_mode
    if mode not in ("online", "offline"):
        raise ValueError(f"Unknown network mode '{mode}'. Must be 'online' or 'offline'.")
    _current_mode = mode


def is_offline() -> bool:
    return _current_mode == "offline"
