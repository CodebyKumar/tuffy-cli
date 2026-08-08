"""Picks which TTS engine drives voice mode, based on the live network mode
(src/network_mode.py) - the same online/offline gate that already decides
which LLM provider and which tools are available (see main.py, src/tools/registry.py).

Offline always uses the local Piper engine; Maya Research's cloud TTS is
never even attempted while offline, matching how offline blocks API models
and network tools. Online prefers Maya, falling back to Piper if
MAYA_API_KEY is missing or the API can't be reached at construction time.
"""

from src import network_mode as netmode
from src.cli.display import C_DIM, C_WARN, C_RESET


def get_tts_engine():
    """Returns a ready-to-use TTS engine instance matching the live network
    mode. Called at voice-session start and again whenever '/network' changes
    mode mid-session (see start_voice_session() in voice_cli.py)."""
    from src.voice.tts import PiperTTS

    if netmode.is_offline():
        return PiperTTS()

    from src.voice.maya_tts import MayaTTS, MayaTTSError
    try:
        return MayaTTS()
    except MayaTTSError as e:
        print(f"{C_WARN}Maya TTS unavailable ({e}) — falling back to local Piper TTS.{C_RESET}")
        return PiperTTS()
