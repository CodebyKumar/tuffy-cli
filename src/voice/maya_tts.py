"""Maya Research cloud Text-to-Speech, used in voice mode while online.

Matches PiperTTS's interface exactly (synthesize() -> Iterator[bytes] of mono
PCM16, plus sample_rate/sample_width/channels) so src/voice/voice_cli.py and
AudioInterface.play_audio() work unmodified regardless of which engine is
active. See src/voice/tts_factory.py for how the two are picked between,
matching how src/network_mode.py already gates the LLM provider.
"""

import os
from typing import Iterator

import requests

from src.llm.openai_compatible_provider import _read_dotenv_key

_ENDPOINT = "https://tts.mayaresearch.ai/v1/tts"
_SAMPLE_RATE = 24000  # documented output: raw PCM, 16-bit LE, mono, 24000 Hz
_CHUNK_SIZE = 4096
_TIMEOUT = 30

# Maya's documented catalog is exactly two voices, both speaking all eleven
# supported languages: "Ananya" (female) and "Arjun" (male). Override with
# MAYA_VOICE / MAYA_LANGUAGE in .env for a different pairing.
DEFAULT_VOICE = "Arjun"
DEFAULT_LANGUAGE = "en"


class MayaTTSError(RuntimeError):
    """Raised when MAYA_API_KEY is missing, or the API can't be reached or
    rejects a request. Callers (see tts_factory.py) catch this to fall back
    to the local Piper engine rather than crashing voice mode."""


class MayaTTS:
    def __init__(self, api_key: str | None = None, voice: str | None = None, language: str | None = None):
        self.api_key = api_key or os.environ.get("MAYA_API_KEY") or _read_dotenv_key("MAYA_API_KEY")
        if not self.api_key:
            raise MayaTTSError(
                "MAYA_API_KEY is not set — required for Maya Research TTS. Export it, "
                "or add it to .env in the repo root, and try again."
            )
        self.voice = voice or os.environ.get("MAYA_VOICE") or _read_dotenv_key("MAYA_VOICE") or DEFAULT_VOICE
        self.language = language or os.environ.get("MAYA_LANGUAGE") or _read_dotenv_key("MAYA_LANGUAGE") or DEFAULT_LANGUAGE
        self.sample_rate = _SAMPLE_RATE
        self.sample_width = 2
        self.channels = 1

        # A fresh connection pays a ~300ms TLS handshake on every call;
        # reusing one session (matches Maya's own documented recommendation)
        # is most of the difference between their measured 389ms and 88ms
        # first-audio-byte latency over HTTP. One session per MayaTTS
        # instance, reused across every synthesize() call in the session.
        self._session = requests.Session()

    def synthesize(self, text: str) -> Iterator[bytes]:
        """Synthesizes text into mono PCM16 bytes at 24kHz, streamed live
        from Maya's API as the response body arrives."""
        if not text.strip():
            return

        try:
            response = self._session.post(
                _ENDPOINT,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "content-type": "application/json",
                },
                json={"voice": self.voice, "text": text, "language": self.language},
                stream=True,
                timeout=_TIMEOUT,
            )
            response.raise_for_status()
        except requests.RequestException as e:
            raise MayaTTSError(f"Maya TTS request failed: {e}") from e

        # requests.iter_content()'s chunk boundaries follow the HTTP
        # transfer, not the 2-byte PCM16 sample size - a boundary can
        # land mid-sample and hand sounddevice's int16 RawOutputStream an
        # odd-length write, which it rejects outright ("len(data) not
        # divisible by samplesize"). Buffer a lone trailing byte across
        # chunks instead of ever yielding a misaligned one downstream.
        pending = b""
        for chunk in response.iter_content(chunk_size=_CHUNK_SIZE):
            if not chunk:
                continue
            data = pending + chunk
            if len(data) % 2:
                pending, data = data[-1:], data[:-1]
            else:
                pending = b""
            if data:
                yield data
        if pending:
            yield pending
