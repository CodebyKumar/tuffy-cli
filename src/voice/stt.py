"""Whisper speech-to-text. The model loads once and stays resident."""

import contextlib
import os
import re

import numpy as np

from pathlib import Path

DEFAULT_MODEL = "small.en"
WHISPER_MODELS_DIR = Path(__file__).resolve().parent / "weights" / "whisper"


def ensure_whisper_model(model_name: str) -> Path:
    """Returns the cached ggml model, downloading it on first use."""
    from pywhispercpp.utils import download_model

    WHISPER_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    expected = WHISPER_MODELS_DIR / f"ggml-{model_name}.bin"
    if expected.exists():
        return expected
    return Path(download_model(model_name, download_dir=str(WHISPER_MODELS_DIR)))

# What Whisper emits for silence and noise.
_NOISE_MARKERS = re.compile(r"^[\[(*].*[\])*]$")
_NOISE_WORDS = {"you", "thank you.", "thanks for watching!", "."}


@contextlib.contextmanager
def suppress_stdout_stderr():
    """Suppresses all console outputs, including low-level C library writes."""
    try:
        null_fd = os.open(os.devnull, os.O_RDWR)
        save_stdout = os.dup(1)
        save_stderr = os.dup(2)
        os.dup2(null_fd, 1)
        os.dup2(null_fd, 2)
    except Exception:
        yield
        return
    try:
        yield
    finally:
        os.dup2(save_stdout, 1)
        os.dup2(save_stderr, 2)
        os.close(save_stdout)
        os.close(save_stderr)
        os.close(null_fd)


class WhisperSTT:
    def __init__(self, model_name: str = DEFAULT_MODEL):
        ensure_whisper_model(model_name)
        from pywhispercpp.model import Model

        params = {}
        if os.path.exists("/etc/nv_tegra_release"):     # Jetson Orin: use the GPU
            params["context_params"] = {"use_gpu": True}
        with suppress_stdout_stderr():
            self._model = Model(model=model_name, models_dir=str(WHISPER_MODELS_DIR), **params)

    def warm(self) -> None:
        """Runs once over silence so the first real utterance is not slow."""
        self.transcribe(np.zeros(8000, dtype=np.float32))

    def transcribe(self, pcm: np.ndarray) -> str:
        """pcm: float32 mono audio at 16kHz (whisper.cpp's native rate)."""
        if pcm is None or len(pcm) == 0:
            return ""
        with suppress_stdout_stderr():
            segments = self._model.transcribe(pcm.astype(np.float32), print_progress=False)
        text = " ".join(seg.text.strip() for seg in segments).strip()
        if _NOISE_MARKERS.match(text) or text.lower() in _NOISE_WORDS:
            return ""
        return text
