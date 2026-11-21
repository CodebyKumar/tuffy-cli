"""Piper Text-to-Speech wrapper using piper-tts.
"""

from pathlib import Path
from typing import Iterator
import onnxruntime as ort
from piper import PiperVoice

DEFAULT_VOICE = "en_US-lessac-medium"
PIPER_MODELS_DIR = Path(__file__).resolve().parent / "weights" / "piper"


def ensure_piper_voice(voice_id: str) -> tuple[Path, Path]:
    """Returns the cached voice (.onnx, .onnx.json), downloading it on first use."""
    from piper.download_voices import download_voice

    PIPER_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    onnx_path = PIPER_MODELS_DIR / f"{voice_id}.onnx"
    json_path = PIPER_MODELS_DIR / f"{voice_id}.onnx.json"
    if not (onnx_path.exists() and json_path.exists()):
        download_voice(voice_id, PIPER_MODELS_DIR)
    return onnx_path, json_path


class PiperTTS:
    def __init__(self, voice_id: str = DEFAULT_VOICE):
        model_path, config_path = ensure_piper_voice(voice_id)
        
        # Check if CUDA is available in ONNX Runtime for GPU acceleration
        use_cuda = "CUDAExecutionProvider" in ort.get_available_providers()
        
        self._voice = PiperVoice.load(model_path, config_path=config_path, use_cuda=use_cuda)
        self.sample_rate = self._voice.config.sample_rate
        self.sample_width = 2
        self.channels = 1

    def synthesize(self, text: str) -> Iterator[bytes]:
        """Synthesizes text into mono PCM16 bytes, yielding chunks live."""
        if not text.strip():
            return
        for chunk in self._voice.synthesize(text):
            yield chunk.audio_int16_bytes
