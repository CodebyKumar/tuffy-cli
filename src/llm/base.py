"""The interface src/agent.py's ReAct loop drives, regardless of what's
actually generating text underneath it. Both methods are shaped after
llama.cpp's own create_chat_completion, since that's the lowest common
denominator every adapter has to normalize to.
"""

import threading
from abc import ABC, abstractmethod


class ProviderError(Exception):
    """A recoverable failure to get a completion (API rate limit, network
    error, bad credentials, ...). Callers should drop the current turn and
    keep the session alive rather than crash, the same way a local decode
    failure (RuntimeError) is handled."""


class LLMProvider(ABC):
    def __init__(self, model_card: dict):
        self.model_card = model_card
        # llama.cpp's model is not safe under concurrent calls (backend handlers, elastimem's
        # background completions). Subclasses must hold this lock for the whole call.
        self.inference_lock = threading.Lock()

    @abstractmethod
    def load(self) -> None:
        """Prepares the provider to serve completions: loads local weights,
        or just validates config/credentials for an API provider."""

    @abstractmethod
    def unload(self) -> None:
        """Releases any resources load() acquired (local model memory, open
        connections). Safe to call even if load() was never called."""

    @abstractmethod
    def complete(self, **kwargs) -> dict:
        """Non-streaming completion, in llama.cpp's create_chat_completion
        response shape: {"choices": [{"message": {"content": str}}]}."""

    @abstractmethod
    def stream_completion(self, messages: list, **sampling_params):
        """Yields chunks shaped like {"choices": [{"delta": {"content": str}}]}
        as they're generated."""

    @property
    def supports_vision(self) -> bool:
        return False

    @property
    def vision_disabled_reason(self):
        return None
