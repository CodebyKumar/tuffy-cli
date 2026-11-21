"""Local gguf models via llama.cpp — the provider Tuffy originally shipped
with, now behind the LLMProvider interface. All the load-time quirks (Metal
warmup segfault workaround, native log silencing, vision/mmproj wiring) that
used to live directly in src/agent.py's LocalAgent now live here."""

import ctypes
import os

import llama_cpp
from llama_cpp import Llama
from llama_cpp.llama_chat_format import MTMDChatHandler

from src.llm.base import LLMProvider
from src.engine.errors import ContextOverflowError, OutOfMemoryError

_CONTEXT_OVERFLOW_MARKER = "exceeds n_ctx"

_VISION_CAPABILITIES = {"vision", "omni"}

# Silence mtmd's native logging (it dumps whole prompts). Keep the callback referenced
# at module level or ctypes garbage-collects it and the next log call crashes.
_NULL_LOG_CALLBACK = llama_cpp.llama_log_callback(lambda level, text, user_data: None)


def _silence_native_logs():
    llama_cpp.llama_log_set(_NULL_LOG_CALLBACK, ctypes.c_void_p(0))
    try:
        import llama_cpp.mtmd_cpp as mtmd_cpp
        mtmd_cpp.mtmd_log_set(_NULL_LOG_CALLBACK, ctypes.c_void_p(0))
        mtmd_cpp.mtmd_helper_log_set(_NULL_LOG_CALLBACK, ctypes.c_void_p(0))
    except (ImportError, AttributeError):
        pass  # older llama-cpp-python without mtmd log hooks


class _NoWarmupMTMDChatHandler(MTMDChatHandler):
    """MTMDChatHandler with the mtmd dummy-image warmup disabled.

    llama.cpp's Metal backend segfaults while encoding the oversized
    (1472x1472) warmup image for Qwen3-VL projectors. Real Tuffy images are
    capped at 1024px by src/vision.py and encode fine on GPU, so skipping
    only the warmup keeps the whole vision path on GPU without the crash.
    """

    def _init_mtmd_context(self, llama_model):
        original_default = self._mtmd_cpp.mtmd_context_params_default

        def default_without_warmup():
            params = original_default()
            params.warmup = False
            return params

        self._mtmd_cpp.mtmd_context_params_default = default_without_warmup
        try:
            super()._init_mtmd_context(llama_model)
        finally:
            self._mtmd_cpp.mtmd_context_params_default = original_default


class LlamaCppProvider(LLMProvider):
    def __init__(self, model_card: dict):
        super().__init__(model_card)
        self.sampling_params = model_card["sampling_params"]
        self.llm = None
        self._supports_vision = False
        self._vision_disabled_reason = None

    def load(self) -> None:
        model_card = self.model_card
        if not model_card["load_params"].get("verbose"):
            _silence_native_logs()

        mmproj_path = model_card.get("mmproj_path")
        mmproj_available = bool(mmproj_path) and os.path.exists(mmproj_path)
        self._supports_vision = bool(_VISION_CAPABILITIES & set(model_card["capabilities"])) and mmproj_available

        load_params = dict(model_card["load_params"])
        if self._supports_vision:
            # MTMDChatHandler reads the projector type from the mmproj GGUF
            # itself, so any llama.cpp-supported vision model works without
            # per-model handler code.
            load_params["chat_handler"] = _NoWarmupMTMDChatHandler(
                clip_model_path=mmproj_path,
                verbose=bool(load_params.get("verbose")),
                use_gpu=True,
            )
        self._vision_disabled_reason = None
        if mmproj_path and not mmproj_available:
            self._vision_disabled_reason = (
                f"mmproj file not found at '{mmproj_path}'. Download it and place it "
                "there to enable vision for this model."
            )

        self.llm = Llama(model_path=model_card["path"], **load_params)

    def unload(self) -> None:
        """Frees the llama.cpp context and any vision (mtmd) context so their
        backing memory (weights, KV cache, clip buffers) is released before
        another model is loaded in its place. self.llm is always cleared,
        even if native close() raises, so a bad close can't leave a stale
        handle behind or crash the caller (switch_model has already loaded
        the replacement agent by the time this runs)."""
        if self.llm is not None:
            try:
                handler = self.llm.chat_handler
                if handler is not None and hasattr(handler, "close"):
                    handler.close()
                self.llm.close()
            finally:
                self.llm = None

    @property
    def supports_vision(self) -> bool:
        return self._supports_vision

    @property
    def vision_disabled_reason(self):
        return self._vision_disabled_reason

    def complete(self, **kwargs) -> dict:
        with self.inference_lock:
            return self.llm.create_chat_completion(**kwargs)

    def stream_completion(self, messages: list, **sampling_params):
        params = sampling_params or self.sampling_params
        try:
            # Held for the generator's whole lifetime: the model is not touched until the first next().
            with self.inference_lock:
                stream = self.llm.create_chat_completion(messages=messages, stream=True, **params)
                yield from stream
        except RuntimeError as e:
            # A bare RuntimeError from the decode call (usually -3, no KV cache slot) means out of
            # memory. Only this layer knows it came from llama.cpp, so it is translated here.
            raise OutOfMemoryError(str(e)) from e
        except ValueError as e:
            # A bare ValueError ("Prompt exceeds n_ctx") would crash the process; translate it so
            # only this turn ends.
            if _CONTEXT_OVERFLOW_MARKER in str(e):
                raise ContextOverflowError(str(e)) from e
            raise
