"""Claude via Anthropic's own Messages API (api.anthropic.com), not the
OpenAI-compatible path — Anthropic's wire format differs enough (separate
`/v1/messages` endpoint, `x-api-key`/`anthropic-version` headers instead of
`Bearer` auth, a top-level `system` string instead of a system role inside
`messages`, and its own SSE event names) that OpenAICompatibleProvider can't
just point at it via base_url. This adapter normalizes all of that back to
the same LLMProvider shape every other provider returns, so src/engine/
turn_engine.py's ReAct loop (which parses <tool_call> tags out of plain
streamed text — see turn_engine.py's module docstring) needs zero Claude-
specific handling: Claude just streams text like any other provider.

The API key is read from the environment variable named in provider_config at
load() time only (falling back to .env, same as OpenAICompatibleProvider) —
never written to disk, logged, or echoed back in any tool output or trace.
"""

import json
import os

import requests

from src.llm.base import LLMProvider, ProviderError
from src.llm.openai_compatible_provider import _read_dotenv_key

_DEFAULT_TIMEOUT = 60
_ANTHROPIC_VERSION = "2023-06-01"
_DEFAULT_MAX_TOKENS = 4096  # Messages API requires max_tokens; unlike OpenAI it has no default.


def _split_system_prompt(messages: list) -> tuple[str | None, list]:
    """Anthropic's Messages API takes `system` as a separate top-level string,
    not a message with role "system" inside the messages list. Every message
    in this codebase's chat history that isn't role "system" is passed
    through unchanged — Claude accepts the same {"role": "user"/"assistant",
    "content": ...} shape this codebase already builds, including the
    OpenAI-style image_url content-block form ModelAgent.attach_image
    produces (translated below, since Claude's own image block shape
    differs)."""
    system_parts = []
    rest = []
    for m in messages:
        if m.get("role") == "system":
            content = m.get("content")
            system_parts.append(content if isinstance(content, str) else json.dumps(content))
        else:
            rest.append(m)
    system = "\n\n".join(system_parts) if system_parts else None
    return system, rest


def _translate_content(content):
    """Passes plain string content through unchanged. Translates this
    codebase's OpenAI-style multimodal content list (see
    ModelAgent.attach_image: [{"type": "image_url", "image_url": {"url":
    data_uri}}, {"type": "text", "text": ...}]) into Anthropic's content-block
    shape ({"type": "image", "source": {...}} / {"type": "text", ...}).
    Only base64 data: URIs are handled — the only form this codebase's
    /image command produces; a plain http(s) URL isn't translated since
    Claude's image block has no "just fetch this URL" variant."""
    if isinstance(content, str):
        return content
    blocks = []
    for block in content:
        if block.get("type") == "image_url":
            url = block["image_url"]["url"]
            if url.startswith("data:"):
                header, _, b64data = url.partition(",")
                media_type = header[len("data:"):].split(";")[0] or "image/png"
                blocks.append({
                    "type": "image",
                    "source": {"type": "base64", "media_type": media_type, "data": b64data},
                })
            # else: skip — plain-URL images aren't produced by this codebase today.
        elif block.get("type") == "text":
            blocks.append({"type": "text", "text": block["text"]})
    return blocks


class AnthropicProvider(LLMProvider):
    def __init__(self, model_card: dict):
        super().__init__(model_card)
        cfg = model_card["provider_config"]
        self.base_url = cfg.get("base_url", "https://api.anthropic.com").rstrip("/")
        self.api_key_env = cfg["api_key_env"]
        self.model_name = cfg["model_name"]
        self.sampling_params = model_card["sampling_params"]
        self._api_key = None

    def load(self) -> None:
        api_key = os.environ.get(self.api_key_env) or _read_dotenv_key(self.api_key_env)
        if not api_key:
            raise ValueError(
                f"Environment variable '{self.api_key_env}' is not set — required to use "
                f"model '{self.model_card['id']}'. Export it, or add it to .env in the "
                f"repo root, and try again."
            )
        self._api_key = api_key

    def unload(self) -> None:
        self._api_key = None

    def _headers(self) -> dict:
        return {
            "x-api-key": self._api_key,
            "anthropic-version": _ANTHROPIC_VERSION,
            "Content-Type": "application/json",
        }

    def _payload(self, messages: list, stream: bool, sampling_params: dict) -> dict:
        system, chat_messages = _split_system_prompt(messages)
        translated = [
            {"role": m["role"], "content": _translate_content(m["content"])}
            for m in chat_messages
        ]
        payload = {
            "model": self.model_name,
            "messages": translated,
            "stream": stream,
            "max_tokens": sampling_params.get("max_tokens") or _DEFAULT_MAX_TOKENS,
        }
        if system:
            payload["system"] = system
        # Translate the small set of sampling knobs this codebase actually
        # uses onto Messages API field names; anything a model card set that
        # Claude doesn't understand (presence_penalty, frequency_penalty,
        # mirostat_*, etc.) is silently dropped rather than sent and rejected.
        # temperature and top_p are mutually exclusive on the Messages API
        # (400 if both are present) — every model card here sets both via
        # SAMPLING_PARAM_DEFAULTS (tuned for llama.cpp, which allows both), so
        # temperature always wins and top_p is only sent when temperature is
        # absent entirely.
        temperature = sampling_params.get("temperature")
        if temperature not in (None, ""):
            payload["temperature"] = temperature
        else:
            top_p = sampling_params.get("top_p")
            if top_p not in (None, ""):
                payload["top_p"] = top_p
        stop = sampling_params.get("stop")
        if stop:
            payload["stop_sequences"] = stop
        return payload

    def complete(self, **kwargs) -> dict:
        messages = kwargs.pop("messages")
        sampling_params = {**self.sampling_params, **kwargs}
        try:
            resp = requests.post(
                f"{self.base_url}/v1/messages",
                headers=self._headers(),
                json=self._payload(messages, stream=False, sampling_params=sampling_params),
                timeout=_DEFAULT_TIMEOUT,
            )
            resp.raise_for_status()
        except requests.exceptions.RequestException as e:
            raise ProviderError(self._describe_error(e)) from e
        data = resp.json()
        text = "".join(block.get("text", "") for block in data.get("content", []) if block.get("type") == "text")
        # Normalized back to the same create_chat_completion-shaped response
        # every other provider returns (see src/llm/base.py's docstring) —
        # callers (e.g. src/memory.py's background jobs) never branch on
        # provider type.
        return {"choices": [{"message": {"content": text}}]}

    def stream_completion(self, messages: list, **sampling_params):
        params = sampling_params or self.sampling_params
        try:
            resp = requests.post(
                f"{self.base_url}/v1/messages",
                headers=self._headers(),
                json=self._payload(messages, stream=True, sampling_params=params),
                stream=True,
                timeout=_DEFAULT_TIMEOUT,
            )
            resp.raise_for_status()

            for line in resp.iter_lines():
                if not line:
                    continue
                decoded = line.decode("utf-8")
                if not decoded.startswith("data:"):
                    continue
                data_str = decoded[len("data:"):].strip()
                try:
                    event = json.loads(data_str)
                except json.JSONDecodeError:
                    continue
                # Anthropic streams named SSE events (message_start,
                # content_block_delta, message_delta, message_stop, ...); the
                # only one carrying actual generated text is
                # content_block_delta with a text_delta. Re-shaped into the
                # same {"choices": [{"delta": {"content": str}}]} chunk shape
                # turn_engine.py's _stream_one_completion already expects
                # from every provider.
                if event.get("type") == "content_block_delta":
                    delta = event.get("delta", {})
                    if delta.get("type") == "text_delta":
                        text = delta.get("text", "")
                        if text:
                            yield {"choices": [{"delta": {"content": text}}]}
                elif event.get("type") == "message_stop":
                    return
        except requests.exceptions.RequestException as e:
            raise ProviderError(self._describe_error(e)) from e

    def _describe_error(self, e: requests.exceptions.RequestException) -> str:
        if isinstance(e, requests.exceptions.HTTPError) and e.response is not None:
            status = e.response.status_code
            if status == 429:
                return (
                    f"'{self.model_card['id']}' is rate-limited (429 from "
                    f"{self.base_url}). Wait a bit or switch models with /models."
                )
            if status in (401, 403):
                return (
                    f"'{self.model_card['id']}' rejected the request ({status}) — "
                    f"check that {self.api_key_env} is a valid key."
                )
            return f"'{self.model_card['id']}' request failed with HTTP {status}."
        if isinstance(e, requests.exceptions.Timeout):
            return f"'{self.model_card['id']}' request timed out after {_DEFAULT_TIMEOUT}s."
        return f"'{self.model_card['id']}' request failed: {e}"
