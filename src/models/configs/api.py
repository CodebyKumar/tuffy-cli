"""Registers every API-provider model. These use the generic OpenAI-compatible
adapter (src/llm/openai_compatible_provider.py) instead of loading local
weights. Nothing "loads" at startup — the API key is only read (from the env
var named below) when you actually switch to one of these from the /models
picker. Point base_url/model_name at whichever OpenAI-wire-format provider you
use (OpenAI itself, Groq, Together, OpenRouter, a local vLLM/Ollama
OpenAI-compat server, etc.) and export the matching API key before switching.

Rate limits and prices below are the provider's published figures for the plan
this project is on, copied from its model catalog — metadata only. Nothing here
throttles against them; the provider answers 429 when they're exceeded.
"""

from src.models.registry import registry

registry.register(
    model_id="gpt-oss-120b-groq",
    name="GPT-OSS 120B (Groq API)",
    family="GPT-OSS",
    quantization="none",
    capabilities=["text"],
    provider="openai_compatible",
    context_length=131072,
    parameters="120B",
    license="Apache-2.0",
    source="https://console.groq.com/docs/models",
    description=(
        "OpenAI's open-weight GPT-OSS 120B served by Groq's OpenAI-compatible API. "
        "~500 tok/sec; $0.15 per 1M input, $0.60 per 1M output; max 65,536 completion "
        "tokens. Requires GROQ_API_KEY."
    ),
    provider_config={
        "base_url": "https://api.groq.com/openai/v1",
        "api_key_env": "GROQ_API_KEY",
        "model_name": "openai/gpt-oss-120b",
    },
    rate_limits={
        "requests_per_minute": 1000,
        "tokens_per_minute": 250000,
    },
)

registry.register(
    model_id="qwen3.6-27b-groq",
    name="Qwen3.6 27B (Groq API)",
    family="Qwen3.6",
    quantization="none",
    capabilities=["text"],
    provider="openai_compatible",
    context_length=131072,
    parameters="27B",
    license="Apache-2.0",
    source="https://console.groq.com/docs/models",
    description=(
        "Alibaba's Qwen3.6 27B served by Groq's OpenAI-compatible API. ~500 tok/sec; "
        "$0.60 per 1M input, $3.00 per 1M output; max 16,384 completion tokens; 20 MB "
        "max file size. Requires GROQ_API_KEY."
    ),
    provider_config={
        "base_url": "https://api.groq.com/openai/v1",
        "api_key_env": "GROQ_API_KEY",
        "model_name": "qwen/qwen3.6-27b",
    },
    rate_limits={
        "requests_per_minute": 1000,
        "tokens_per_minute": 250000,
    },
)
