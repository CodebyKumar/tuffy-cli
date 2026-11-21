"""Groq models (OpenAI-compatible API). Nothing loads at startup; GROQ_API_KEY is read
only on switching to one. Limits and prices are Groq's published figures, as metadata."""

from src.models.registry import registry

_GROQ = {
    "base_url": "https://api.groq.com/openai/v1",
    "api_key_env": "GROQ_API_KEY",
}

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
        "OpenAI's open-weight GPT-OSS 120B on Groq. ~500 tok/sec; $0.15 per 1M input, "
        "$0.60 per 1M output; max 65,536 completion tokens. Requires GROQ_API_KEY."
    ),
    provider_config={**_GROQ, "model_name": "openai/gpt-oss-120b"},
    rate_limits={"requests_per_minute": 1000, "tokens_per_minute": 250000},
)

registry.register(
    model_id="gpt-oss-20b-groq",
    name="GPT-OSS 20B (Groq API)",
    family="GPT-OSS",
    quantization="none",
    capabilities=["text"],
    provider="openai_compatible",
    context_length=131072,
    parameters="20B",
    license="Apache-2.0",
    source="https://console.groq.com/docs/models",
    description=(
        "OpenAI's open-weight GPT-OSS 20B on Groq. ~1000 tok/sec; $0.075 per 1M input, "
        "$0.30 per 1M output; max 65,536 completion tokens. Requires GROQ_API_KEY."
    ),
    provider_config={**_GROQ, "model_name": "openai/gpt-oss-20b"},
    rate_limits={"requests_per_minute": 1000, "tokens_per_minute": 250000},
)

registry.register(
    model_id="qwen3.8-27b-groq",
    name="Qwen3.8 27B (Groq API, preview)",
    family="Qwen3.8",
    quantization="none",
    capabilities=["text"],
    provider="openai_compatible",
    context_length=131072,
    parameters="27B",
    license="Apache-2.0",
    source="https://console.groq.com/docs/models",
    description=(
        "Alibaba's Qwen3.8 27B on Groq (preview: may be discontinued at short notice). "
        "~450 tok/sec; $0.80 per 1M input, $4.00 per 1M output; max 16,384 completion "
        "tokens. Requires GROQ_API_KEY."
    ),
    provider_config={**_GROQ, "model_name": "qwen/qwen3.8-27b"},
    rate_limits={"requests_per_minute": 1000, "tokens_per_minute": 250000},
)
