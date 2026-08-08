"""Registers Claude models served directly through Anthropic's own Messages
API (src/llm/anthropic_provider.py) - distinct from src/models/configs/api.py,
which covers OpenAI-wire-format providers. Requires ANTHROPIC_API_KEY (or a
.env entry) at load time.
"""

from src.models.registry import registry

registry.register(
    model_id="claude-opus-5-anthropic",
    name="Claude Opus 5 (Anthropic API)",
    family="Claude Opus 5",
    quantization="none",
    capabilities=["text", "vision"],
    provider="anthropic",
    context_length=1000000,
    parameters=None,
    license="Proprietary",
    source="https://platform.claude.com/docs/en/about-claude/models/overview",
    description="Anthropic's flagship Claude Opus 5 - strongest on long-horizon agentic work and coding. Requires ANTHROPIC_API_KEY.",
    provider_config={
        "base_url": "https://api.anthropic.com",
        "api_key_env": "ANTHROPIC_API_KEY",
        "model_name": "claude-opus-5",
    },
)

registry.register(
    model_id="claude-sonnet-5-anthropic",
    name="Claude Sonnet 5 (Anthropic API)",
    family="Claude Sonnet 5",
    quantization="none",
    capabilities=["text", "vision"],
    provider="anthropic",
    context_length=1000000,
    parameters=None,
    license="Proprietary",
    source="https://platform.claude.com/docs/en/about-claude/models/overview",
    description="Anthropic's Claude Sonnet 5 - near-Opus quality on coding and agentic work at lower cost. Requires ANTHROPIC_API_KEY.",
    provider_config={
        "base_url": "https://api.anthropic.com",
        "api_key_env": "ANTHROPIC_API_KEY",
        "model_name": "claude-sonnet-5",
    },
)

registry.register(
    model_id="claude-haiku-4-5-anthropic",
    name="Claude Haiku 4.5 (Anthropic API)",
    family="Claude Haiku 4.5",
    quantization="none",
    capabilities=["text", "vision"],
    provider="anthropic",
    context_length=200000,
    parameters=None,
    license="Proprietary",
    source="https://platform.claude.com/docs/en/about-claude/models/overview",
    description="Anthropic's fastest, most cost-effective Claude model. Requires ANTHROPIC_API_KEY.",
    provider_config={
        "base_url": "https://api.anthropic.com",
        "api_key_env": "ANTHROPIC_API_KEY",
        "model_name": "claude-haiku-4-5",
    },
)
