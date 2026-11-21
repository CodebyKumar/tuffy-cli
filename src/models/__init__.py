"""Registers every model Tuffy can load. Model cards live in src/models/configs/
(local.py for llama.cpp/gguf weights, api.py for API providers) - add a new
model by calling registry.register(...) in the appropriate file; it becomes
available to /models automatically, no other wiring needed.
"""

import src.models.configs.local  # noqa: F401 - registers local gguf models as a side effect of import
import src.models.configs.api  # noqa: F401 - registers API-provider models as a side effect of import

# First-run default until the user sets one with '/models default <id>'. It needs
# GROQ_API_KEY; without it main.py uses FALLBACK_MODEL.
DEFAULT_MODEL = "gpt-oss-120b-groq"

# Local model main.py falls back to if the default fails to load (e.g. missing API key).
FALLBACK_MODEL = "qwen3vl-2b-instruct-q4km"
