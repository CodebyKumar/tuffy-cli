"""Registers every locally-loaded (llama.cpp/gguf) model. Add a new local
model by calling registry.register(...) here with its full model card - it
becomes available to /models automatically, no other wiring needed.
"""

from src.models.registry import registry

registry.register(
    model_id="qwen3vl-2b-instruct-q4km",
    name="Qwen3-VL 2B Instruct (Q4_K_M)",
    family="Qwen3-VL",
    quantization="Q4_K_M",
    path="src/models/weights/qwen3vl-2b-instruct-q4km/Qwen3VL-2B-Instruct-Q4_K_M.gguf",
    capabilities=["text", "vision"],
    # The vision projector (mmproj) is independent of the language model's
    # quantization, so both Qwen3-VL variants share the one Q8_0 mmproj file
    # already downloaded into the q80 subfolder.
    mmproj_path="src/models/weights/qwen3vl-2b-instruct-q80/mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf",
    context_length=8192,
    parameters="2B",
    license="Apache-2.0",
    source="Qwen/Qwen3-VL-2B-Instruct",
    description="Small instruction-tuned vision-language model; used as Tuffy's default local model.",
    load_params={
        # Doubled from 4096: the system prompt costs ~2600 tokens, which left memory ~400.
        "n_ctx": 8192,
        # Keep n_batch small: bigger batches inflate the Metal compute buffer
        # and starve an 8GB machine into llama_decode -3 failures. The mtmd
        # helper chunks image embeddings, so images work fine at 512.
        "n_batch": 512,
        "n_ubatch": 512,
        "n_threads": 4,
        "n_gpu_layers": -1,
        # Shrinks the Metal compute buffer enough that the LLM and the GPU
        # vision encoder fit together on an 8GB machine.
        "flash_attn": True,
    },
    sampling_params={
        # Deterministic (0.0) made the model give the identical canned reply
        # every time a question repeated; a little temperature plus repeat
        # penalty keeps answers fresh without derailing tool-call syntax.
        "temperature": 0.3,
        # 1.1 alone did not break a repetition loop in this 2B model (one paragraph repeated
        # 25+ times until the context overflowed). Higher repeat_penalty plus frequency_penalty
        # helps; max_tokens below is the hard backstop.
        "repeat_penalty": 1.3,
        "frequency_penalty": 0.4,
        # Hard ceiling on one answer, so a repetition loop cannot run until n_ctx fills.
        # 600 is generous for the prompt's 250-word soft limit.
        "max_tokens": 600,
        # Text-level backstop: a small quantized model sometimes drifts past <|im_end|> and
        # emits the next role marker (symptom: a reply that is just "user").
        "stop": ["<|im_start|>", "<|im_end|>"],
    },
)

registry.register(
    model_id="qwen3vl-2b-instruct-q80",
    name="Qwen3-VL 2B Instruct (Q8_0)",
    family="Qwen3-VL",
    quantization="Q8_0",
    path="src/models/weights/qwen3vl-2b-instruct-q80/Qwen3VL-2B-Instruct-Q8_0.gguf",
    capabilities=["text", "vision"],
    mmproj_path="src/models/weights/qwen3vl-2b-instruct-q80/mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf",
    context_length=8192,
    parameters="2B",
    license="Apache-2.0",
    source="Qwen/Qwen3-VL-2B-Instruct",
    description="Small instruction-tuned vision-language model; used as Tuffy's default local model.",
    load_params={
        # Doubled from 4096: the system prompt costs ~2600 tokens, which left memory ~400.
        "n_ctx": 8192,
        # Keep n_batch small: bigger batches inflate the Metal compute buffer
        # and starve an 8GB machine into llama_decode -3 failures. The mtmd
        # helper chunks image embeddings, so images work fine at 512.
        "n_batch": 512,
        "n_ubatch": 512,
        "n_threads": 4,
        "n_gpu_layers": -1,
        # Shrinks the Metal compute buffer enough that the LLM and the GPU
        # vision encoder fit together on an 8GB machine.
        "flash_attn": True,
    },
    sampling_params={
        # Deterministic (0.0) made the model give the identical canned reply
        # every time a question repeated; a little temperature plus repeat
        # penalty keeps answers fresh without derailing tool-call syntax.
        "temperature": 0.3,
        # 1.1 alone did not break a repetition loop in this 2B model (one paragraph repeated
        # 25+ times until the context overflowed). Higher repeat_penalty plus frequency_penalty
        # helps; max_tokens below is the hard backstop.
        "repeat_penalty": 1.3,
        "frequency_penalty": 0.4,
        # Hard ceiling on one answer, so a repetition loop cannot run until n_ctx fills.
        # 600 is generous for the prompt's 250-word soft limit.
        "max_tokens": 600,
        # Text-level backstop: a small quantized model sometimes drifts past <|im_end|> and
        # emits the next role marker (symptom: a reply that is just "user").
        "stop": ["<|im_start|>", "<|im_end|>"],
    },
)
