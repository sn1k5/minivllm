"""Model-family discovery shared by configuration, KV planning and workers."""
from __future__ import annotations

from typing import Any


DENSE_MODEL_TYPES = frozenset({"qwen3", "qwen4"})
MOE_MODEL_TYPES = frozenset({"qwen2_moe", "qwen3_moe", "qwen3_next", "qwen4_moe"})
HYBRID_MODEL_TYPES = frozenset({"qwen3_next", "qwen4", "qwen4_moe"})
QWEN4_MODEL_TYPES = frozenset({"qwen4", "qwen4_moe"})
SUPPORTED_MODEL_TYPES = DENSE_MODEL_TYPES | MOE_MODEL_TYPES


def text_config(config: Any) -> Any:
    """Unwrap multimodal Qwen configs without losing the original checkpoint config."""
    return getattr(config, "text_config", config)


def model_type(config: Any) -> str:
    return str(getattr(text_config(config), "model_type", "") or "")


def model_family(config: Any) -> str:
    mt = model_type(config)
    # Qwen4 multimodal checkpoints expose qwen4_moe_text inside text_config.
    aliases = {
        "qwen4_text": "qwen4",
        "qwen4_moe_text": "qwen4_moe",
        "qwen3_next_text": "qwen3_next",
    }
    return aliases.get(mt, mt)


def is_moe(config: Any) -> bool:
    if model_family(config) in MOE_MODEL_TYPES:
        return True
    text = text_config(config)
    arch = " ".join(getattr(config, "architectures", None) or [])
    return "moe" in arch.lower() or int(getattr(text, "num_experts", 0) or 0) > 0


def is_hybrid(config: Any) -> bool:
    return model_family(config) in HYBRID_MODEL_TYPES


def is_qwen4(config: Any) -> bool:
    return model_family(config) in QWEN4_MODEL_TYPES


def layer_types(config: Any) -> list[str]:
    text = text_config(config)
    n = int(text.num_hidden_layers)
    configured = getattr(text, "layer_types", None)
    if configured is not None:
        if len(configured) != n:
            raise ValueError(f"layer_types length {len(configured)} != num_hidden_layers {n}")
        return list(configured)
    if model_family(config) in HYBRID_MODEL_TYPES:
        interval = int(getattr(text, "full_attention_interval", 4) or 4)
        return [
            "full_attention" if (i + 1) % interval == 0 else "linear_attention"
            for i in range(n)
        ]
    return ["full_attention"] * n


def full_attention_count(config: Any, start: int, end: int) -> int:
    return sum(t in {"full_attention", "indexed_attention"} for t in layer_types(config)[start:end])


def validate_supported(config: Any) -> None:
    family = model_family(config)
    if family not in SUPPORTED_MODEL_TYPES:
        supported = ", ".join(sorted(SUPPORTED_MODEL_TYPES))
        raise ValueError(f"unsupported model_type={family!r}; supported: {supported}")
