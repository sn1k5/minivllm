"""Model registry and text inference implementations (lazy public imports)."""
from __future__ import annotations

__all__ = ["Qwen3ForCausalLM", "Qwen3MoeForCausalLM", "create_model", "load_model"]


def __getattr__(name: str):
    if name == "create_model":
        from .factory import create_model
        return create_model
    if name == "load_model":
        from .loader import load_model
        return load_model
    if name == "Qwen3ForCausalLM":
        from .qwen3 import Qwen3ForCausalLM
        return Qwen3ForCausalLM
    if name == "Qwen3MoeForCausalLM":
        from .qwen3_moe import Qwen3MoeForCausalLM
        return Qwen3MoeForCausalLM
    raise AttributeError(name)
