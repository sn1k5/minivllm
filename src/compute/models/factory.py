"""Explicit model factory: architecture selection lives here, not in Worker."""
from __future__ import annotations

import torch

from ...moe.parallel import MoEParallelConfig, resolve_moe_backend
from .qwen3 import Qwen3ForCausalLM
from .qwen3_moe import Qwen3MoeForCausalLM
from .registry import model_family


def create_model(config, *, tp_rank: int = 0) -> torch.nn.Module:
    family = model_family(config.hf_config)
    parallel = None
    if config.is_moe:
        parallel = MoEParallelConfig.from_engine(
            tp_size=config.tp_size,
            tp_rank=tp_rank,
            enable_ep=config.enable_ep,
            fused_backend=resolve_moe_backend(config.moe_backend),
            expert_offload=config.expert_offload_enable,
            expert_cache_size=config.expert_offload_cache_size,
            expert_pin_memory=config.expert_offload_pin_memory,
            expert_prefetch=config.expert_offload_prefetch,
        )
    if family == "qwen3":
        return Qwen3ForCausalLM(config.hf_config)
    if family == "qwen3_moe":
        return Qwen3MoeForCausalLM(config.hf_config, parallel=parallel)
    if family == "qwen3_next":
        from .qwen3_next import Qwen3NextForCausalLM

        return Qwen3NextForCausalLM(config.hf_config, parallel=parallel)
    if family in {"qwen4", "qwen4_moe"}:
        from .qwen4 import Qwen4ForCausalLM

        return Qwen4ForCausalLM(config.hf_config, parallel=parallel)
    raise ValueError(f"unsupported model family: {family}")
