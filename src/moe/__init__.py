"""MoE routing, backends, expert parallelism and optional weight offload.

Public objects are loaded on demand so importing ``src.moe.offload`` does not pull
in the compute package and recursively import MoE models.
"""
from __future__ import annotations

__all__ = [
    "SparseMoeBlock", "MoEParallelConfig", "route_experts", "clear_fused_state",
    "resolve_moe_backend", "cutlass_moe_available", "triton_moe_available",
    "local_expert_range", "make_expert_map",
]


def __getattr__(name: str):
    if name in {"SparseMoeBlock", "route_experts"}:
        from .block import SparseMoeBlock, route_experts
        return {"SparseMoeBlock": SparseMoeBlock, "route_experts": route_experts}[name]
    if name in {"local_expert_range", "make_expert_map"}:
        from .experts import local_expert_range, make_expert_map
        return {"local_expert_range": local_expert_range, "make_expert_map": make_expert_map}[name]
    if name == "clear_fused_state":
        from .fused import clear_fused_state
        return clear_fused_state
    if name in __all__:
        from . import parallel
        return getattr(parallel, name)
    raise AttributeError(name)
