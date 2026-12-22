"""Fused MoE forward: FlashInfer cutlass (SM89+) or Triton GEMM."""

from __future__ import annotations

import torch

from .kernels import clear_cuda_state
from .kernels import triton as triton_moe

_IDS: dict[tuple, torch.Tensor] = {}
_SCALES: dict[tuple, torch.Tensor] = {}
_OUT: dict[tuple, torch.Tensor] = {}


def clear_fused_state() -> None:
    _IDS.clear()
    _SCALES.clear()
    _OUT.clear()
    triton_moe.clear_state()
    clear_cuda_state()


def _scratch(cache, key, *, shape, dtype, device):
    buf = cache.get(key)
    if buf is None or buf.shape != shape or buf.dtype != dtype or buf.device != device:
        buf = torch.empty(shape, dtype=dtype, device=device)
        cache[key] = buf
    return buf


def _cutlass(
    *,
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13_weight: torch.Tensor,
    w2_weight: torch.Tensor,
) -> torch.Tensor:
    from flashinfer import cutlass_fused_moe
    from flashinfer.tllm_enums import ActivationType

    t, k = hidden_states.shape[0], topk_ids.shape[1]
    h = hidden_states.shape[1]
    dev = hidden_states.device
    di = dev.index or 0
    out = _scratch(
        _OUT, (di, t, h, hidden_states.dtype), shape=(t, h), dtype=hidden_states.dtype, device=dev
    )
    ids = _scratch(_IDS, (di, t, k), shape=(t, k), dtype=torch.int32, device=dev)
    scales = _scratch(
        _SCALES, (di, t, k), shape=(t, k), dtype=torch.float32, device=dev
    )
    ids.copy_(topk_ids.to(torch.int32))
    scales.copy_(topk_weights.float())
    result = cutlass_fused_moe(
        hidden_states,
        ids,
        scales,
        w13_weight,
        w2_weight,
        hidden_states.dtype,
        quant_scales=None,
        output=out,
        ep_size=1,
        ep_rank=0,
        activation_type=ActivationType.Swiglu,
    )
    return result[0] if isinstance(result, (list, tuple)) else result


def torch_moe_forward(
    *,
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13_weight: torch.Tensor,
    w2_weight: torch.Tensor,
) -> torch.Tensor:
    """Readable reference implementation used on CPU and for backend parity tests."""
    output = torch.zeros_like(hidden_states)
    if hidden_states.numel() == 0 or topk_ids.numel() == 0:
        return output
    for expert_id in range(w13_weight.shape[0]):
        token_idx, choice_idx = (topk_ids == expert_id).nonzero(as_tuple=True)
        if token_idx.numel() == 0:
            continue
        selected = hidden_states[token_idx]
        w13 = w13_weight[expert_id].to(dtype=selected.dtype)
        # Stored expert layout follows the CUTLASS convention: up | gate.
        up, gate = torch.nn.functional.linear(selected, w13).chunk(2, dim=-1)
        expert_out = torch.nn.functional.linear(
            torch.nn.functional.silu(gate) * up,
            w2_weight[expert_id].to(dtype=selected.dtype),
        )
        weights = topk_weights[token_idx, choice_idx].to(expert_out.dtype).unsqueeze(-1)
        output.index_add_(0, token_idx, expert_out * weights)
    return output


def fused_moe_forward(
    *,
    backend: str,
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13_weight: torch.Tensor,
    w2_weight: torch.Tensor,
) -> torch.Tensor:
    if backend == "torch":
        return torch_moe_forward(
            hidden_states=hidden_states,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            w13_weight=w13_weight,
            w2_weight=w2_weight,
        )
    if backend == "cutlass":
        return _cutlass(
            hidden_states=hidden_states,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            w13_weight=w13_weight,
            w2_weight=w2_weight,
        )
    if backend == "triton":
        return triton_moe.forward(
            hidden_states=hidden_states,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            w13_weight=w13_weight,
            w2_weight=w2_weight,
        )
    raise ValueError(f"unknown MoE backend: {backend!r}")
