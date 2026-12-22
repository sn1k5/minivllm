"""Tensor-parallel projections with model-specific, documented weight layouts."""
from __future__ import annotations

import torch
from torch import nn

from ...layers.linear import ColumnParallelLinear, divide
from ....distributed.parallel_state import get_tp_group


def _shard_heads(weight: torch.Tensor, heads: int, rank: int, tp_size: int) -> torch.Tensor:
    per_rank = heads // tp_size
    if weight.shape[0] == heads:
        grouped = weight
    else:
        rows_per_head = weight.shape[0] // heads
        grouped = weight.reshape(heads, rows_per_head, *weight.shape[1:])
    return grouped.narrow(
        0, rank * per_rank, per_rank
    )


def _store_weight(param: nn.Parameter, weight: torch.Tensor) -> None:
    weight = weight.reshape(param.shape)
    if hasattr(param, "quantize"):
        param.quantize(param, weight)
    else:
        param.data.copy_(weight)


class GatedQKVParallelLinear(ColumnParallelLinear):
    """Qwen hybrid attention: Q has an output gate after every head."""

    def __init__(self, config, *, bias: bool) -> None:
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        tp = get_tp_group()
        self.tp_rank, self.tp_size = tp.rank, tp.size
        ensure = self.num_heads % tp.size == 0 and self.num_kv_heads % tp.size == 0
        if not ensure:
            raise ValueError("attention heads must be divisible by tp_size")
        self.local_heads = self.num_heads // tp.size
        self.local_kv_heads = self.num_kv_heads // tp.size
        self.q_size = self.local_heads * self.head_dim * 2
        self.kv_size = self.local_kv_heads * self.head_dim
        super().__init__(
            config.hidden_size,
            self.num_heads * self.head_dim * 2 + 2 * self.num_kv_heads * self.head_dim,
            bias=bias,
            gather_output=False,
        )
        for param in (self.weight, self.bias):
            if param is not None:
                setattr(param, "weight_loader", self.weight_loader)

    def weight_loader(self, param: nn.Parameter, loaded: torch.Tensor, name: str) -> None:
        if name.endswith(("q_proj.weight", "q_proj.bias")):
            weight = _shard_heads(loaded, self.num_heads, self.tp_rank, self.tp_size)
            start, size = 0, self.q_size
        elif name.endswith(("k_proj.weight", "k_proj.bias")):
            weight = _shard_heads(loaded, self.num_kv_heads, self.tp_rank, self.tp_size)
            start, size = self.q_size, self.kv_size
        elif name.endswith(("v_proj.weight", "v_proj.bias")):
            weight = _shard_heads(loaded, self.num_kv_heads, self.tp_rank, self.tp_size)
            start, size = self.q_size + self.kv_size, self.kv_size
        else:
            raise ValueError(name)
        target = param.narrow(0, start, size)
        _store_weight(target, weight.contiguous())

    def forward(self, hidden: torch.Tensor):
        projected = super().forward(hidden)
        return projected.split([self.q_size, self.kv_size, self.kv_size], dim=-1)


class Qwen4QKVParallelLinear(ColumnParallelLinear):
    """Un-gated Qwen4 sparse-attention projection (global Q|K|V layout)."""

    def __init__(self, config, *, bias: bool, linear: bool = False) -> None:
        self.head_dim = config.linear_key_head_dim if linear else config.head_dim
        self.value_dim = config.linear_value_head_dim if linear else self.head_dim
        self.num_heads = config.linear_num_key_heads if linear else config.num_attention_heads
        self.num_kv_heads = config.linear_num_key_heads if linear else config.num_key_value_heads
        self.num_v_heads = config.linear_num_value_heads if linear else self.num_kv_heads
        tp = get_tp_group()
        self.tp_rank, self.tp_size = tp.rank, tp.size
        self.local_heads = divide(self.num_heads, tp.size)
        self.local_kv_heads = divide(self.num_kv_heads, tp.size)
        self.local_v_heads = divide(self.num_v_heads, tp.size)
        self.sizes = [
            self.local_heads * self.head_dim,
            self.local_kv_heads * self.head_dim,
            self.local_v_heads * self.value_dim,
        ]
        super().__init__(
            config.hidden_size,
            (self.num_heads + self.num_kv_heads) * self.head_dim
            + self.num_v_heads * self.value_dim,
            bias=bias,
            gather_output=False,
        )
        for param in (self.weight, self.bias):
            if param is not None:
                setattr(param, "weight_loader", self.weight_loader)

    def weight_loader(self, param: nn.Parameter, loaded: torch.Tensor, name: str) -> None:
        if not name.endswith("in_proj_qkv.weight"):
            raise ValueError(name)
        q = self.num_heads * self.head_dim
        kv = self.num_kv_heads * self.head_dim
        pieces = [
            _shard_heads(loaded[:q], self.num_heads, self.tp_rank, self.tp_size),
            _shard_heads(loaded[q : q + kv], self.num_kv_heads, self.tp_rank, self.tp_size),
            _shard_heads(loaded[q + kv :], self.num_v_heads, self.tp_rank, self.tp_size),
        ]
        _store_weight(param, torch.cat(pieces).contiguous())

    def forward(self, hidden: torch.Tensor):
        return super().forward(hidden).split(self.sizes, dim=-1)


class Qwen3NextQKVZParallelLinear(ColumnParallelLinear):
    """Qwen3-Next interleaved K-head QKV plus V-head output gate."""

    def __init__(self, config) -> None:
        self.num_k_heads = config.linear_num_key_heads
        self.num_v_heads = config.linear_num_value_heads
        self.head_dim = config.linear_key_head_dim
        self.value_dim = config.linear_value_head_dim
        tp = get_tp_group()
        self.tp_rank, self.tp_size = tp.rank, tp.size
        if self.num_k_heads % tp.size or self.num_v_heads % tp.size:
            raise ValueError("linear attention K/V heads must be divisible by tp_size")
        self.qkv_size = 2 * (self.num_k_heads // tp.size) * self.head_dim
        self.z_size = (self.num_v_heads // tp.size) * self.value_dim
        super().__init__(
            config.hidden_size,
            2 * self.num_k_heads * self.head_dim + 2 * self.num_v_heads * self.value_dim,
            bias=False,
            gather_output=False,
        )
        self.weight.weight_loader = self.weight_loader

    def weight_loader(self, param: nn.Parameter, loaded: torch.Tensor, name: str) -> None:
        if not name.endswith("in_proj_qkvz.weight"):
            raise ValueError(name)
        group_width = (
            2 * self.head_dim
            + 2 * (self.num_v_heads // self.num_k_heads) * self.value_dim
        )
        grouped = loaded.reshape(self.num_k_heads, group_width, loaded.shape[-1])
        local = _shard_heads(grouped, self.num_k_heads, self.tp_rank, self.tp_size)
        _store_weight(param, local.reshape(-1, loaded.shape[-1]).contiguous())

    def forward(self, hidden: torch.Tensor):
        projected = super().forward(hidden)
        local_k_heads = self.num_k_heads // self.tp_size
        local_v_heads = self.num_v_heads // self.tp_size
        repeats = self.num_v_heads // self.num_k_heads
        grouped = projected.reshape(
            hidden.shape[0], local_k_heads,
            2 * self.head_dim + 2 * repeats * self.value_dim,
        )
        q, k, v, z = grouped.split(
            [self.head_dim, self.head_dim, repeats * self.value_dim, repeats * self.value_dim],
            dim=-1,
        )
        return (
            q, k,
            v.reshape(hidden.shape[0], local_v_heads, self.value_dim),
            z.reshape(hidden.shape[0], local_v_heads, self.value_dim),
        )


class Qwen3NextBAParallelLinear(ColumnParallelLinear):
    """Qwen3-Next interleaved B/A parameters per K head."""

    def __init__(self, config) -> None:
        self.num_heads = config.linear_num_key_heads
        self.num_v_heads = config.linear_num_value_heads
        tp = get_tp_group()
        self.tp_rank, self.tp_size = tp.rank, tp.size
        super().__init__(config.hidden_size, 2 * self.num_v_heads, bias=False, gather_output=False)
        self.weight.weight_loader = self.weight_loader

    def weight_loader(self, param: nn.Parameter, loaded: torch.Tensor, name: str) -> None:
        if not name.endswith("in_proj_ba.weight"):
            raise ValueError(name)
        local = _shard_heads(loaded, self.num_heads, self.tp_rank, self.tp_size)
        _store_weight(param, local.reshape(-1, loaded.shape[-1]))

    def forward(self, hidden: torch.Tensor):
        projected = super().forward(hidden)
        local_heads = self.num_heads // self.tp_size
        repeats = self.num_v_heads // self.num_heads
        b, a = projected.reshape(hidden.shape[0], local_heads, 2, repeats).unbind(dim=2)
        return b.reshape(hidden.shape[0], -1), a.reshape(hidden.shape[0], -1)
