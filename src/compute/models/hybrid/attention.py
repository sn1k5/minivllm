"""Qwen hybrid full attention and Qwen4 query-selected sparse attention."""
from __future__ import annotations

import math

import torch
from torch import nn

from ....distributed.parallel_state import get_tp_group
from ...layers.attention import Attention
from ...layers.linear import ColumnParallelLinear, RowParallelLinear, divide
from .norms import HybridRMSNorm
from .projections import GatedQKVParallelLinear
from .rotary import apply_partial_rotary
from .state import LayerState, RecurrentStateManager


class IndexQKParallelLinear(ColumnParallelLinear):
    """Qwen4 indexer's fused Q|K projection, sharded by independent head counts."""

    def __init__(self, config) -> None:
        self.num_q_heads = config.indexer_n_heads
        self.num_k_heads = config.indexer_kv_heads
        self.head_dim = config.indexer_head_dim
        tp = get_tp_group()
        self.tp_rank, self.tp_size = tp.rank, tp.size
        self.local_q_heads = divide(self.num_q_heads, tp.size)
        self.local_k_heads = divide(self.num_k_heads, tp.size)
        self.q_size = self.local_q_heads * self.head_dim
        self.k_size = self.local_k_heads * self.head_dim
        super().__init__(
            config.hidden_size,
            (self.num_q_heads + self.num_k_heads) * self.head_dim,
            bias=False,
        )
        self.weight.weight_loader = self.weight_loader

    def weight_loader(self, param, loaded, name: str) -> None:
        if not name.endswith("index_qk_proj.weight"):
            raise ValueError(name)
        q_end = self.num_q_heads * self.head_dim
        q = loaded[:q_end].reshape(self.num_q_heads, self.head_dim, -1)
        k = loaded[q_end:].reshape(self.num_k_heads, self.head_dim, -1)
        q = q.narrow(0, self.tp_rank * self.local_q_heads, self.local_q_heads)
        k = k.narrow(0, self.tp_rank * self.local_k_heads, self.local_k_heads)
        param.data.copy_(torch.cat([q.flatten(0, 1), k.flatten(0, 1)]))

    def forward(self, hidden: torch.Tensor):
        return super().forward(hidden).split([self.q_size, self.k_size], dim=-1)


class SparseAttentionIndexer(nn.Module):
    """Mean-compress keys, score groups with ReLU, and append the causal tail."""

    def __init__(self, config, layer_id: int) -> None:
        super().__init__()
        self.layer_id = layer_id
        self.num_heads = config.indexer_n_heads
        self.num_kv_heads = config.indexer_kv_heads
        self.head_dim = config.indexer_head_dim
        self.compress_ratio = config.indexer_compress_ratio
        self.token_budget = config.indexer_budget
        self.local_heads = self.num_heads // get_tp_group().size
        self.local_kv_heads = self.num_kv_heads // get_tp_group().size
        self.index_qk_proj = IndexQKParallelLinear(config)
        self.q_layernorm = HybridRMSNorm(
            self.head_dim, eps=config.rms_norm_eps, zero_centered=True
        )
        self.k_layernorm = HybridRMSNorm(
            self.head_dim, eps=config.rms_norm_eps, zero_centered=True
        )

    def _update_groups(
        self,
        state: LayerState,
        key: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cached: int,
    ) -> None:
        old_key = state.indexer_tail
        raw = key if old_key is None else torch.cat([old_key, key], dim=0)
        old_cos, old_sin = state.indexer_tail_cos, state.indexer_tail_sin
        all_cos = cos if old_cos is None else torch.cat([old_cos, cos], dim=0)
        all_sin = sin if old_sin is None else torch.cat([old_sin, sin], dim=0)
        tail_start = cached if old_key is None else state.indexer_tail_start
        complete = raw.shape[0] // self.compress_ratio
        for group_index in range(complete):
            start = group_index * self.compress_ratio
            end = start + self.compress_ratio
            # Reference order: mean raw K -> zero-centered RMSNorm -> group-start RoPE.
            mean = raw[start:end].mean(dim=0, keepdim=True)
            mean = self.k_layernorm(mean)
            mean, _ = apply_partial_rotary(
                mean, mean, all_cos[start : start + 1], all_sin[start : start + 1]
            )
            state.indexer_keys.append(mean.squeeze(0).detach())
            position = torch.arange(
                tail_start + start,
                tail_start + end,
                device=key.device,
            ).expand(mean.shape[1], -1)
            state.indexer_key_positions.append(position.detach())
        consumed = complete * self.compress_ratio
        state.indexer_tail = raw[consumed:].detach().clone()
        state.indexer_tail_cos = all_cos[consumed:].detach().clone()
        state.indexer_tail_sin = all_sin[consumed:].detach().clone()
        state.indexer_tail_start = tail_start + consumed

    def _select_for_query(
        self,
        query: torch.Tensor,
        state: LayerState,
        absolute_q: int,
        device: torch.device,
    ) -> torch.Tensor:
        selected = torch.empty(0, dtype=torch.long, device=device)
        if state.indexer_keys:
            keys = torch.stack(state.indexer_keys).float()
            positions = torch.stack(state.indexer_key_positions)
            group_ends = positions[:, 0, -1] + 1
            valid = group_ends <= absolute_q + 1
            keys, positions = keys[valid], positions[valid]
            if keys.numel():
                # [heads, groups] -> ReLU -> head sum, exactly the Qwen4 selector.
                scores = torch.einsum("hd,gkd->hgk", query.float(), keys)
                scores = scores.relu().sum(dim=0)[..., 0] / math.sqrt(self.head_dim)
                group_budget = self.token_budget // self.compress_ratio
                count = min(group_budget, scores.shape[0])
                if count:
                    groups = scores.topk(count, dim=0).indices
                    selected = positions[groups, 0].flatten()
        # Only the current incomplete group is appended; unselected complete groups
        # remain excluded rather than accidentally becoming a full-attention tail.
        tail_start = ((absolute_q + 1) // self.compress_ratio) * self.compress_ratio
        tail = torch.arange(tail_start, absolute_q + 1, device=device)
        return torch.cat([selected, tail])

    def forward(
        self,
        hidden: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        state_manager: RecurrentStateManager,
    ) -> list[torch.Tensor]:
        q, k = self.index_qk_proj(hidden)
        q = self.q_layernorm(q.reshape(-1, self.local_heads, self.head_dim))
        k = k.reshape(-1, self.local_kv_heads, self.head_dim)
        q, _ = apply_partial_rotary(q, q, cos, sin)
        all_indices = []
        for active in state_manager.active:
            state = state_manager.layer_state(active.seq_id, self.layer_id)
            self._update_groups(
                state,
                k[active.q_start : active.q_end],
                cos[active.q_start : active.q_end],
                sin[active.q_start : active.q_end],
                active.cached_tokens,
            )
            indices = [
                self._select_for_query(
                    q[active.q_start + offset],
                    state,
                    active.cached_tokens + offset,
                    hidden.device,
                )
                for offset in range(active.q_len)
            ]
            width = max((index.numel() for index in indices), default=0)
            padded = torch.full(
                (active.q_len, width), -1, dtype=torch.long, device=hidden.device
            )
            for row, index in enumerate(indices):
                padded[row, : index.numel()] = index
            all_indices.append(padded)
            state_manager.commit_position(state, active.q_len)
        return all_indices


class HybridAttention(nn.Module):
    """Gated-Q attention shared by Qwen3-Next (dense) and Qwen4 (sparse)."""

    def __init__(self, config, layer_id: int, *, sparse: bool) -> None:
        super().__init__()
        tp = get_tp_group()
        self.local_heads = divide(config.num_attention_heads, tp.size)
        self.head_dim = config.head_dim
        self.qkv_proj = GatedQKVParallelLinear(config, bias=True)
        self.o_proj = RowParallelLinear(
            config.hidden_size, config.num_attention_heads * self.head_dim,
            bias=getattr(config, "attention_bias", False), input_is_parallel=True,
        )
        self.q_norm = HybridRMSNorm(
            self.head_dim, eps=config.rms_norm_eps, zero_centered=True
        )
        self.k_norm = HybridRMSNorm(
            self.head_dim, eps=config.rms_norm_eps, zero_centered=True
        )
        self.attn = Attention(
            self.local_heads, self.head_dim, divide(config.num_key_value_heads, tp.size)
        )
        self.indexer = SparseAttentionIndexer(config, layer_id) if sparse else None

    def forward(self, hidden, positions, cos, sin, state_manager, attn_metadata):
        q, k, v = self.qkv_proj(hidden)
        q = q.reshape(-1, self.local_heads, 2, self.head_dim)
        q, gate = q.unbind(dim=2)
        k = k.reshape(-1, self.attn.num_kv_heads, self.head_dim)
        v = v.reshape(-1, self.attn.num_kv_heads, self.head_dim)
        q, k = self.q_norm(q), self.k_norm(k)
        q, k = apply_partial_rotary(q, k, cos, sin)
        indices = self.indexer(hidden, cos, sin, state_manager) if self.indexer else None
        output = self.attn(q, k, v, attn_metadata, topk_indices=indices)
        output = output.reshape(-1, self.local_heads, 1, self.head_dim)
        output = output * gate.sigmoid().unsqueeze(2)
        return self.o_proj(output.reshape(-1, self.local_heads * self.head_dim))
