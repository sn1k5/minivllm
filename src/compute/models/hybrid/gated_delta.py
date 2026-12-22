"""Reference Gated DeltaNet used by Qwen3-Next and Qwen4.

The recurrent update is intentionally written as a small, testable eager primitive.
It is correct for chunked prefill and decode on CPU/GPU; a production Triton kernel can
replace ``_causal_recurrence`` without changing weight loading or state ownership.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from ....distributed.parallel_state import get_tp_group
from ...layers.linear import ColumnParallelLinear, RowParallelLinear, divide
from .norms import HybridRMSNorm
from .projections import (
    Qwen3NextBAParallelLinear,
    Qwen3NextQKVZParallelLinear,
    Qwen4QKVParallelLinear,
)
from .state import LayerState, RecurrentStateManager


def _causal_recurrence(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    beta: torch.Tensor,
    log_decay: torch.Tensor,
    initial: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    heads, _, key_dim = key.shape
    value_dim = value.shape[-1]
    state = (
        torch.zeros(heads, value_dim, key_dim, dtype=torch.float32, device=key.device)
        if initial is None
        else initial.float().clone()
    )
    outputs = []
    for t in range(key.shape[1]):
        k = key[:, t].float()
        q = query[:, t].float()
        v = value[:, t].float()
        state = state * log_decay[:, t].exp().float()[:, None, None]
        old_value = (state * k[:, None, :]).sum(-1)
        delta = (v - old_value) * beta[:, t].float()[:, None]
        state = state + delta[:, :, None] * k[:, None, :]
        outputs.append((state * q[:, None, :]).sum(-1))
    return torch.stack(outputs, dim=1), state


class GatedDeltaNet(nn.Module):
    def __init__(self, config, layer_id: int, *, variant: str) -> None:
        super().__init__()
        if variant not in {"qwen3_next", "qwen4"}:
            raise ValueError(variant)
        self.variant = variant
        self.layer_id = layer_id
        self.num_k_heads = config.linear_num_key_heads
        self.num_v_heads = config.linear_num_value_heads
        self.key_dim = config.linear_key_head_dim
        self.value_dim = config.linear_value_head_dim
        self.kernel_size = config.linear_conv_kernel_dim
        tp = get_tp_group()
        self.local_k_heads = divide(self.num_k_heads, tp.size)
        self.local_v_heads = divide(self.num_v_heads, tp.size)
        self.repeats = self.local_v_heads // self.local_k_heads
        channels = 2 * self.num_k_heads * self.key_dim + self.num_v_heads * self.value_dim
        local_channels = channels // tp.size
        if variant == "qwen3_next":
            self.in_proj_qkvz = Qwen3NextQKVZParallelLinear(config)
            self.in_proj_ba = Qwen3NextBAParallelLinear(config)
        else:
            self.in_proj_qkv = Qwen4QKVParallelLinear(config, bias=False, linear=True)
            self.in_proj_z = ColumnParallelLinear(
                config.hidden_size, self.num_v_heads * self.value_dim, bias=False, gather_output=False
            )
            self.in_proj_a = ColumnParallelLinear(
                config.hidden_size, self.num_v_heads, bias=False, gather_output=False
            )
            self.in_proj_b = ColumnParallelLinear(
                config.hidden_size, self.num_v_heads, bias=False, gather_output=False
            )
        self.conv1d = nn.Conv1d(
            local_channels,
            local_channels,
            self.kernel_size,
            groups=local_channels,
            bias=False,
            padding=0,
        )
        self.conv1d.weight.weight_loader = self._load_conv_weight
        self.dt_bias = nn.Parameter(torch.empty(self.local_v_heads))
        self.A_log = nn.Parameter(torch.empty(self.local_v_heads))
        self.dt_bias.weight_loader = self._load_head_weight
        self.A_log.weight_loader = self._load_head_weight
        self.norm = HybridRMSNorm(self.value_dim, eps=1e-6)
        self.out_proj = RowParallelLinear(
            self.num_v_heads * self.value_dim, config.hidden_size, bias=False, input_is_parallel=True
        )

    def _load_head_weight(self, param: nn.Parameter, loaded: torch.Tensor, name: str) -> None:
        tp = get_tp_group()
        per_rank = divide(self.num_v_heads, tp.size)
        param.data.copy_(loaded.narrow(0, tp.rank * per_rank, per_rank))

    def _load_conv_weight(self, param: nn.Parameter, loaded: torch.Tensor, name: str) -> None:
        """Convert global Q|K|V channel layout to this rank's V-head shard."""
        if loaded.ndim == 3 and loaded.shape[1] == 1:
            loaded = loaded.squeeze(1)
        q_end = self.num_k_heads * self.key_dim
        k_end = 2 * q_end
        q = loaded[:q_end].reshape(self.num_k_heads, self.key_dim, 1, -1)
        k = loaded[q_end:k_end].reshape(self.num_k_heads, self.key_dim, 1, -1)
        v = loaded[k_end:].reshape(self.num_v_heads, self.value_dim, 1, -1)
        tp = get_tp_group()
        local_k_heads = self.num_k_heads // tp.size
        local_v_heads = self.num_v_heads // tp.size
        combined = torch.cat([
            q.narrow(0, tp.rank * local_k_heads, local_k_heads),
            k.narrow(0, tp.rank * local_k_heads, local_k_heads),
            v.narrow(0, tp.rank * local_v_heads, local_v_heads),
        ], dim=0)
        param.data.copy_(combined.reshape(param.shape))

    def _project(self, hidden: torch.Tensor):
        if self.variant == "qwen3_next":
            q, k, v, z = self.in_proj_qkvz(hidden)
            b, a = self.in_proj_ba(hidden)
        else:
            q, k, v = self.in_proj_qkv(hidden)
            q = q.reshape(hidden.shape[0], self.local_k_heads, self.key_dim)
            k = k.reshape(hidden.shape[0], self.local_k_heads, self.key_dim)
            v = v.reshape(hidden.shape[0], self.local_v_heads, self.value_dim)
            z = self.in_proj_z(hidden).reshape(-1, self.local_v_heads, self.value_dim)
            a, b = self.in_proj_a(hidden), self.in_proj_b(hidden)
        return q, k, v, z, b, a

    def _convolve(
        self, channels: torch.Tensor, state: LayerState
    ) -> tuple[torch.Tensor, torch.Tensor]:
        initial = state.conv_state
        if initial is None:
            initial = channels.new_zeros(
                self.kernel_size - 1, channels.shape[-1]
            )
        history = torch.cat([initial, channels], dim=0)
        output = F.conv1d(
            history.transpose(0, 1).unsqueeze(0),
            self.conv1d.weight,
            padding=0,
            groups=self.conv1d.groups,
        ).squeeze(0).transpose(0, 1)
        return F.silu(output), history[-(self.kernel_size - 1) :].detach().clone()

    def forward(
        self,
        hidden: torch.Tensor,
        positions: torch.Tensor,
        state_manager: RecurrentStateManager,
    ) -> torch.Tensor:
        q, k, v, z, b, a = self._project(hidden)
        outputs: list[torch.Tensor] = []
        for active in state_manager.active:
            state = state_manager.layer_state(active.seq_id, self.layer_id)
            parts = [x[active.q_start : active.q_end] for x in (q, k, v, z, b, a)]
            qs, ks, vs, zs, bs, as_ = parts
            conv_input = torch.cat(
                [
                    qs.reshape(active.q_len, -1),
                    ks.reshape(active.q_len, -1),
                    vs.reshape(active.q_len, -1),
                ],
                dim=-1,
            )
            activated, state.conv_state = self._convolve(conv_input, state)
            qk_dim = self.local_k_heads * self.key_dim
            value_channels = self.local_v_heads * self.value_dim
            qs, ks, vs = activated.split(
                [qk_dim, qk_dim, value_channels], dim=-1
            )
            qs = qs.reshape(active.q_len, self.local_k_heads, self.key_dim)
            ks = ks.reshape(active.q_len, self.local_k_heads, self.key_dim)
            vs = vs.reshape(active.q_len, self.local_v_heads, self.value_dim)
            zs = zs.reshape(active.q_len, self.local_v_heads, self.value_dim)
            qs = qs * torch.rsqrt((qs * qs).sum(dim=-1, keepdim=True) + 1e-6)
            ks = ks * torch.rsqrt((ks * ks).sum(dim=-1, keepdim=True) + 1e-6)
            qs = qs / (self.key_dim**0.5)
            qs = qs.repeat_interleave(self.repeats, dim=1)
            ks = ks.repeat_interleave(self.repeats, dim=1)
            decay = -self.A_log.float().exp() * F.softplus(
                as_.float() + self.dt_bias.float()
            )
            recurrent, state.recurrent_state = _causal_recurrence(
                qs.transpose(0, 1),
                ks.transpose(0, 1),
                vs.transpose(0, 1),
                bs.sigmoid().transpose(0, 1),
                decay.transpose(0, 1),
                state.recurrent_state,
            )
            recurrent = recurrent.transpose(0, 1).to(zs.dtype)
            normalized = self.norm(recurrent)
            outputs.append((normalized * F.silu(zs)).reshape(active.q_len, -1))
            state_manager.commit_position(state, active.q_len)
        return self.out_proj(torch.cat(outputs, dim=0))
