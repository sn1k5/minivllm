"""Packed-sequence partial RoPE; text-only MRoPE positions are identical."""
from __future__ import annotations

import torch
from torch import nn


class PartialRotaryEmbedding(nn.Module):
    def __init__(
        self,
        head_dim: int,
        rotary_dim: int,
        max_position_embeddings: int,
        rope_parameters: dict,
    ) -> None:
        super().__init__()
        self.head_dim = head_dim
        self.rotary_dim = rotary_dim
        self.max_position_embeddings = max_position_embeddings
        parameters = dict(rope_parameters or {})
        self.rope_theta = float(parameters.get("rope_theta", 10000.0))
        inv_freq = 1.0 / (
            self.rope_theta
            ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32) / rotary_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        freqs = positions.float().unsqueeze(-1) * self.inv_freq.unsqueeze(0)
        return freqs.cos(), freqs.sin()


def apply_partial_rotary(
    query: torch.Tensor,
    key: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply NeoX-style rotation to a prefix of every head, preserving dtype."""

    def rotate(tensor: torch.Tensor) -> torch.Tensor:
        rotated = tensor[..., : cos.shape[-1] * 2]
        first, second = rotated.chunk(2, dim=-1)
        # [tokens, heads, rotary/2] after inserting the head dimension.
        c = cos.unsqueeze(1).to(rotated.dtype)
        s = sin.unsqueeze(1).to(rotated.dtype)
        first, second = (
            first * c - second * s,
            second * c + first * s,
        )
        return torch.cat([first, second, tensor[..., cos.shape[-1] * 2 :]], dim=-1)

    return rotate(query), rotate(key)
