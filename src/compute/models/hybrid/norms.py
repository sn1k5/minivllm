"""Normalization variants used by Qwen hybrid blocks."""
from __future__ import annotations

import torch
from torch import nn


class HybridRMSNorm(nn.Module):
    """RMSNorm with explicit residual, zero-centered and multi-channel options."""

    def __init__(
        self,
        hidden_size: int,
        *,
        eps: float = 1e-6,
        has_residual: bool = False,
        zero_centered: bool = False,
        channels: int | None = None,
        group_size: int | None = None,
    ) -> None:
        super().__init__()
        self.weight = nn.Parameter(
            torch.zeros(hidden_size) if zero_centered else torch.ones(hidden_size)
        )
        self.channel_weight = (
            nn.Parameter(torch.ones(channels)) if channels is not None else None
        )
        self.variance_epsilon = eps
        self.has_residual = has_residual
        self.zero_centered = zero_centered
        self.group_size = group_size

    def _norm(self, hidden: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden.dtype
        hidden = hidden.float()
        group_size = self.group_size or hidden.shape[-1]
        if hidden.shape[-1] % group_size:
            raise ValueError("hidden size must be divisible by RMS norm group_size")
        grouped = hidden.unflatten(-1, (-1, group_size))
        grouped = grouped * torch.rsqrt(
            grouped.pow(2).mean(-1, keepdim=True) + self.variance_epsilon
        )
        hidden = grouped.flatten(-2)
        weight = self.weight + 1 if self.zero_centered else self.weight
        hidden = hidden.to(input_dtype) * weight
        if self.channel_weight is not None:
            # [tokens, streams, hidden] -> scale one weight per stream.
            hidden = hidden * self.channel_weight.reshape(1, -1, 1)
        return hidden

    def forward(
        self,
        hidden: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if not self.has_residual:
            return self._norm(hidden)
        if residual is not None:
            hidden = hidden + residual
        residual = hidden
        return self._norm(hidden), residual
