"""Qwen4 hyper-connection residual mixing with an explicit flattened layout."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .hybrid.norms import HybridRMSNorm


class GatedResidual(nn.Module):
    """Map ``[tokens, streams * hidden]`` to a mixed input and optional injection.

    ``combine=True`` is used inside decoder layers; the model's final mixer uses
    ``combine=False`` and returns only the mixed hidden state.
    """

    def __init__(self, config, *, combine: bool) -> None:
        super().__init__()
        self.hc_count = config.hc_count
        self.hidden_size = config.hidden_size
        channels = self.hc_count * self.hidden_size
        self.hc_norm = HybridRMSNorm(
            channels,
            eps=config.rms_norm_eps,
            zero_centered=True,
            group_size=self.hidden_size,
        )
        self.input_mix_weight_down = nn.Linear(channels, config.hc_lowrank, bias=False)
        self.input_mix_weight_up = nn.Linear(config.hc_lowrank, channels, bias=False)
        self.block_inject_weight = (
            nn.Linear(channels, self.hc_count, bias=False) if combine else None
        )

    def forward(self, hyper_input: torch.Tensor):
        if hyper_input.shape[-1] != self.hc_count * self.hidden_size:
            raise ValueError("invalid Qwen4 hyper-connection feature width")
        normed = self.hc_norm(hyper_input)
        mix = F.silu(self.input_mix_weight_down(normed) / self.hc_count)
        mix = self.input_mix_weight_up(mix).sigmoid().unflatten(
            -1, (self.hc_count, self.hidden_size)
        )
        mixed = (mix * normed.unflatten(-1, (self.hc_count, self.hidden_size))).mean(-2)
        if self.block_inject_weight is None:
            return mixed
        injection = 2 * self.block_inject_weight(normed / self.hc_count).sigmoid()
        return mixed, hyper_input, injection
