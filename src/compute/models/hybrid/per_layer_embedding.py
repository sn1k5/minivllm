"""Qwen4 hashed n-gram PLE and its stateful dilated depthwise convolution."""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from .norms import HybridRMSNorm
from .state import RecurrentStateManager

_MASK64 = (1 << 64) - 1
_SPLITMIX_GAMMA = 0x9E3779B97F4A7C15


def _splitmix64(value: int) -> int:
    value = (value + _SPLITMIX_GAMMA) & _MASK64
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & _MASK64
    return (value ^ (value >> 31)) & _MASK64


def _nth_prime_after(start: int, count: int) -> int:
    def prime(value: int) -> bool:
        if value < 2:
            return False
        return all(value % divisor for divisor in range(2, int(math.sqrt(value)) + 1))

    value = start
    for _ in range(count):
        value += 1
        while not prime(value):
            value += 1
    return value


class NGramEmbedding(nn.Module):
    def __init__(self, config, embedding_dim: int, layer_index: int) -> None:
        super().__init__()
        self.ngram_size = config.ngram_size
        self.context_len = self.ngram_size - 1
        self.heads_per_ngram = config.heads_per_ngram
        self.ngram_heads = self.context_len * self.heads_per_ngram
        self.eos_token_id = (
            config.eos_token_id[0]
            if isinstance(config.eos_token_id, list)
            else config.eos_token_id
        )
        sizes, offsets, total = [], [], 0
        for head in range(self.ngram_heads):
            global_head = layer_index * self.ngram_heads + head
            size = _nth_prime_after(config.ngram_vocab_size_base - 1, global_head + 1)
            sizes.append(size)
            offsets.append(total)
            total += size
        multipliers = []
        multiplier_max = ((1 << 63) - 1) // max(config.vocab_size, 1)
        half_bound = max(1, multiplier_max // 2)
        base_seed = config.seed + 10007 * layer_index
        for index in range(self.ngram_size):
            value = (base_seed + _SPLITMIX_GAMMA * (index + 1)) & _MASK64
            multipliers.append(2 * (_splitmix64(value) % half_bound) + 1)
        self.register_buffer("layer_multipliers", torch.tensor(multipliers, dtype=torch.long))
        self.register_buffer("ngram_heads_vocab_sizes", torch.tensor(sizes, dtype=torch.long))
        self.register_buffer("ngram_heads_offsets", torch.tensor(offsets, dtype=torch.long))
        padded = math.ceil(total / config.make_ngram_vocab_size_divisible_by)
        padded *= config.make_ngram_vocab_size_divisible_by
        self.ngram_embedding = nn.Embedding(
            padded, embedding_dim // self.ngram_heads
        )

    def _shift(self, tokens: torch.Tensor, shift: int) -> torch.Tensor:
        if shift == 0:
            return tokens
        positions = torch.arange(tokens.shape[0], device=tokens.device)
        eos_positions = torch.where(tokens == self.eos_token_id, positions, -1)
        previous = torch.cat([tokens.new_full((1,), -1), eos_positions.cummax(0).values[:-1]])
        valid = (positions - previous - 1 >= shift) & (positions - shift >= 0)
        shifted = tokens[(positions - shift).clamp_min(0)]
        return torch.where(valid, shifted, tokens.new_full((), self.eos_token_id))

    def forward(self, tokens: torch.Tensor, previous_context: torch.Tensor | None):
        if previous_context is None:
            previous_context = tokens.new_full((self.context_len,), self.eos_token_id)
        history = torch.cat([previous_context, tokens])
        shifted = [self._shift(history, shift) for shift in range(self.ngram_size)]
        blocks = []
        for ngram in range(2, self.ngram_size + 1):
            start = (ngram - 2) * self.heads_per_ngram
            end = start + self.heads_per_ngram
            mixed = shifted[0] * self.layer_multipliers[0]
            for position in range(1, ngram):
                mixed = torch.bitwise_xor(mixed, shifted[position] * self.layer_multipliers[position])
            ids = mixed.unsqueeze(-1).remainder(self.ngram_heads_vocab_sizes[start:end])
            blocks.append(ids + self.ngram_heads_offsets[start:end])
        ids = torch.cat(blocks, dim=-1)[-tokens.shape[0] :]
        next_context = history[-self.context_len :].clone()
        return self.ngram_embedding(ids).flatten(-2), next_context


class PerLayerEmbedding(nn.Module):
    """Inject lexical features into every hyper-connection stream."""

    def __init__(self, config, layer_id: int, layer_index: int) -> None:
        super().__init__()
        self.layer_id = layer_id
        self.streams = config.hc_count
        self.hidden_size = config.hidden_size
        channels = self.streams * self.hidden_size
        self.ple_embedding = NGramEmbedding(config, config.ple_embed_dim, layer_index)
        self.key_proj = nn.Linear(config.ple_embed_dim, channels, bias=False)
        self.value_proj = nn.Linear(config.ple_embed_dim, self.hidden_size, bias=False)
        norm = lambda: HybridRMSNorm(
            channels,
            eps=config.rms_norm_eps,
            zero_centered=True,
            group_size=self.hidden_size,
        )
        self.norm_key, self.norm_query, self.norm_conv = norm(), norm(), norm()
        self.conv1d = nn.Conv1d(
            channels,
            channels,
            config.ple_conv_kernel_size,
            groups=channels,
            dilation=config.ngram_size,
            bias=False,
        )
        self.history_len = (config.ple_conv_kernel_size - 1) * config.ngram_size

    def forward(
        self,
        hidden: torch.Tensor,
        input_ids: torch.Tensor,
        states: RecurrentStateManager,
    ) -> torch.Tensor:
        # Projection weights are shared across requests; only token history is per request.
        key_inputs, slices = [], []
        for active in states.active:
            ids = input_ids[active.q_start : active.q_end]
            state = states.layer_state(active.seq_id, self.layer_id)
            embedded, state.ple_token_context = self.ple_embedding(
                ids, state.ple_token_context
            )
            key_inputs.append(embedded)
            slices.append(active)
        embeddings = torch.cat(key_inputs)
        key = self.norm_key(self.key_proj(embeddings)).unflatten(-1, (self.streams, self.hidden_size))
        value = self.value_proj(embeddings)
        query = self.norm_query(hidden).unflatten(-1, (self.streams, self.hidden_size))
        gate = (key * query).sum(dim=-1, keepdim=True) / math.sqrt(self.hidden_size)
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        gated = gate.sigmoid() * value.unsqueeze(-2)
        normalized = self.norm_conv(gated.flatten(-2))
        outputs = []
        for active in slices:
            state = states.layer_state(active.seq_id, self.layer_id)
            current = normalized[active.q_start : active.q_end]
            initial = state.ple_conv_state
            if initial is None:
                initial = current.new_zeros(self.history_len, current.shape[-1])
            history = torch.cat([initial, current], dim=0)
            conv = F.conv1d(
                history.transpose(0, 1).unsqueeze(0),
                self.conv1d.weight,
                dilation=self.conv1d.dilation[0],
                groups=self.conv1d.groups,
            ).squeeze(0).transpose(0, 1)
            state.ple_conv_state = history[-self.history_len :].detach().clone()
            raw = gated.flatten(-2)[active.q_start : active.q_end]
            outputs.append(raw + F.silu(conv))
        return torch.cat(outputs).to(hidden.dtype)
