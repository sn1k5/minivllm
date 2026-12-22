"""Request-owned recurrent state for hybrid attention models.

Unlike KV cache, a gated-delta state is a small *summary* of the whole prefix.  Its
position must therefore match the scheduler's cached-token count.  The manager makes
that invariant explicit instead of hiding mutable state inside individual layers.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch

from ....data.sequence import Sequence


@dataclass
class LayerState:
    position: int = 0
    conv_state: torch.Tensor | None = None
    recurrent_state: torch.Tensor | None = None
    # Qwen4 sparse indexer: completed L2 group means and the current raw tail.
    indexer_keys: list[torch.Tensor] = field(default_factory=list)
    indexer_key_positions: list[torch.Tensor] = field(default_factory=list)
    indexer_cos: list[torch.Tensor] = field(default_factory=list)
    indexer_tail: torch.Tensor | None = None
    indexer_tail_cos: torch.Tensor | None = None
    indexer_tail_sin: torch.Tensor | None = None
    indexer_tail_start: int = 0
    ple_token_context: torch.Tensor | None = None
    ple_conv_state: torch.Tensor | None = None


@dataclass(frozen=True)
class ActiveSequence:
    seq_id: int
    q_start: int
    q_end: int
    cached_tokens: int

    @property
    def q_len(self) -> int:
        return self.q_end - self.q_start


class RecurrentStateManager:
    """Own all non-KV layer state and bind one packed Batch to each forward."""

    def __init__(self) -> None:
        self._sequences: dict[int, dict[int, LayerState]] = {}
        self.active: list[ActiveSequence] = []

    def begin_batch(self, seqs: list[Sequence]) -> None:
        active: list[ActiveSequence] = []
        q_start = 0
        for seq in seqs:
            q_end = q_start + seq.num_scheduled_tokens
            cached = len(seq) - seq.num_scheduled_tokens
            active.append(ActiveSequence(seq.seq_id, q_start, q_end, cached))
            layers = self._sequences.setdefault(seq.seq_id, {})
            for layer_id, state in layers.items():
                if state.position == cached:
                    continue
                if cached == 0:
                    # Recompute preemption: KV and recurrent state restart together.
                    layers[layer_id] = LayerState()
                    continue
                raise RuntimeError(
                    f"recurrent state mismatch for seq={seq.seq_id} layer={layer_id}: "
                    f"state position={state.position}, scheduler cached={cached}. "
                    "Hybrid prefix reuse/swap requires block-level state snapshots."
                )
            q_start = q_end
        self.active = active

    def layer_state(self, seq_id: int, layer_id: int) -> LayerState:
        return self._sequences.setdefault(seq_id, {}).setdefault(layer_id, LayerState())

    def commit_position(self, state: LayerState, tokens: int) -> None:
        state.position += tokens

    def release(self, seq_ids: list[int]) -> None:
        for seq_id in seq_ids:
            self._sequences.pop(seq_id, None)

    def clear(self) -> None:
        self._sequences.clear()
        self.active = []

    def memory_bytes(self) -> int:
        total = 0
        for layers in self._sequences.values():
            for state in layers.values():
                for tensor in (
                    state.conv_state,
                    state.recurrent_state,
                    state.indexer_tail,
                    state.ple_token_context,
                    state.ple_conv_state,
                ):
                    if tensor is not None:
                        total += tensor.numel() * tensor.element_size()
                total += sum(t.numel() * t.element_size() for t in state.indexer_keys)
                total += sum(t.numel() * t.element_size() for t in state.indexer_key_positions)
        return total
