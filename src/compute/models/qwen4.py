"""Qwen4 dense/MoE text model with QSA, GDN, hyper-connections and PLE."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from ...distributed.parallel_state import get_pp_group
from ...distributed.utils import IntermediateTensors, get_pp_indices
from ...moe.block import SparseMoeBlock
from ..layers.linear import MergedColumnParallelLinear, RowParallelLinear
from ..layers.vocab_parallel import ParallelLMHead, VocabParallelEmbedding
from .hybrid.attention import HybridAttention
from .hybrid.gated_delta import GatedDeltaNet
from .hybrid.norms import HybridRMSNorm
from .hybrid.per_layer_embedding import PerLayerEmbedding
from .hybrid.rotary import PartialRotaryEmbedding
from .hybrid.state import RecurrentStateManager
from .hyperconnection import GatedResidual
from .registry import layer_types, text_config


class Qwen4MLP(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(
            config.hidden_size, [config.intermediate_size] * 2, bias=False
        )
        self.down_proj = RowParallelLinear(
            config.intermediate_size, config.hidden_size, bias=False, input_is_parallel=True
        )

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        gate, up = self.gate_up_proj(hidden).chunk(2, dim=-1)
        return self.down_proj(F.silu(gate) * up)


class Qwen4DecoderLayer(nn.Module):
    def __init__(
        self, config, layer_id: int, kv_layer_id: int | None, parallel,
        ple_layer_index: int | None = None,
    ) -> None:
        super().__init__()
        self.layer_type = layer_types(config)[layer_id]
        if self.layer_type == "linear_attention":
            self.linear_attn = GatedDeltaNet(config, layer_id, variant="qwen4")
        else:
            self.self_attn = HybridAttention(config, layer_id, sparse=True)
            self.self_attn.attn.layer_id = kv_layer_id
        self.mlp = (
            SparseMoeBlock(config, parallel)
            if int(getattr(config, "num_experts", 0) or 0) > 0
            else Qwen4MLP(config)
        )
        self.attn_hyper_connection = GatedResidual(config, combine=True)
        self.mlp_hyper_connection = GatedResidual(config, combine=True)
        self.ple = (
            PerLayerEmbedding(config, layer_id, ple_layer_index)
            if ple_layer_index is not None else None
        )

    def forward(
        self,
        hidden: torch.Tensor,
        positions: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        state_manager: RecurrentStateManager,
        attn_metadata,
        input_ids: torch.Tensor,
    ) -> torch.Tensor:
        if self.ple is not None:
            hidden = hidden + self.ple(hidden, input_ids, state_manager)
        mixed, hyper_input, injection = self.attn_hyper_connection(hidden)
        if self.layer_type == "linear_attention":
            branch = self.linear_attn(mixed, positions, state_manager)
        else:
            branch = self.self_attn(
                mixed, positions, cos, sin, state_manager, attn_metadata
            )
        hidden = hyper_input + (
            branch.unsqueeze(1) * injection.unsqueeze(-1)
        ).flatten(-2)
        mixed, hyper_input, injection = self.mlp_hyper_connection(hidden)
        branch = self.mlp(mixed)
        return hyper_input + (
            branch.unsqueeze(1) * injection.unsqueeze(-1)
        ).flatten(-2)


class Qwen4Model(nn.Module):
    def __init__(self, config, *, parallel=None) -> None:
        super().__init__()
        config = text_config(config)
        pp = get_pp_group()
        start, end = pp.layer_range or get_pp_indices(
            config.num_hidden_layers, pp.group_rank, pp.size
        )
        if start is None:
            start, end = 0, config.num_hidden_layers
        self.start_layer, self.end_layer = start, end
        self.hc_count = config.hc_count
        self.embed_tokens = (
            VocabParallelEmbedding(config.vocab_size, config.hidden_size)
            if pp.is_first_rank
            else None
        )
        types = layer_types(config)
        ple_layer_ids = list(getattr(config, "ple_layer_ids", None) or [])
        self.layers = nn.ModuleList()
        for layer_id in range(start, end):
            kv_id = sum(
                t in {"full_attention", "indexed_attention"}
                for t in types[start:layer_id]
            )
            self.layers.append(
                Qwen4DecoderLayer(
                    config,
                    layer_id,
                    kv_id if types[layer_id] in {"full_attention", "indexed_attention"} else None,
                    parallel,
                    ple_layer_ids.index(layer_id + 1)
                    if layer_id + 1 in ple_layer_ids else None,
                )
            )
        self.hyper_connection_mixer = (
            GatedResidual(config, combine=False) if pp.is_last_rank else None
        )
        rope = getattr(config, "rope_parameters", {})
        rotary_dim = int(config.head_dim * getattr(config, "partial_rotary_factor", 1.0))
        self.rotary_emb = PartialRotaryEmbedding(
            config.head_dim, rotary_dim, config.max_position_embeddings, rope
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        attn_metadata,
        intermediate: IntermediateTensors | None,
        state_manager: RecurrentStateManager,
    ) -> torch.Tensor:
        if intermediate is not None:
            hidden = intermediate["hidden_states"]
        else:
            hidden = self.embed_tokens(input_ids).repeat(1, self.hc_count)
        cos, sin = self.rotary_emb(positions)
        for layer in self.layers:
            hidden = layer(
                hidden, positions, cos, sin, state_manager, attn_metadata, input_ids
            )
        if self.hyper_connection_mixer is not None:
            return self.hyper_connection_mixer(hidden)
        return IntermediateTensors(
            hidden_states=hidden,
            residual=hidden.new_empty(0),
        )


class Qwen4ForCausalLM(nn.Module):
    """One implementation covers qwen4 and qwen4_moe text configurations."""

    def __init__(self, hf_config, *, parallel=None) -> None:
        super().__init__()
        config = text_config(hf_config)
        self.config = config
        self.model = Qwen4Model(config, parallel=parallel)
        self.lm_head = ParallelLMHead(config.hidden_size, config.vocab_size)
        self.recurrent_states = RecurrentStateManager()

    def begin_hybrid_batch(self, seqs) -> None:
        self.recurrent_states.begin_batch(seqs)

    def forward(self, input_ids, positions, attn_metadata, intermediate=None):
        return self.model(
            input_ids, positions, attn_metadata, intermediate, self.recurrent_states
        )

    def argmax(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.lm_head.argmax(hidden)

    def load_weights(self, weights, *, strict: bool = True) -> None:
        from .weight_loading import load_hybrid_weights

        load_hybrid_weights(self, weights, strict=strict)

    def compute_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.lm_head(hidden)
