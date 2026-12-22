"""Qwen3-Next hybrid linear/full-attention model (text inference)."""
from __future__ import annotations

import torch
from torch import nn

from ...distributed.parallel_state import get_pp_group
from ...distributed.utils import get_pp_indices
from ...distributed.utils import IntermediateTensors, PPMissingLayer
from ..layers.activation import SiluAndMul
from ..layers.linear import MergedColumnParallelLinear, RowParallelLinear
from ..layers.vocab_parallel import ParallelLMHead, VocabParallelEmbedding
from .hybrid.attention import HybridAttention
from .hybrid.gated_delta import GatedDeltaNet
from .hybrid.norms import HybridRMSNorm
from .hybrid.rotary import PartialRotaryEmbedding
from .hybrid.state import RecurrentStateManager
from .registry import layer_types, text_config
from ...moe.block import SparseMoeBlock


class Qwen3NextMLP(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(
            config.hidden_size, [config.intermediate_size] * 2, bias=False
        )
        self.down_proj = RowParallelLinear(
            config.intermediate_size, config.hidden_size, bias=False, input_is_parallel=True
        )
        self.act_fn = SiluAndMul()

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.gate_up_proj(hidden)))


class Qwen3NextDecoderLayer(nn.Module):
    def __init__(self, config, layer_id: int, kv_layer_id: int | None, parallel) -> None:
        super().__init__()
        self.layer_type = layer_types(config)[layer_id]
        self.input_layernorm = HybridRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps, zero_centered=True
        )
        self.post_attention_layernorm = HybridRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps, zero_centered=True
        )
        if self.layer_type == "linear_attention":
            self.linear_attn = GatedDeltaNet(
                config, layer_id, variant="qwen3_next"
            )
        else:
            self.self_attn = HybridAttention(config, layer_id, sparse=False)
            self.self_attn.attn.layer_id = kv_layer_id
        self.mlp = (
            SparseMoeBlock(config, parallel)
            if int(getattr(config, "num_experts", 0) or 0) > 0
            else Qwen3NextMLP(config)
        )

    def forward(
        self,
        hidden: torch.Tensor,
        positions: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        state_manager: RecurrentStateManager,
        attn_metadata,
    ) -> torch.Tensor:
        residual = hidden
        normalized = self.input_layernorm(hidden)
        if self.layer_type == "linear_attention":
            mixed = self.linear_attn(normalized, positions, state_manager)
        else:
            mixed = self.self_attn(
                normalized, positions, cos, sin, state_manager, attn_metadata
            )
        hidden = residual + mixed
        return hidden + self.mlp(self.post_attention_layernorm(hidden))


class Qwen3NextModel(nn.Module):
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
        self.embed_tokens = (
            VocabParallelEmbedding(config.vocab_size, config.hidden_size)
            if pp.is_first_rank
            else None
        )
        types = layer_types(config)
        self.layers = nn.ModuleList()
        for layer_id in range(start, end):
            kv_id = sum(t == "full_attention" for t in types[start:layer_id])
            self.layers.append(
                Qwen3NextDecoderLayer(
                    config,
                    layer_id,
                    kv_id if types[layer_id] == "full_attention" else None,
                    parallel,
                )
            )
        self.norm = (
            HybridRMSNorm(config.hidden_size, eps=config.rms_norm_eps, zero_centered=True)
            if pp.is_last_rank
            else None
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
            hidden = self.embed_tokens(input_ids)
        cos, sin = self.rotary_emb(positions)
        for layer in self.layers:
            hidden = layer(
                hidden, positions, cos, sin, state_manager, attn_metadata
            )
        if self.norm is not None:
            return self.norm(hidden)
        return IntermediateTensors(
            hidden_states=hidden,
            residual=hidden.new_empty(0),
        )


class Qwen3NextForCausalLM(nn.Module):
    def __init__(self, hf_config, *, parallel=None) -> None:
        super().__init__()
        config = text_config(hf_config)
        self.config = config
        self.model = Qwen3NextModel(config, parallel=parallel)
        self.lm_head = ParallelLMHead(config.hidden_size, config.vocab_size)
        self.logits_processor = self.compute_logits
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
