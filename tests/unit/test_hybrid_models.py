"""Tiny CPU forward/state tests for Qwen3-Next and Qwen4."""
from __future__ import annotations

from types import SimpleNamespace

import torch
import pytest

from src.distributed.parallel_state import initialize_model_parallel
from src.compute.kv_pool import KVPool
from src.compute.layers.attention import AttnInputs, AttnMetadata, attention_context, set_attention_backend
from src.compute.models.qwen3_next import Qwen3NextForCausalLM
from src.compute.models.qwen4 import Qwen4ForCausalLM
from src.data.sequence import Sequence


@pytest.fixture(autouse=True)
def single_process_parallel():
    initialize_model_parallel(1, 1, 0, 0)

def _base(model_type: str):
    return SimpleNamespace(
        model_type=model_type,
        hidden_size=32,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        num_hidden_layers=2,
        layer_types=["linear_attention", "full_attention"],
        intermediate_size=48,
        moe_intermediate_size=48,
        num_experts=0,
        vocab_size=64,
        max_position_embeddings=128,
        rms_norm_eps=1e-6,
        rms_norm_group_size=32,
        rope_parameters={"rope_theta": 10000.0},
        partial_rotary_factor=1.0,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_conv_kernel_dim=3,
        attention_bias=True,
        tie_word_embeddings=False,
        hc_count=2,
        hc_lowrank=16,
        indexer_n_heads=4,
        indexer_kv_heads=1,
        indexer_head_dim=8,
        indexer_compress_ratio=2,
        indexer_budget=4,
        ple_layer_ids=[],
    )


def _seq(tokens: list[int], start: int) -> Sequence:
    seq = Sequence(tokens, block_size=256, seq_id=7)
    seq.num_scheduled_tokens = len(tokens) - start
    seq.num_cached_tokens = start
    return seq


def _forward(model, kv, tokens: list[int], start: int):
    seq = _seq(tokens, start)
    model.begin_hybrid_batch([seq])
    count = len(tokens) - start
    positions = torch.arange(start, len(tokens), dtype=torch.long)
    slot_mapping = torch.arange(start, len(tokens), dtype=torch.int32)
    has_cache = start > 0
    blocks = torch.tensor([[0]], dtype=torch.int32) if has_cache else None
    attn = AttnInputs(
        slot_mapping=slot_mapping,
        is_prefill=True,
        cu_seqlens_q=torch.tensor([0, count], dtype=torch.int32),
        cu_seqlens_k=torch.tensor([0, len(tokens)], dtype=torch.int32),
        max_seqlen_q=count,
        max_seqlen_k=len(tokens),
        block_tables=blocks,
    )
    meta = AttnMetadata(kv_cache=kv.kv_cache, kv_scale=None)
    with attention_context(meta):
        return model(torch.tensor(seq.token_ids[-count:], dtype=torch.long), positions, attn)


def _initialize(model):
    torch.manual_seed(7)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.uniform_(-0.02, 0.02)


def _check_split_equals_full(model) -> None:
    set_attention_backend("torch")
    _initialize(model)
    full_kv = KVPool(model.config, num_blocks=2, block_size=256, device=torch.device("cpu"), dtype=torch.float32)
    split_kv = KVPool(model.config, num_blocks=2, block_size=256, device=torch.device("cpu"), dtype=torch.float32)
    tokens = [1, 2, 3, 4]
    full = _forward(model, full_kv, tokens, 0)
    _forward(model, split_kv, tokens[:2], 0)
    split = _forward(model, split_kv, tokens, 2)
    torch.testing.assert_close(full[2:], split, rtol=2e-4, atol=2e-5)
    assert all(
        state.position == 4
        for state in model.recurrent_states._sequences[7].values()
    )


def test_qwen3_next_chunked_prefill_cpu():
    _check_split_equals_full(Qwen3NextForCausalLM(_base("qwen3_next")))


def test_qwen4_chunked_prefill_and_sparse_indexer_cpu():
    _check_split_equals_full(Qwen4ForCausalLM(_base("qwen4")))
