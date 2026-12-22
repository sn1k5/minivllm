"""Official Hugging Face tiny-model parity for hybrid Qwen implementations.

These tests use no network and no pretrained checkpoint.  They catch semantic errors
that full-vs-chunked self-consistency alone cannot catch (projection order, norms,
activation functions, residual wiring and sparse-attention behavior).
"""
import torch
import pytest

from src.distributed.parallel_state import initialize_model_parallel
from src.compute.kv_pool import KVPool
from src.compute.models.qwen3_next import Qwen3NextForCausalLM
from src.compute.models.qwen4 import Qwen4ForCausalLM
from .test_hybrid_models import _base, _forward


@pytest.fixture(autouse=True)
def single_process_parallel():
    initialize_model_parallel(1, 1, 0, 0)


def _pool(config):
    return KVPool(
        config,
        num_blocks=2,
        block_size=256,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )


def test_qwen3_next_matches_huggingface_with_its_weights():
    transformers = pytest.importorskip("transformers")
    config_module = pytest.importorskip(
        "transformers.models.qwen3_next.configuration_qwen3_next"
    )
    model_module = pytest.importorskip(
        "transformers.models.qwen3_next.modeling_qwen3_next"
    )
    config = config_module.Qwen3NextConfig(**vars(_base("qwen3_next")))
    torch.manual_seed(0)
    reference = model_module.Qwen3NextForCausalLM(config).eval()
    local = Qwen3NextForCausalLM(config).eval()
    local.load_weights(reference.state_dict().items())
    ids = [1, 2, 3, 4]
    with torch.no_grad():
        expected = reference(torch.tensor([ids])).logits[0]
        actual = local.compute_logits(_forward(local, _pool(config), ids, 0))
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)


def test_qwen3_next_moe_matches_huggingface_with_its_weights():
    pytest.importorskip("transformers")
    config_module = pytest.importorskip(
        "transformers.models.qwen3_next.configuration_qwen3_next"
    )
    model_module = pytest.importorskip(
        "transformers.models.qwen3_next.modeling_qwen3_next"
    )
    from src.moe.parallel import MoEParallelConfig

    values = vars(_base("qwen3_next"))
    values.update(
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=12,
        shared_expert_intermediate_size=24,
        norm_topk_prob=True,
        decoder_sparse_step=1,
    )
    config = config_module.Qwen3NextConfig(**values)
    torch.manual_seed(0)
    reference = model_module.Qwen3NextForCausalLM(config).eval()
    parallel = MoEParallelConfig(
        tp_size=1, tp_rank=0, ep_size=1, ep_rank=0,
        use_ep=False, fused_backend="torch",
    )
    local = Qwen3NextForCausalLM(config, parallel=parallel).eval()
    local.load_weights(reference.state_dict().items())
    ids = [1, 2, 3, 4]
    with torch.no_grad():
        expected = reference(torch.tensor([ids])).logits[0]
        actual = local.compute_logits(_forward(local, _pool(config), ids, 0))
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)


def test_qwen4_matches_huggingface_text_model_with_its_weights():
    pytest.importorskip("transformers")
    config_module = pytest.importorskip("transformers.models.qwen4.configuration_qwen4")
    model_module = pytest.importorskip("transformers.models.qwen4.modeling_qwen4")
    config = config_module.Qwen4TextConfig(**vars(_base("qwen4")))
    torch.manual_seed(0)
    reference = model_module.Qwen4TextModel(config).eval()
    local = Qwen4ForCausalLM(config).eval()
    # Qwen4TextModel intentionally has no LM head; every text-model parameter is loaded.
    local.load_weights(
        (("model." + name, weight) for name, weight in reference.state_dict().items()),
        strict=False,
    )
    ids = [1, 2, 3, 4]
    with torch.no_grad():
        expected = reference(torch.tensor([ids])).last_hidden_state[0]
        actual = _forward(local, _pool(config), ids, 0)
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)


def test_qwen4_moe_ple_matches_official_and_chunked_prefill():
    pytest.importorskip("transformers")
    config_module = pytest.importorskip(
        "transformers.models.qwen4_moe.configuration_qwen4_moe"
    )
    model_module = pytest.importorskip("transformers.models.qwen4_moe.modeling_qwen4_moe")
    from src.moe.parallel import MoEParallelConfig

    values = vars(_base("qwen4_moe"))
    values.update(
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=12,
        shared_expert_intermediate_size=24,
        norm_topk_prob=True,
        ple_layer_ids=[1],
        ple_embed_dim=16,
        ngram_size=3,
        heads_per_ngram=1,
        ngram_vocab_size_base=64,
        make_ngram_vocab_size_divisible_by=8,
        seed=123,
        eos_token_id=63,
    )
    config = config_module.Qwen4MoeTextConfig(**values)
    torch.manual_seed(0)
    reference = model_module.Qwen4MoeTextModel(config).eval()
    parallel = MoEParallelConfig(
        tp_size=1, tp_rank=0, ep_size=1, ep_rank=0,
        use_ep=False, fused_backend="torch",
    )
    local = Qwen4ForCausalLM(config, parallel=parallel).eval()
    local.load_weights(
        (("model." + name, weight) for name, weight in reference.state_dict().items()),
        strict=False,
    )
    ids = [1, 2, 3, 4]
    with torch.no_grad():
        expected = reference(torch.tensor([ids])).last_hidden_state[0]
        actual = _forward(local, _pool(config), ids, 0)
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)

    local.recurrent_states.release([0])
    split_pool = _pool(config)
    with torch.no_grad():
        _forward(local, split_pool, ids[:2], 0)
        split = _forward(local, split_pool, ids, 2)
    torch.testing.assert_close(split, actual[-2:], atol=2e-6, rtol=2e-5)
