"""CPU correctness tests for routed expert-weight offload."""
import torch

from src.moe.experts import Experts
from src.moe.offload import ExpertWeightCache
from src.moe.parallel import MoEParallelConfig


def _cache(capacity=2):
    w13 = torch.arange(4 * 4 * 3, dtype=torch.float32).reshape(4, 4, 3)
    w2 = torch.arange(4 * 3 * 2, dtype=torch.float32).reshape(4, 3, 2)
    cache = ExpertWeightCache(w13, w2, capacity=capacity, pin_memory=False, prefetch=False)
    cache.prepare(torch.device("cpu"))
    return cache


def test_remote_only_ep_route_preserves_sentinel():
    ids = torch.tensor([[-1, -1]], dtype=torch.long)
    packed = _cache().pack(ids, torch.device("cpu"))
    assert packed.remapped_ids.tolist() == ids.tolist()
    assert packed.w13.shape[0] == packed.w2.shape[0] == 0


def test_duplicate_routes_share_one_physical_expert():
    ids = torch.tensor([[2, 0, 2, -1]])
    packed = _cache().pack(ids, torch.device("cpu"))
    assert packed.remapped_ids.tolist() == [[1, 0, 1, -1]]
    assert torch.equal(packed.w13[1], _cache().host_w13[2])


def test_lru_eviction_and_reload_metrics():
    cache = _cache(capacity=2)
    cache.pack(torch.tensor([0]), torch.device("cpu"))
    cache.pack(torch.tensor([1]), torch.device("cpu"))
    cache.pack(torch.tensor([0]), torch.device("cpu"))
    assert cache.stats()["hits"] == 1
    cache.pack(torch.tensor([2]), torch.device("cpu"))
    assert 1 not in cache._cache
    cache.pack(torch.tensor([1]), torch.device("cpu"))
    assert cache.stats()["misses"] == 4


def test_invalid_local_expert_is_rejected():
    cache = _cache()
    try:
        cache.pack(torch.tensor([4]), torch.device("cpu"))
    except IndexError:
        pass
    else:
        raise AssertionError("out-of-range expert id must fail loudly")


def test_expert_cache_publishes_to_shared_metrics():
    from src.metrics.metrics import metrics

    cache = _cache(capacity=1)
    before_misses = metrics.expert_cache_misses.value()
    before_bytes = metrics.expert_offload_bytes.value()
    cache.pack(torch.tensor([0]), torch.device("cpu"))
    assert metrics.expert_cache_misses.value() == before_misses + 1
    assert metrics.expert_offload_bytes.value() > before_bytes
    assert f"minivllm_expert_cache_resident {cache.stats()['resident']:g}" in metrics.render()


def test_experts_offload_publishes_each_miss_once():
    from src.metrics.metrics import metrics

    parallel = MoEParallelConfig(
        tp_size=1, tp_rank=0, ep_size=1, ep_rank=0, use_ep=False,
        fused_backend="torch", expert_offload=True, expert_cache_size=2,
    )
    experts = Experts(2, 3, 2, parallel)
    before = metrics.expert_cache_misses.value()
    experts(
        torch.randn(2, 3),
        torch.tensor([[0, 1], [1, 0]]),
        torch.ones(2, 2),
    )
    assert metrics.expert_cache_misses.value() == before + 2


def test_experts_remote_route_returns_zero_on_cpu():
    parallel = MoEParallelConfig(
        tp_size=1, tp_rank=0, ep_size=2, ep_rank=0, use_ep=True,
        fused_backend="torch", expert_offload=True, expert_cache_size=1,
    )
    experts = Experts(4, 3, 2, parallel)
    output = experts(
        torch.randn(2, 3),
        torch.tensor([[2, 3], [3, 2]]),
        torch.ones(2, 2),
    )
    assert torch.equal(output, torch.zeros_like(output))
