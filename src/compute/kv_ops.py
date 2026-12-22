from __future__ import annotations

import torch

from .kv_reference import gather_kv_reference, store_kvcache_reference

try:
    import triton
    import triton.language as tl
except ImportError:  # CPU-only development still uses the reference operators below.
    class _MissingTriton:
        @staticmethod
        def jit(function):
            return function

    triton = _MissingTriton()
    tl = None


@triton.jit
def _store_kvcache_kernel(
    key_ptr,
    key_stride,
    value_ptr,
    value_stride,
    k_cache_ptr,
    v_cache_ptr,
    slot_mapping_ptr,
    D: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    idx = tl.program_id(0)
    slot = tl.load(slot_mapping_ptr + idx)
    if slot == -1:
        return
    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < D
    key_offsets = idx * key_stride + offsets
    value_offsets = idx * value_stride + offsets
    key = tl.load(key_ptr + key_offsets, mask=mask, other=0.0)
    value = tl.load(value_ptr + value_offsets, mask=mask, other=0.0)
    cache_offsets = slot * D + offsets
    tl.store(k_cache_ptr + cache_offsets, key, mask=mask)
    tl.store(v_cache_ptr + cache_offsets, value, mask=mask)


def store_kvcache(
    key: torch.Tensor,
    value: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    scale: torch.Tensor | None = None,
) -> None:
    """KV 写入页池。scale 非 None 时走 FP8 量化路径（per-token scale）。"""
    if not key.is_cuda:
        store_kvcache_reference(key, value, k_cache, v_cache, slot_mapping, scale)
        return
    if not key.is_contiguous():
        key = key.contiguous()
    if not value.is_contiguous():
        value = value.contiguous()

    n, num_heads, head_dim = key.shape
    d = num_heads * head_dim
    assert slot_mapping.numel() == n

    if scale is not None:
        block = triton.next_power_of_2(d)
        _store_kvcache_fp8_kernel[(n,)](
            key, key.stride(0), value, value.stride(0),
            k_cache, v_cache, slot_mapping, scale,
            d, block,
        )
        return

    block = triton.next_power_of_2(d)
    _store_kvcache_kernel[(n,)](
        key,
        key.stride(0),
        value,
        value.stride(0),
        k_cache,
        v_cache,
        slot_mapping,
        d,
        block,
    )


@triton.jit
def _store_kvcache_fp8_kernel(
    key_ptr,
    key_stride,
    value_ptr,
    value_stride,
    k_cache_ptr,
    v_cache_ptr,
    slot_mapping_ptr,
    scale_ptr,
    D: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """FP8 写入：以 key 的 amax 定 per-token scale，K/V 共用同一 scale。"""
    idx = tl.program_id(0)
    slot = tl.load(slot_mapping_ptr + idx)
    if slot == -1:
        return
    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < D
    key = tl.load(key_ptr + idx * key_stride + offsets, mask=mask, other=0.0)
    amax = tl.max(tl.abs(key), axis=0)
    s = tl.maximum(amax / 448.0, 1e-8)
    k8 = (key / s).to(k_cache_ptr.dtype.element_ty)
    value = tl.load(value_ptr + idx * value_stride + offsets, mask=mask, other=0.0)
    v8 = (value / s).to(v_cache_ptr.dtype.element_ty)
    cache_offsets = slot * D + offsets
    tl.store(k_cache_ptr + cache_offsets, k8, mask=mask)
    tl.store(v_cache_ptr + cache_offsets, v8, mask=mask)
    tl.store(scale_ptr + slot, s)


@triton.jit
def _gather_fp8_kv_kernel(
    k_cache_ptr,
    v_cache_ptr,
    scale_ptr,
    bt_ptr,
    bt_stride,
    cu_ptr,
    k_out_ptr,
    v_out_ptr,
    D: tl.constexpr,
    BS: tl.constexpr,
):
    """按页表把 FP8 页拉直成连续 KV，并按 per-token scale 反量化。"""
    sid = tl.program_id(0)
    blk = tl.program_id(1)
    start = tl.load(cu_ptr + sid)
    end = tl.load(cu_ptr + sid + 1)
    cache_len = end - start
    if blk * BS >= cache_len:
        return
    bid = tl.load(bt_ptr + sid * bt_stride + blk)
    if bid < 0:
        return
    n_tok = tl.minimum(BS, cache_len - blk * BS)
    offs_t = tl.arange(0, BS)
    offs_d = tl.arange(0, D)
    m = offs_t[:, None] < n_tok
    slot0 = bid * BS
    base = slot0 * D + offs_t[:, None] * D + offs_d[None, :]
    k8 = tl.load(k_cache_ptr + base, mask=m, other=0.0)
    v8 = tl.load(v_cache_ptr + base, mask=m, other=0.0)
    s = tl.load(scale_ptr + slot0 + offs_t, mask=offs_t < n_tok, other=1.0)
    out_base = (start + blk * BS + offs_t)[:, None] * D + offs_d[None, :]
    sf = s.to(tl.float32)[:, None]
    tl.store(
        k_out_ptr + out_base,
        (k8.to(tl.float32) * sf).to(k_out_ptr.dtype.element_ty),
        mask=m,
    )
    tl.store(
        v_out_ptr + out_base,
        (v8.to(tl.float32) * sf).to(v_out_ptr.dtype.element_ty),
        mask=m,
    )


def gather_fp8_kv(
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    scale: torch.Tensor,
    block_tables: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    dtype: torch.dtype,
    block_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """FP8 页池 → 连续 KV（反量化）。block_tables [bs, mb]，cu_k [bs+1]。"""
    n_seq = block_tables.shape[0]
    d = k_cache.shape[1] * k_cache.shape[2]
    total = int(cu_seqlens_k[-1].item())
    k_out = torch.empty((total, k_cache.shape[1], k_cache.shape[2]),
                        dtype=dtype, device=k_cache.device)
    v_out = torch.empty_like(k_out)
    grid = (n_seq, block_tables.shape[1])
    _gather_fp8_kv_kernel[grid](
        k_cache, v_cache, scale, block_tables, block_tables.stride(0),
        cu_seqlens_k, k_out, v_out,
        D=d, BS=block_size,
    )
    return k_out, v_out


@triton.jit
def _gather_kv_padded_kernel(
    k_cache_ptr,
    v_cache_ptr,
    scale_ptr,
    bt_ptr,
    bt_stride,
    lens_ptr,
    k_out_ptr,
    v_out_ptr,
    max_kv,
    D: tl.constexpr,
    BS: tl.constexpr,
    HAS_SCALE: tl.constexpr,
):
    """按页表把 KV 拉直成 padded [bs, max_kv, h, d]；fp8 时反量化。"""
    sid = tl.program_id(0)
    blk = tl.program_id(1)
    cache_len = tl.load(lens_ptr + sid)
    if blk * BS >= cache_len:
        return
    bid = tl.load(bt_ptr + sid * bt_stride + blk)
    if bid < 0:
        return
    n_tok = tl.minimum(BS, cache_len - blk * BS)
    offs_t = tl.arange(0, BS)
    offs_d = tl.arange(0, D)
    m = offs_t[:, None] < n_tok
    slot0 = bid * BS
    base = slot0 * D + offs_t[:, None] * D + offs_d[None, :]
    k8 = tl.load(k_cache_ptr + base, mask=m, other=0.0)
    v8 = tl.load(v_cache_ptr + base, mask=m, other=0.0)
    out_base = sid * max_kv * D + (blk * BS + offs_t)[:, None] * D + offs_d[None, :]
    if HAS_SCALE:
        s = tl.load(scale_ptr + slot0 + offs_t, mask=offs_t < n_tok, other=1.0)
        sf = s.to(tl.float32)[:, None]
        k8 = k8.to(tl.float32) * sf
        v8 = v8.to(tl.float32) * sf
    tl.store(
        k_out_ptr + out_base,
        k8.to(k_out_ptr.dtype.element_ty),
        mask=m,
    )
    tl.store(
        v_out_ptr + out_base,
        v8.to(v_out_ptr.dtype.element_ty),
        mask=m,
    )


def gather_kv_padded(
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    max_kv: int,
    dtype: torch.dtype,
    block_size: int,
    scale: torch.Tensor | None = None,
    out: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """页池 → padded KV [bs, max_kv, h, d]（padding 区未写，需 mask）。

    传 out 时写入给定缓冲（尺寸按 256 对齐，避免反复分配）。
    """
    n_seq = block_tables.shape[0]
    if not k_cache.is_cuda:
        return gather_kv_reference(
            k_cache, v_cache, block_tables, seq_lens, max_kv, dtype,
            block_size, scale, out,
        )
    h, d = k_cache.shape[2], k_cache.shape[3]
    if out is None:
        k_out = torch.zeros((n_seq, max_kv, h, d), dtype=dtype, device=k_cache.device)
        v_out = torch.zeros_like(k_out)
    else:
        k_out, v_out = out
    grid = (n_seq, block_tables.shape[1])
    _gather_kv_padded_kernel[grid](
        k_cache, v_cache,
        scale if scale is not None else k_cache,  # 无 scale 时占位
        block_tables, block_tables.stride(0),
        seq_lens, k_out, v_out,
        k_out.shape[1], D=h * d, BS=block_size, HAS_SCALE=scale is not None,
    )
    return k_out, v_out
