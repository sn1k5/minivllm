"""Small CPU reference KV operators; CUDA production kernels stay in kv_ops.py."""
from __future__ import annotations

import torch


def store_kvcache_reference(key, value, k_cache, v_cache, slot_mapping, scale=None):
    tokens, heads, head_dim = key.shape
    width = heads * head_dim
    k_flat = key.reshape(tokens, width)
    v_flat = value.reshape(tokens, width)
    for index, slot_value in enumerate(slot_mapping.tolist()):
        if slot_value < 0:
            continue
        k, v = k_flat[index], v_flat[index]
        if scale is not None:
            token_scale = k.abs().max().clamp_min(1e-8) / 448.0
            scale[slot_value] = token_scale
            k_cache.view(-1, width)[slot_value] = (k / token_scale).to(k_cache.dtype)
            v_cache.view(-1, width)[slot_value] = (v / token_scale).to(v_cache.dtype)
        else:
            k_cache.view(-1, width)[slot_value] = k
            v_cache.view(-1, width)[slot_value] = v


def gather_kv_reference(
    k_cache,
    v_cache,
    block_tables,
    seq_lens,
    max_kv,
    dtype,
    block_size,
    scale=None,
    out=None,
):
    batch = block_tables.shape[0]
    heads, head_dim = k_cache.shape[2], k_cache.shape[3]
    if out is None:
        k_out = torch.zeros(batch, max_kv, heads, head_dim, dtype=dtype)
        v_out = torch.zeros_like(k_out)
    else:
        k_out, v_out = out
    for sequence in range(batch):
        length = int(seq_lens[sequence])
        for token in range(length):
            block_id = int(block_tables[sequence, token // block_size])
            slot = block_id * block_size + token % block_size
            k = k_cache.reshape(-1, heads, head_dim)[slot].float()
            v = v_cache.reshape(-1, heads, head_dim)[slot].float()
            if scale is not None:
                k, v = k * scale[slot], v * scale[slot]
            k_out[sequence, token] = k.to(dtype)
            v_out[sequence, token] = v.to(dtype)
    return k_out, v_out
