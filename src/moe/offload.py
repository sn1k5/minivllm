"""Bounded device cache for offloaded expert weights.

The host tensors remain the source of truth.  A request only materializes the experts
selected by its router, and remaps routing ids to that packed list.  This keeps the
MoE kernel independent of the LRU policy and makes eviction correctness testable.
"""
from __future__ import annotations

import threading
from collections import OrderedDict
from dataclasses import dataclass

import torch

from ..metrics.metrics import Counter, Gauge, metrics


@dataclass(slots=True)
class PackedExperts:
    w13: torch.Tensor
    w2: torch.Tensor
    remapped_ids: torch.Tensor


class ExpertWeightCache:
    """Thread-safe LRU of per-expert weights with demand-prefetch on a copy stream."""

    def __init__(
        self,
        host_w13: torch.Tensor,
        host_w2: torch.Tensor,
        *,
        capacity: int,
        pin_memory: bool,
        prefetch: bool,
    ) -> None:
        if host_w13.ndim != 3 or host_w2.ndim != 3:
            raise ValueError("expert weights must have [experts, in, out] layout")
        if host_w13.shape[0] != host_w2.shape[0]:
            raise ValueError("w13/w2 expert counts differ")
        self.host_w13 = host_w13
        self.host_w2 = host_w2
        self.capacity = capacity if capacity > 0 else host_w13.shape[0]
        if not 1 <= self.capacity <= host_w13.shape[0]:
            raise ValueError("expert cache capacity must be in [1, local_num_experts]")
        self.pin_memory = pin_memory
        self.prefetch = prefetch
        self._cache: OrderedDict[int, tuple[torch.Tensor, torch.Tensor]] = OrderedDict()
        self._lock = threading.Lock()
        self._copy_stream: torch.Stream | None = None
        self.hits = Counter("expert_cache_hits_total")
        self.misses = Counter("expert_cache_misses_total")
        self.bytes_loaded = Counter("expert_offload_bytes_total")
        self.resident = Gauge("expert_cache_resident")
        metrics.register_expert_cache(self)

    def prepare(self, device: torch.device) -> None:
        if device.type == "cuda" and self.prefetch:
            self._copy_stream = torch.cuda.Stream(device=device)
        if device.type == "cuda" and self.pin_memory and not self.host_w13.is_pinned():
            # Pinning temporarily needs host headroom; callers can disable it on small VMs.
            self.host_w13 = self.host_w13.pin_memory()
            self.host_w2 = self.host_w2.pin_memory()

    def stats(self) -> dict[str, int]:
        return {
            "hits": self.hits.value(),
            "misses": self.misses.value(),
            "bytes_loaded": self.bytes_loaded.value(),
            "resident": len(self._cache),
            "capacity": self.capacity,
        }

    def pack(self, local_ids: torch.Tensor, device: torch.device) -> PackedExperts:
        """Return packed weights and ids; repeated/unknown local ids are preserved."""
        flat = local_ids.reshape(-1)
        routed = flat[flat >= 0]
        unique = sorted(set(routed.detach().cpu().tolist()))
        if not unique:
            # EP ranks commonly receive only remote (-1) routes.  Preserve those sentinels
            # and avoid indexing an empty remap table.
            return PackedExperts(
                self.host_w13[:0].to(device),
                self.host_w2[:0].to(device),
                flat.to(device=device).reshape(local_ids.shape),
            )
        needed = unique
        if any(i >= self.host_w13.shape[0] for i in needed):
            raise IndexError("local expert id out of range")

        with self._lock:
            # A packed result owns its storage, so later LRU eviction cannot invalidate
            # weights used by an in-flight kernel.
            packed13: list[torch.Tensor] = []
            packed2: list[torch.Tensor] = []
            positions: dict[int, int] = {}
            for expert_id in needed:
                positions[expert_id] = len(positions)
                cached = self._cache.get(expert_id)
                if cached is not None and cached[0].device == device:
                    self.hits.inc()
                    metrics.expert_cache_hits.inc()
                    self._cache.move_to_end(expert_id)
                    packed13.append(cached[0])
                    packed2.append(cached[1])
                    continue
                self.misses.inc()
                metrics.expert_cache_misses.inc()
                w13, w2 = self._load_one(expert_id, device)
                self._cache[expert_id] = (w13, w2)
                self._cache.move_to_end(expert_id)
                loaded_bytes = (w13.numel() + w2.numel()) * w13.element_size()
                self.bytes_loaded.inc(loaded_bytes)
                metrics.expert_offload_bytes.inc(loaded_bytes)
                while len(self._cache) > self.capacity:
                    self._cache.popitem(last=False)
                packed13.append(w13)
                packed2.append(w2)
            self.resident.set(len(self._cache))

        # Stack into the contiguous [E, ...] layout expected by fused backends.  The
        # packed lists hold strong references, so concurrent LRU eviction is safe.
        w13, w2 = torch.stack(packed13), torch.stack(packed2)
        remap = torch.zeros(self.host_w13.shape[0], dtype=torch.long, device=device)
        for expert_id, packed_id in positions.items():
            remap[expert_id] = packed_id
        safe_ids = flat.to(device=device).clamp(min=0, max=self.host_w13.shape[0] - 1)
        remapped = remap[safe_ids]
        remapped = torch.where(flat.to(device=device) >= 0, remapped, flat.to(device=device))
        return PackedExperts(w13, w2, remapped.reshape(local_ids.shape))

    def _load_one(
        self, expert_id: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        non_blocking = device.type == "cuda" and self.host_w13.is_pinned()
        if self._copy_stream is None:
            return (
                self.host_w13[expert_id].to(device, non_blocking=non_blocking),
                self.host_w2[expert_id].to(device, non_blocking=non_blocking),
            )
        current = torch.cuda.current_stream(device)
        with torch.cuda.stream(self._copy_stream):
            w13 = self.host_w13[expert_id].to(device, non_blocking=True)
            w2 = self.host_w2[expert_id].to(device, non_blocking=True)
        current.wait_stream(self._copy_stream)
        w13.record_stream(current)
        w2.record_stream(current)
        return w13, w2
