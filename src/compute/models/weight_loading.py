"""HF-to-engine weight mapping for Qwen3-Next and Qwen4.

Keeping this orthogonal to forward modules makes the packed/parallel layouts auditable
and lets both hybrid models share exactly the same expert and PP filtering logic.
"""
from __future__ import annotations

import inspect
import re
from collections.abc import Iterable

import torch
from torch import nn

from ..layers.linear import get_weight_loader


def _normalize_name(name: str) -> str:
    if name.startswith("model.language_model."):
        return "model." + name.removeprefix("model.language_model.")
    if name.startswith("language_model."):
        return "model." + name.removeprefix("language_model.")
    return name


def _layer_id(name: str) -> int | None:
    match = re.search(r"(?:^|\.)layers\.(\d+)\.", name)
    return int(match.group(1)) if match else None


def _call_named_loader(param: nn.Parameter, weight: torch.Tensor, name: str) -> None:
    loader = getattr(param, "weight_loader", None)
    if loader is not None:
        if len(inspect.signature(loader).parameters) == 2:
            loader(param, weight)
        else:
            loader(param, weight, name)
    else:
        get_weight_loader(param)(param, weight)


def _load_experts(model, name: str, weight: torch.Tensor) -> bool:
    match = re.search(r"model\.layers\.(\d+)\.mlp\.experts\.(.+)$", name)
    if not match:
        return False
    layer = model.model.layers[int(match.group(1))]
    experts = getattr(layer.mlp, "experts", None)
    if experts is None:
        return True
    suffix = match.group(2)
    if suffix.startswith(("gate_up_proj", "gate_up_projs")):
        experts.load_fused_w13(weight)
        return True
    if suffix.startswith(("down_proj", "down_projs")) and weight.ndim == 3:
        experts.load_fused_w2(weight)
        return True
    separate = re.match(r"(\d+)\.(gate_proj|up_proj|down_proj)\.weight$", suffix)
    if separate:
        expert_id = int(separate.group(1))
        projection = separate.group(2)
        if projection in {"gate_proj", "up_proj"}:
            experts.weight_loader_w13(
                experts.w13_weight, weight, projection + ".weight", expert_id
            )
        else:
            experts.weight_loader_w2(
                experts.w2_weight, weight, projection + ".weight", expert_id
            )
        return True
    return False


def load_hybrid_weights(
    model: nn.Module, weights: Iterable[tuple[str, torch.Tensor]], *, strict: bool = True
) -> None:
    params = dict(model.named_parameters())
    loaded: set[str] = set()
    start = model.model.start_layer
    end = model.model.end_layer
    stacked = [
        ("qkv_proj", "q_proj", None),
        ("qkv_proj", "k_proj", None),
        ("qkv_proj", "v_proj", None),
        ("gate_up_proj", "gate_proj", 0),
        ("gate_up_proj", "up_proj", 1),
        ("shared_expert_gate_up", "shared_expert.gate_proj", 0),
        ("shared_expert_gate_up", "shared_expert.up_proj", 1),
    ]
    for original_name, weight in weights:
        name = _normalize_name(original_name)
        global_layer = _layer_id(name)
        if global_layer is not None:
            if not start <= global_layer < end:
                continue
            name = name.replace(
                f"layers.{global_layer}.", f"layers.{global_layer - start}.", 1
            )
        if name.startswith(("model.visual.", "visual.", "mtp.")):
            continue
        if _load_experts(model, name, weight):
            if ".mlp.experts." in name:
                expert_param = "w2_weight" if "down_proj" in name else "w13_weight"
                loaded.add(name.split(".mlp.experts.", 1)[0] + ".mlp.experts." + expert_param)
            continue
        if ".shared_expert.down_proj" in name:
            target = name.replace(".shared_expert.down_proj", ".shared_expert_down")
            if target in params:
                get_weight_loader(params[target])(params[target], weight)
                loaded.add(target)
                continue
        mapped = False
        for target_layer, source_layer, shard_id in stacked:
            if source_layer not in name or ".mlp.experts." in name:
                continue
            target = name.replace(source_layer, target_layer)
            if target not in params:
                continue
            param = params[target]
            if shard_id is None:
                _call_named_loader(param, weight, name)
            else:
                param.weight_loader(param, weight, shard_id)
            loaded.add(target)
            mapped = True
            break
        if mapped:
            continue
        if name in params:
            _call_named_loader(params[name], weight, name)
            loaded.add(name)

    if "lm_head.weight" not in loaded and "model.embed_tokens.weight" in loaded:
        params["lm_head.weight"].data.copy_(params["model.embed_tokens.weight"].data[1:])
        loaded.add("lm_head.weight")
    unloaded = set(params) - loaded
    if strict and unloaded:
        preview = ", ".join(sorted(unloaded)[:12])
        raise RuntimeError(f"hybrid checkpoint left {len(unloaded)} parameters unloaded: {preview}")
