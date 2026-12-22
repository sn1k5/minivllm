"""Device placement policies kept separate from model mathematics."""
from __future__ import annotations

import torch

from ..moe.experts import Experts


def move_model_to_device(model: torch.nn.Module, device: torch.device) -> None:
    """Move a model without transiently moving offloaded expert tensors to HBM.

    ``nn.Module.to`` recursively applies one function and has no exclusion API.  This
    small recursive walker makes the exception explicit and only visits every module
    once.  Regular models retain the standard optimized ``model.to(device)`` path.
    """
    if not any(
        isinstance(module, Experts) and module._parallel.expert_offload
        for module in model.modules()
    ):
        model.to(device=device)
        return

    def move(module: torch.nn.Module) -> None:
        if isinstance(module, Experts) and module._parallel.expert_offload:
            module.expert_map = module.expert_map.to(device)
            return
        module._apply(lambda tensor: tensor.to(device=device), recurse=False)
        for child in module.children():
            move(child)

    move(model)
