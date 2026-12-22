"""Compute-plane public API with lazy imports.

Importing a layer or model registry must not initialize the entire runner/model/MoE
stack.  Besides faster imports, this prevents package-level circular dependencies.
"""
from __future__ import annotations

__all__ = ["CUDAGraphRunner", "ModelRunner", "Sampler"]


def __getattr__(name: str):
    if name == "CUDAGraphRunner":
        from .cuda_graph import CUDAGraphRunner
        return CUDAGraphRunner
    if name == "ModelRunner":
        from .model_runner import ModelRunner
        return ModelRunner
    if name == "Sampler":
        from .sampler import Sampler
        return Sampler
    raise AttributeError(name)
