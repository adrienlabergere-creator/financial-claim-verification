"""Small helpers shared by the models: size, trainable weights and memory."""

from __future__ import annotations

import torch
from torch import nn


def count_parameters(model: nn.Module, trainable_only: bool = False) -> int:
    """Number of parameters, or of those that training updates."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)


def size_in_mb(model: nn.Module) -> float:
    """Memory taken by the weights, in megabytes."""
    return sum(p.numel() * p.element_size() for p in model.parameters()) / 1e6


def trained_weights(model: nn.Module) -> dict[str, torch.Tensor]:
    """Copy on the CPU of the weights that training updates, such as LoRA adapters."""
    return {k: v.detach().cpu().clone() for k, v in model.named_parameters() if v.requires_grad}
