"""Checkpoint helpers shared by training and inference."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import torch
from torch import nn


def select_model_state(
    checkpoint: Mapping | dict, prefer_ema: bool = True
) -> dict[str, torch.Tensor]:
    if prefer_ema and "params_ema" in checkpoint:
        return checkpoint["params_ema"]
    if "params" in checkpoint:
        return checkpoint["params"]
    return dict(checkpoint)


def load_checkpoint(
    model: nn.Module,
    checkpoint_path: str | Path,
    device: torch.device | str = "cpu",
    prefer_ema: bool = True,
) -> dict:
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(
        select_model_state(checkpoint, prefer_ema=prefer_ema), strict=True
    )
    return checkpoint
