"""Temporal and persistent-state regularizers from Equation (17)."""

from __future__ import annotations

import torch


def temporal_consistency_loss(
    fused_sequence: torch.Tensor, temperature: float = 0.1
) -> torch.Tensor:
    """Reliability-weighted adjacent-output consistency ``L_temp``."""
    if fused_sequence.shape[1] < 2:
        return fused_sequence.new_zeros(())
    difference = (
        fused_sequence[:, 1:] - fused_sequence[:, :-1]
    ).abs()
    reliability = torch.exp(-difference / temperature)
    return (difference * reliability).mean()


def state_consistency_loss(state_sequence: torch.Tensor) -> torch.Tensor:
    """Adjacent persistent-state consistency ``L_state``."""
    if state_sequence.shape[1] < 2:
        return state_sequence.new_zeros(())
    return (
        state_sequence[:, 1:] - state_sequence[:, :-1]
    ).abs().mean()
