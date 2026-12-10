"""TrustGate: spatial control of temporal repair authority."""

from __future__ import annotations

import torch
from torch import nn


class TrustGate(nn.Module):
    """Predict the bounded repair weight ``alpha_t`` in ``[0.02, 0.75]``."""

    def __init__(
        self, feat_dim: int = 16, hidden_dim: int = 8
    ) -> None:
        super().__init__()
        self.gate_net = nn.Sequential(
            nn.Conv2d(feat_dim * 2 + 2, hidden_dim, 1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(hidden_dim, hidden_dim, 1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(hidden_dim, 1, 1, bias=True),
            nn.Sigmoid(),
        )

    def forward(
        self,
        infrared_feature: torch.Tensor,
        visible_feature: torch.Tensor,
        alignment_error: torch.Tensor,
        motion_magnitude: torch.Tensor,
    ) -> torch.Tensor:
        gate_input = torch.cat(
            [
                infrared_feature,
                visible_feature,
                torch.tanh(alignment_error / 5.0),
                torch.tanh(motion_magnitude / 3.0),
            ],
            dim=1,
        )
        return self.gate_net(gate_input) * 0.73 + 0.02
