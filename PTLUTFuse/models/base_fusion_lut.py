"""Persistent state-conditioned Base Fusion LUT."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class BaseFusionLUT(nn.Module):
    """Query the Base Fusion LUT with ``(Y_t, s_t, r_t)`` coordinates."""

    def __init__(
        self,
        lut_size: int = 8,
        state_bins: int = 8,
        ir_bins: int = 8,
        feat_dim: int = 16,
        out_channels: int = 1,
        hidden_dim: int = 16,
    ) -> None:
        super().__init__()
        self.lut_size = lut_size
        self.state_bins = state_bins
        self.ir_bins = ir_bins
        self.feat_dim = feat_dim
        self.out_channels = out_channels

        self.lut_table = nn.Parameter(
            torch.zeros(
                lut_size, state_bins, ir_bins, out_channels
            ).uniform_(-0.05, 0.05)
        )
        self.state_encoder = nn.Sequential(
            nn.AdaptiveAvgPool2d(lut_size),
            nn.Conv2d(feat_dim, hidden_dim, 1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(hidden_dim, 1, 1, bias=True),
            nn.Sigmoid(),
        )
        self.ir_encoder = nn.Sequential(
            nn.AdaptiveAvgPool2d(lut_size),
            nn.Conv2d(feat_dim, hidden_dim, 1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(hidden_dim, 1, 1, bias=True),
            nn.Sigmoid(),
        )
        self.refine = nn.Sequential(
            nn.Conv2d(
                out_channels + feat_dim,
                hidden_dim,
                3,
                padding=1,
                bias=False,
            ),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(
                hidden_dim, out_channels, 3, padding=1, bias=True
            ),
        )

    def _lut_lookup(
        self,
        visible_index: torch.Tensor,
        state_index: torch.Tensor,
        infrared_index: torch.Tensor,
    ) -> torch.Tensor:
        batch = visible_index.shape[0]
        lut = self.lut_table.permute(3, 0, 1, 2).unsqueeze(0)
        grid = torch.stack(
            [
                (infrared_index * 2 - 1).squeeze(1),
                (state_index * 2 - 1).squeeze(1),
                (visible_index * 2 - 1).squeeze(1),
            ],
            dim=-1,
        ).unsqueeze(1)
        sampled = F.grid_sample(
            lut.expand(batch, -1, -1, -1, -1),
            grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        )
        return sampled.squeeze(2)

    def forward(
        self,
        infrared_feature: torch.Tensor,
        visible_feature: torch.Tensor,
        infrared: torch.Tensor,
        visible_y: torch.Tensor,
        state_t: torch.Tensor,
    ) -> torch.Tensor:
        del visible_feature, infrared
        _, _, height, width = visible_y.shape
        if visible_y.shape[1] == 1:
            visible_index = visible_y.clamp(0, 1)
        else:
            visible_index = (
                0.299 * visible_y[:, 0:1]
                + 0.587 * visible_y[:, 1:2]
                + 0.114 * visible_y[:, 2:3]
            ).clamp(0, 1)

        state_index = F.interpolate(
            self.state_encoder(state_t),
            size=(height, width),
            mode="bilinear",
            align_corners=False,
        )
        infrared_index = F.interpolate(
            self.ir_encoder(infrared_feature),
            size=(height, width),
            mode="bilinear",
            align_corners=False,
        )
        lut_output = self._lut_lookup(
            visible_index, state_index, infrared_index
        )
        refinement = self.refine(
            torch.cat([lut_output, infrared_feature], dim=1)
        )
        free_fusion = torch.tanh(lut_output + refinement)
        return torch.clamp(
            0.35 * visible_y + 0.65 * free_fusion, 0, 1
        )
