"""Bounded change-responsive Temporal Repair LUT."""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn.functional as F
from torch import nn


FeatureMemory = Dict[str, torch.Tensor]


class TemporalRepairLUT(nn.Module):
    """Query the repair LUT with recent difference and state coordinates."""

    def __init__(
        self,
        lut_size: int = 8,
        state_bins: int = 8,
        feat_dim: int = 16,
        hidden_dim: int = 16,
        out_channels: int = 1,
        repair_scale: float = 0.8,
    ) -> None:
        super().__init__()
        self.lut_size = lut_size
        self.state_bins = state_bins
        self.out_channels = out_channels
        self.repair_scale = repair_scale

        self.repair_lut = nn.Parameter(
            torch.zeros(
                lut_size, state_bins, out_channels
            ).uniform_(-0.05, 0.05)
        )
        self.diff_encoder = nn.Sequential(
            nn.Conv2d(
                feat_dim * 2, hidden_dim, 3, padding=1, bias=False
            ),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(
                hidden_dim, hidden_dim, 3, padding=1, bias=False
            ),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.state_encoder = nn.Sequential(
            nn.AdaptiveAvgPool2d(lut_size),
            nn.Conv2d(feat_dim, hidden_dim, 1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(hidden_dim, 1, 1, bias=True),
            nn.Sigmoid(),
        )
        self.refine = nn.Sequential(
            nn.Conv2d(
                out_channels + hidden_dim + feat_dim * 2,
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
        self, difference_index: torch.Tensor, state_index: torch.Tensor
    ) -> torch.Tensor:
        batch = difference_index.shape[0]
        lut = self.repair_lut.permute(2, 0, 1).unsqueeze(0)
        grid = torch.stack(
            [
                (state_index * 2 - 1).squeeze(1),
                (difference_index * 2 - 1).squeeze(1),
            ],
            dim=-1,
        )
        return F.grid_sample(
            lut.expand(batch, -1, -1, -1),
            grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        )

    def forward(
        self,
        infrared_feature: torch.Tensor,
        visible_feature: torch.Tensor,
        aligned_previous_ir: torch.Tensor,
        aligned_previous_vi: torch.Tensor,
        state_t: torch.Tensor,
        alpha_t: torch.Tensor,
        temporal_memory: FeatureMemory | None = None,
    ) -> tuple[torch.Tensor, FeatureMemory]:
        ir_difference = infrared_feature - aligned_previous_ir
        vi_difference = visible_feature - aligned_previous_vi

        if temporal_memory:
            second_previous_ir = temporal_memory.get(
                "prev2_ir_feat", aligned_previous_ir
            )
            second_previous_vi = temporal_memory.get(
                "prev2_vi_feat", aligned_previous_vi
            )
            ir_difference = (
                0.6 * ir_difference
                + 0.4 * (infrared_feature - second_previous_ir)
            )
            vi_difference = (
                0.6 * vi_difference
                + 0.4 * (visible_feature - second_previous_vi)
            )

        difference_index = (
            (
                ir_difference.abs() + vi_difference.abs()
            ).mean(dim=1, keepdim=True)
            / 2.0
        ).clamp(0, 1)
        _, _, height, width = infrared_feature.shape
        state_index = F.interpolate(
            self.state_encoder(state_t),
            size=(height, width),
            mode="bilinear",
            align_corners=False,
        )
        lut_repair = self._lut_lookup(difference_index, state_index)
        encoded_difference = self.diff_encoder(
            torch.cat([ir_difference, vi_difference], dim=1)
        )
        refinement = self.refine(
            torch.cat(
                [
                    lut_repair,
                    encoded_difference,
                    infrared_feature,
                    visible_feature,
                ],
                dim=1,
            )
        )
        repair_residual = (
            self.repair_scale
            * torch.tanh(lut_repair + refinement)
            * alpha_t
        )

        updated_memory: FeatureMemory = {
            "prev_ir_feat": infrared_feature.detach(),
            "prev_vi_feat": visible_feature.detach(),
        }
        if temporal_memory is not None:
            updated_memory["prev2_ir_feat"] = temporal_memory.get(
                "prev_ir_feat", infrared_feature.detach()
            )
            updated_memory["prev2_vi_feat"] = temporal_memory.get(
                "prev_vi_feat", visible_feature.detach()
            )
        return repair_residual, updated_memory
