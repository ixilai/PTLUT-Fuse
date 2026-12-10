"""Finite-cache Neighbor Aligner for recent bimodal features."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class NeighborAligner(nn.Module):
    """Align the previous infrared and visible features to the current frame."""

    def __init__(
        self, feat_dim: int = 16, hidden_dim: int = 8
    ) -> None:
        super().__init__()
        self.align_net = nn.Sequential(
            nn.Conv2d(feat_dim * 4, hidden_dim, 1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(hidden_dim, 2, 1, bias=True),
        )

    @staticmethod
    def _warp(
        tensor: torch.Tensor, offset: torch.Tensor, height: int, width: int
    ) -> torch.Tensor:
        batch = tensor.shape[0]
        offset = offset.tanh()
        grid_y, grid_x = torch.meshgrid(
            torch.linspace(-1, 1, height, device=tensor.device),
            torch.linspace(-1, 1, width, device=tensor.device),
            indexing="ij",
        )
        grid_y = grid_y.unsqueeze(0).expand(batch, -1, -1)
        grid_x = grid_x.unsqueeze(0).expand(batch, -1, -1)
        grid_y = grid_y + offset[:, 0] * (2.0 / max(height - 1, 1))
        grid_x = grid_x + offset[:, 1] * (2.0 / max(width - 1, 1))
        grid = torch.cat(
            [grid_x.unsqueeze(-1), grid_y.unsqueeze(-1)], dim=-1
        )
        return F.grid_sample(
            tensor,
            grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        )

    def forward(
        self,
        current_ir_feature: torch.Tensor,
        current_vi_feature: torch.Tensor,
        previous_ir_feature: torch.Tensor,
        previous_vi_feature: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        _, _, height, width = current_ir_feature.shape
        offset = self.align_net(
            torch.cat(
                [
                    current_ir_feature,
                    current_vi_feature,
                    previous_ir_feature,
                    previous_vi_feature,
                ],
                dim=1,
            )
        )
        aligned_previous_ir = self._warp(
            previous_ir_feature, offset, height, width
        )
        aligned_previous_vi = self._warp(
            previous_vi_feature, offset, height, width
        )
        ir_error = (
            aligned_previous_ir - current_ir_feature
        ).abs().mean(dim=1, keepdim=True)
        vi_error = (
            aligned_previous_vi - current_vi_feature
        ).abs().mean(dim=1, keepdim=True)
        alignment_error = 0.5 * (ir_error + vi_error)
        motion_magnitude = offset.abs().mean(dim=1, keepdim=True)
        return (
            aligned_previous_ir,
            aligned_previous_vi,
            alignment_error,
            motion_magnitude,
        )
