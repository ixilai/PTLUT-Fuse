"""Persistent context consolidation from Section 3 of the paper."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class PersistentState(nn.Module):
    """Recursively consolidate the processed video prefix into ``S_t``.

    The implementation follows

    ``S_t = (1 - beta_t) * warp(S_{t-1}) + beta_t * H_t``.
    """

    def __init__(
        self, feat_dim: int = 16, state_dim: int = 16, hidden_dim: int = 8
    ) -> None:
        super().__init__()
        self.feat_dim = feat_dim
        self.state_dim = state_dim

        self.align_predictor = nn.Sequential(
            nn.Conv2d(feat_dim * 4 + state_dim, hidden_dim, 1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(hidden_dim, 2, 1, bias=True),
        )
        self.beta_gate = nn.Sequential(
            nn.Conv2d(state_dim * 2, hidden_dim, 1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(hidden_dim, 1, 1, bias=True),
            nn.Sigmoid(),
        )
        self.h_encoder = nn.Sequential(
            nn.Conv2d(feat_dim * 2, hidden_dim, 1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(hidden_dim, state_dim, 1, bias=True),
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
        previous_state: torch.Tensor | None,
        previous_ir_feature: torch.Tensor | None = None,
        previous_vi_feature: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch, _, height, width = current_ir_feature.shape

        if previous_state is None:
            previous_state = current_ir_feature.new_zeros(
                batch, self.state_dim, height, width
            )
            alignment_offset = current_ir_feature.new_zeros(
                batch, 2, height, width
            )
            warped_state = previous_state
        else:
            if previous_ir_feature is None or previous_vi_feature is None:
                raise ValueError(
                    "Previous modality features are required with previous_state."
                )
            alignment_input = torch.cat(
                [
                    previous_ir_feature,
                    previous_vi_feature,
                    current_ir_feature,
                    current_vi_feature,
                    previous_state,
                ],
                dim=1,
            )
            alignment_offset = self.align_predictor(alignment_input)
            warped_state = self._warp(
                previous_state, alignment_offset, height, width
            )

        candidate_state = self.h_encoder(
            torch.cat([current_ir_feature, current_vi_feature], dim=1)
        )
        beta_t = self.beta_gate(
            torch.cat([warped_state, candidate_state], dim=1)
        )
        state_t = (
            (1.0 - beta_t) * warped_state + beta_t * candidate_state
        )
        return state_t, beta_t, alignment_offset
