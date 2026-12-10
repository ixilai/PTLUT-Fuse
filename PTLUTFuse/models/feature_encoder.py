"""Cross-modal feature encoding used by both lookup pathways."""

from __future__ import annotations

import torch
from torch import nn


class CrossModalFeatureExtractor(nn.Module):
    """Extract one lightweight feature map from each input modality."""

    def __init__(self, in_channels: int = 1, feat_dim: int = 16) -> None:
        super().__init__()
        self.feat_dim = feat_dim
        self.ir_branch = nn.Sequential(
            nn.Conv2d(in_channels, feat_dim, 3, padding=1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(feat_dim, feat_dim, 3, padding=1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.vi_branch = nn.Sequential(
            nn.Conv2d(in_channels, feat_dim, 3, padding=1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(feat_dim, feat_dim, 3, padding=1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(
        self, infrared: torch.Tensor, visible_y: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.ir_branch(infrared), self.vi_branch(visible_y)
