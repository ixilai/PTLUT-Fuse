"""Frame-level fusion objective used by the released full model."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


def _gaussian_window(
    window_size: int, channel: int, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    coordinate = torch.arange(
        window_size, device=device, dtype=dtype
    )
    center = window_size // 2
    kernel_1d = torch.exp(
        -((coordinate - center) ** 2) / (2.0 * 1.5**2)
    )
    kernel_1d = kernel_1d / kernel_1d.sum()
    kernel_2d = kernel_1d[:, None] @ kernel_1d[None, :]
    return (
        kernel_2d[None, None]
        .expand(channel, 1, window_size, window_size)
        .contiguous()
    )


def ssim_loss(
    image_1: torch.Tensor,
    image_2: torch.Tensor,
    window_size: int = 13,
) -> torch.Tensor:
    _, channel, height, width = image_1.shape
    size = min(window_size, height, width)
    window = _gaussian_window(
        size, channel, image_1.device, image_1.dtype
    )
    mean_1 = F.conv2d(image_1, window, groups=channel)
    mean_2 = F.conv2d(image_2, window, groups=channel)
    mean_1_sq = mean_1.square()
    mean_2_sq = mean_2.square()
    mean_12 = mean_1 * mean_2
    variance_1 = (
        F.conv2d(image_1.square(), window, groups=channel)
        - mean_1_sq
    )
    variance_2 = (
        F.conv2d(image_2.square(), window, groups=channel)
        - mean_2_sq
    )
    covariance = (
        F.conv2d(image_1 * image_2, window, groups=channel)
        - mean_12
    )
    c1 = 0.01**2
    c2 = 0.03**2
    ssim = (
        (2.0 * mean_12 + c1) * (2.0 * covariance + c2)
    ) / (
        (mean_1_sq + mean_2_sq + c1)
        * (variance_1 + variance_2 + c2)
    )
    return 1.0 - ssim.mean()


class SobelGradient(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.register_buffer(
            "sobel_x",
            torch.tensor(
                [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]
            ).view(1, 1, 3, 3),
        )
        self.register_buffer(
            "sobel_y",
            torch.tensor(
                [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]
            ).view(1, 1, 3, 3),
        )

    def forward(
        self, image: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        image = F.pad(image, (1, 1, 1, 1), mode="replicate")
        return (
            F.conv2d(image, self.sobel_x).abs(),
            F.conv2d(image, self.sobel_y).abs(),
        )


class FusionObjective(nn.Module):
    """Intensity, consistency, gradient and structural fusion losses."""

    def __init__(
        self,
        intensity_weight: float = 11.0,
        consistency_weight: float = 2.0,
        ssim_ir_weight: float = 1.2,
        ssim_weight: float = 1.0,
        infrared_composition: float = 0.6,
        gradient_weight: float = 1.0,
    ) -> None:
        super().__init__()
        self.intensity_weight = intensity_weight
        self.consistency_weight = consistency_weight
        self.ssim_ir_weight = ssim_ir_weight
        self.ssim_weight = ssim_weight
        self.infrared_composition = infrared_composition
        self.gradient_weight = gradient_weight
        self.gradient = SobelGradient()

    def forward(
        self,
        fused: torch.Tensor,
        infrared: torch.Tensor,
        visible_y: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        intensity = self.intensity_weight * F.l1_loss(
            fused, torch.maximum(visible_y, infrared)
        )
        consistency = self.consistency_weight * (
            F.l1_loss(visible_y, fused)
            + self.infrared_composition * F.l1_loss(infrared, fused)
        )

        fused_x, fused_y = self.gradient(fused)
        visible_x, visible_y_gradient = self.gradient(visible_y)
        infrared_x, infrared_y = self.gradient(infrared)
        gradient = self.gradient_weight * (
            F.l1_loss(fused_x, torch.maximum(visible_x, infrared_x))
            + F.l1_loss(
                fused_y,
                torch.maximum(visible_y_gradient, infrared_y),
            )
        )
        structural = self.ssim_weight * (
            ssim_loss(visible_y, fused)
            + self.ssim_ir_weight * ssim_loss(infrared, fused)
        )
        total = intensity + consistency + gradient + structural
        return {
            "fusion": total,
            "intensity": intensity,
            "consistency": consistency,
            "gradient": gradient,
            "structural": structural,
        }
