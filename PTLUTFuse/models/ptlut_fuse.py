"""PTLUT-Fuse: persistent state-conditioned lookup dynamics."""

from __future__ import annotations

from typing import Dict

import torch
from torch import nn

from .base_fusion_lut import BaseFusionLUT
from .feature_encoder import CrossModalFeatureExtractor
from .neighbor_aligner import NeighborAligner
from .persistent_state import PersistentState
from .temporal_repair_lut import FeatureMemory, TemporalRepairLUT
from .trust_gate import TrustGate


FeaturePair = Dict[str, torch.Tensor]


class PTLUTFuse(nn.Module):
    """Causal infrared-visible video fusion network from the paper.

    The network uses a persistent state to select the principal fusion rule
    and confines recent evidence to a trust-gated residual correction.
    """

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        feat_dim: int = 16,
        state_dim: int = 16,
        lut_size: int = 8,
        state_bins: int = 8,
        ir_bins: int = 8,
        hidden_dim: int = 16,
    ) -> None:
        super().__init__()
        self.feat_dim = feat_dim
        self.state_dim = state_dim
        self.out_channels = out_channels

        # Keep checkpoint keys stable.
        self.feature_extractor = CrossModalFeatureExtractor(
            in_channels, feat_dim
        )
        self.persistent_state = PersistentState(
            feat_dim, state_dim, hidden_dim
        )
        self.base_fusion_lut = BaseFusionLUT(
            lut_size=lut_size,
            state_bins=state_bins,
            ir_bins=ir_bins,
            feat_dim=feat_dim,
            out_channels=out_channels,
            hidden_dim=hidden_dim,
        )
        self.neighbor_aligner = NeighborAligner(feat_dim, hidden_dim)
        self.trust_gate = TrustGate(feat_dim, hidden_dim)
        self.temporal_repair_lut = TemporalRepairLUT(
            lut_size=lut_size,
            state_bins=state_bins,
            feat_dim=feat_dim,
            hidden_dim=hidden_dim,
            out_channels=out_channels,
            repair_scale=0.8,
        )

    def forward_step(
        self,
        infrared_t: torch.Tensor,
        visible_y_t: torch.Tensor,
        previous_state: torch.Tensor | None = None,
        previous_features: FeaturePair | None = None,
        temporal_memory: FeatureMemory | None = None,
        return_auxiliary: bool = False,
    ):
        infrared_feature, visible_feature = self.feature_extractor(
            infrared_t, visible_y_t
        )
        previous_ir = (
            previous_features["ir_feat"]
            if previous_features is not None
            else infrared_feature
        )
        previous_vi = (
            previous_features["vi_feat"]
            if previous_features is not None
            else visible_feature
        )
        state_t, beta_t, state_alignment_offset = self.persistent_state(
            infrared_feature,
            visible_feature,
            previous_state,
            previous_ir,
            previous_vi,
        )
        base_fusion = self.base_fusion_lut(
            infrared_feature,
            visible_feature,
            infrared_t,
            visible_y_t,
            state_t,
        )

        repair_residual = torch.zeros_like(base_fusion)
        alpha_t = base_fusion.new_zeros(
            base_fusion.shape[0],
            1,
            base_fusion.shape[2],
            base_fusion.shape[3],
        )
        updated_memory = temporal_memory
        alignment_error = torch.zeros_like(alpha_t)
        motion_magnitude = torch.zeros_like(alpha_t)

        # The first frame has no trustworthy transient evidence.
        if previous_features is not None:
            (
                aligned_previous_ir,
                aligned_previous_vi,
                alignment_error,
                motion_magnitude,
            ) = self.neighbor_aligner(
                infrared_feature,
                visible_feature,
                previous_features["ir_feat"],
                previous_features["vi_feat"],
            )
            alpha_t = self.trust_gate(
                infrared_feature,
                visible_feature,
                alignment_error,
                motion_magnitude,
            )
            repair_residual, updated_memory = self.temporal_repair_lut(
                infrared_feature,
                visible_feature,
                aligned_previous_ir,
                aligned_previous_vi,
                state_t,
                alpha_t,
                temporal_memory,
            )

        fused_t = torch.clamp(base_fusion + repair_residual, 0, 1)
        current_features: FeaturePair = {
            "ir_feat": infrared_feature,
            "vi_feat": visible_feature,
        }
        if not return_auxiliary:
            return fused_t, state_t, current_features, updated_memory

        auxiliary = {
            "base_fusion": base_fusion,
            "repair_residual": repair_residual,
            "alpha_t": alpha_t,
            "state_t": state_t,
            "beta_t": beta_t,
            "state_alignment_offset": state_alignment_offset,
            "alignment_error": alignment_error,
            "motion_magnitude": motion_magnitude,
            "current_features": current_features,
            "temporal_memory": updated_memory,
        }
        return (
            fused_t,
            state_t,
            current_features,
            updated_memory,
            auxiliary,
        )

    def forward(
        self,
        infrared_sequence: torch.Tensor,
        visible_y_sequence: torch.Tensor,
        previous_state: torch.Tensor | None = None,
        return_auxiliary: bool = False,
    ):
        if infrared_sequence.ndim != 5 or visible_y_sequence.ndim != 5:
            raise ValueError("Inputs must have shape [B, T, C, H, W].")
        if infrared_sequence.shape != visible_y_sequence.shape:
            raise ValueError("Infrared and visible sequences must match.")

        _, time_steps, _, height, width = infrared_sequence.shape
        fused_frames = []
        auxiliary_frames = []
        state_t = previous_state
        previous_features = None
        temporal_memory = None

        for frame_index in range(time_steps):
            if state_t is not None and state_t.shape[-2:] != (height, width):
                state_t = None
                previous_features = None
                temporal_memory = None

            outputs = self.forward_step(
                infrared_sequence[:, frame_index],
                visible_y_sequence[:, frame_index],
                previous_state=state_t,
                previous_features=previous_features,
                temporal_memory=temporal_memory,
                return_auxiliary=return_auxiliary,
            )
            if return_auxiliary:
                (
                    fused_t,
                    state_t,
                    previous_features,
                    temporal_memory,
                    auxiliary,
                ) = outputs
                auxiliary_frames.append(auxiliary)
            else:
                (
                    fused_t,
                    state_t,
                    previous_features,
                    temporal_memory,
                ) = outputs
            fused_frames.append(fused_t)

        fused_sequence = torch.stack(fused_frames, dim=1)
        if return_auxiliary:
            return fused_sequence, state_t, auxiliary_frames
        return fused_sequence, state_t
