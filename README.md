# PTLUTFuse: Persistent Temporal Prior LUT for Low-quality IR-VIS Video Fusion

## Project Structure

```
PTLUTFuse/
├── basicsr/                 # PTLUTFuse-specific modules
│   ├── archs/
│   │   └── ptlut_fusion_arch.py   # Full PTLUTFuse architecture
│   │                                  # - DegradationEstimator
│   │                                  # - CrossModalFeatureExtractor
│   │                                  # - PersistentTemporalState (S_t)
│   │                                  # - BaseFusionLUTBlock (4D trilinear LUT)
│   │                                  # - TrustGate (α_t ∈ [0.05, 0.75])
│   │                                  # - TemporalRepairLUTBlock
│   │                                  # - NeighborAligner
│   │                                  # - PTLUTFuse (top-level network)
│   └── models/
│       └── ptlut_fusion_model.py      # Training wrapper
│                                        # L = λ_distill*L_distill + λ_grad*L_grad + λ_temp*L_temp
├── options/
│   └── train/
│       └── train_PTLUTFuse.yml        # Training config
├── train.py                   # Training entry point
└── test.py                    # Inference entry point
```

## Quick Start

### Training

```bash
cd /data1/FTP/LXL/Code/PTLUTFuse
python train.py -opt options/train/train_PTLUTFuse.yml
```

### Testing

```bash
python test.py -opt options/train/train_PTLUTFuse.yml \
    --resume experiments/PTLUTFuse_5Frame_384/models/net_g_150000.pth
```

## Key Innovation

PTLUTFuse transforms a **stateless** lookup table into a **state-conditioned** one:

```
output_t = LUT(current observation, persistent temporal prior, trusted temporal repair)
```

The persistent temporal state `S_t` propagates across frames:

```
S_t = (1 - β_t) * warp(S_{t-1}) + β_t * H_t
```

A **TrustGate** `α_t ∈ [0.05, 0.75]` controls how much temporal repair to apply from neighboring frames.

## Architecture

| Component | Description |
|---|---|
| `DegradationEstimator` | 3-layer CNN → local artifact severity [0,1] |
| `CrossModalFeatureExtractor` | Separate IR/VI branches → feat_dim=16 |
| `PersistentTemporalState` | ConvGRU-style update: `S_t = (1-β)*warp(S_{t-1}) + β*H_t` |
| `BaseFusionLUTBlock` | 4D trilinear LUT: `[y_vi, degr, state, ir] → RGB` |
| `TrustGate` | 5-channel input → `α_t ∈ [0.05, 0.75]` |
| `TemporalRepairLUTBlock` | 3D repair LUT on aligned frame difference |
| `NeighborAligner` | Tiny offset predictor (ShiftLUT-style) |

## Loss Function

```
L = λ_distill * L_distill
  + λ_grad   * L_grad
  + λ_temp   * L_temp
```

- **L_distill**: L1 between fused output and VIS texture target
- **L_grad**: Sobel gradient preservation (edge magnitudes on Y channel)
- **L_temp**: Temporal smoothness on fused output sequence

## Dependencies

The project uses the **basicsr** framework from `/data1/FTP/LXL/Code/Video`. The training/test scripts automatically copy PTLUTFuse modules into the Video directory on startup.

## Config Notes

- `hidden_dim=16`: Controls capacity of gating/repair modules
- `lut_size=8`: Grid resolution for VI intensity and degradation axes
- `ir_bins=8`: Grid resolution for IR intensity axis
- `state_bins=8`: Grid resolution for temporal state axis
- `feat_dim=16`: Cross-modal feature dimension (kept small for LUT compactness)
- `state_dim=16`: Persistent state channel dimension
