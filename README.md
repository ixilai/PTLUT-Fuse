<h1 align="center">PTLUT-Fuse</h1>

<p align="center"><strong>Persistent State-Conditioned Lookup Dynamics for Efficient Infrared–Visible Video Fusion</strong></p>

<p align="center"><img src="assets/figures/aaai-accepted.svg" width="238" alt="Accepted at AAAI 2027"></p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.18234"><img src="https://img.shields.io/badge/arXiv-2612.18234-B31B1B?style=flat-square&amp;logo=arxiv&amp;logoColor=white" alt="arXiv:2612.18234"></a>
  <a href="https://arxiv.org/pdf/2612.18234"><img src="https://img.shields.io/badge/Paper-PDF-4078C0?style=flat-square&amp;logo=adobeacrobatreader&amp;logoColor=white" alt="Paper PDF"></a>
  <a href="#citation"><img src="https://img.shields.io/badge/Cite-BibTeX-7656A8?style=flat-square&amp;logo=latex&amp;logoColor=white" alt="BibTeX"></a>
</p>

<p align="center">
  <strong>224.8 FPS</strong> at 480p &nbsp;·&nbsp;
  <strong>76.5 FPS</strong> at 720p &nbsp;·&nbsp;
  <strong>27.5K</strong> parameters<br>
  <sub>Single NVIDIA A800 &nbsp;·&nbsp; FP32 &nbsp;·&nbsp; Batch size 1 &nbsp;·&nbsp; Model forward pass</sub>
</p>

<p align="center"><em>Remember the past. Fuse the present. No future frames required.</em></p>

<p align="center">
  <a href="#efficiency-and-temporal-slices">⚡ Efficiency</a> &nbsp; · &nbsp;
  <a href="#video-comparisons">▶ Comparisons</a> &nbsp; · &nbsp;
  <a href="#method">◇ Method</a> &nbsp; · &nbsp;
  <a href="#quick-start">→ Quick Start</a> &nbsp; · &nbsp;
  <a href="weights/PTLUTFuse_54000.pth">↓ Weights</a> &nbsp; · &nbsp;
  <a href="#training">⚙ Training</a>
</p>

## Efficiency and Temporal Slices

<table><tr>
<td width="50%" valign="middle"><a href="assets/figures/efficiency-trim.png"><img src="assets/figures/efficiency-trim.png" width="100%" alt="480p efficiency trade-off and dual-resolution throughput for five video fusion models"></a></td>
<td width="50%" valign="middle"><a href="assets/figures/cart-temporal-slices-accent.png"><img src="assets/figures/cart-temporal-slices-accent.png" width="100%" alt="Infrared and visible reference slices alongside five video fusion methods in a supermarket. All use the same vertical scan as a yellow shopping cart passes. Click for full resolution."></a></td>
</tr></table>

PTLUT-Fuse achieves **20.6×** the throughput of TemCoCo at 480p and **21.2×** at 720p. TemCoCo is the fastest of the four video baselines tested. The temporal slices on the right show the same pixel column across 50 frames. Follow the shopping cart’s horizontal rail from left to right.

<details>
<summary><strong>Benchmark numbers and measurement protocol</strong></summary>

| Video method | Params (M) ↓ | 480p GFLOPs/frame ↓ | 480p FPS ↑ | 720p GFLOPs/frame ↓ | 720p FPS ↑ |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **PTLUT-Fuse** | **0.027** | **13.898** | **224.819** | **41.695** | **76.508** |
| TemCoCo | 19.213 | 917.244 | 10.916 | 2754.953 | 3.607 |
| VideoFusion | 6.751 | 549.008 | 7.217 | 1647.023 | 2.426 |
| UniVF | 9.158 | 1507.479 | 4.547 | 4897.859 | 1.584 |
| DRFusion | 112.690 | 13197.593 | 1.152 | 13197.593 | 1.142 |

The parameter ratio in the figure is approximate (6,750,742 / 27,499 ≈ 245.5). Single NVIDIA A800 · FP32 · batch size 1. FPS counts **output frames** during the forward pass, excluding I/O. UniVF produces three output frames per five-frame input. DRFusion processes both resolutions at its default internal size of 256 × 256.

</details>

## News

- **Dec 2026** · The [paper](https://arxiv.org/abs/2612.18234), [inference code](infer.py), [training code](train.py), and [pretrained weights](weights/PTLUTFuse_54000.pth) are available.
- **AAAI 2027** · PTLUT-Fuse has been accepted at the AAAI Conference on Artificial Intelligence.

## Video Comparisons

**M3SVD · Pedestrians crossing a plaza** · [▶ MP4](https://github.com/ixilai/PTLUT-Fuse/blob/media/assets/videos/m3svd-accent-8s.mp4)

Red: the stride of the foreground pedestrian. Blue: a much smaller group on the path in the distance.

[![M3SVD: full-frame source and fusion comparison with matched red and blue details](assets/previews/m3svd-accent-8s.webp)](https://github.com/ixilai/PTLUT-Fuse/blob/media/assets/videos/m3svd-accent-8s.mp4)

**VTMOT · Pedestrians on a shopping street** · [▶ MP4](https://github.com/ixilai/PTLUT-Fuse/blob/media/assets/videos/vtmot-accent-8s.mp4)

Red: a dark sleeve passing in front of the railing. Blue: the distant illuminated background near the top edge.

[![VTMOT: full-frame source and fusion comparison with matched red and blue details](assets/previews/vtmot-accent-8s.webp)](https://github.com/ixilai/PTLUT-Fuse/blob/media/assets/videos/vtmot-accent-8s.mp4)

## Method

PTLUT-Fuse processes one infrared–visible frame pair at a time. A persistent state tells the first lookup table how to fuse the current pair. The second table uses recent changes to make local corrections.

<table><tr>
<td width="34%" align="center" valign="middle"><a href="assets/figures/graphical-abstract.png"><img src="assets/figures/graphical-abstract.png" width="100%" alt="PTLUT-Fuse graphical abstract"></a></td>
<td width="66%" align="center" valign="middle"><a href="assets/figures/architecture.png"><img src="assets/figures/architecture.png" width="100%" alt="PTLUT-Fuse architecture: state-conditioned base fusion and gated temporal repair"></a></td>
</tr></table>

### Key contributions

| Design | What it does |
| :--- | :--- |
| **State-conditioned lookup** | The [persistent state](PTLUTFuse/models/persistent_state.py) supplies a continuous coordinate to the [Base Fusion LUT](PTLUTFuse/models/base_fusion_lut.py), so past frames influence the current fusion rule. |
| **Local temporal repair** | The [Temporal Repair LUT](PTLUTFuse/models/temporal_repair_lut.py) turns recent changes into a bounded correction; [TrustGate](PTLUTFuse/models/trust_gate.py) controls its strength at each pixel. |
| **Causal streaming** | With **0.027M parameters**, the model uses only the previous state and a fixed-size feature cache alongside the current inputs. Temporal storage does not grow with video length. |

<details>
<summary><strong>Read the paper abstract</strong></summary>

Infrared–visible video fusion must preserve thermal target responses and visible structures while allowing the fusion rule to evolve consistently with accumulated video context. Local temporal windows provide recent evidence, but for models without an explicit recurrent state or external memory, observations outside the active window no longer influence the current mapping through a persistent state pathway. A frame-wise lookup table (LUT) queried mainly by current observations has a related limitation: similar current inputs tend to access similar table regions regardless of the preceding video history. We therefore propose PTLUT-Fuse, an efficient framework that assigns different temporal authority to accumulated context and recent changes. A fixed-width spatial state recursively summarizes the processed video prefix and is encoded as a continuous coordinate of the Base Fusion LUT. Together with the current visible luminance and infrared response, this coordinate changes the accessed table entries and interpolation weights before the fused output is formed. Recent aligned deviations are handled separately: they query a Temporal Repair LUT to produce a bounded residual whose spatial amplitude is regulated by TrustGate. Persistent context thus selects the base fusion rule, whereas recent evidence is restricted to corrective influence. PTLUT-Fuse operates strictly causally with a temporal working set that does not grow with the number of processed frames. Experiments on multiple infrared–visible video datasets show that PTLUT-Fuse achieves superior fusion quality and temporal consistency over representative methods while improving downstream task accuracy.

</details>

## Quick Start

Use Python 3.10+ and PyTorch. For GPU inference, install the PyTorch build matching your CUDA setup. The [full checkpoint](weights/PTLUTFuse_54000.pth) is included; the runner loads its EMA weights.

```bash
python -m pip install -r requirements.txt
python infer.py --input data/sequence --output outputs/sequence
```

```text
data/sequence/
├── infrared/
│   └── 000001.png
└── visible/
    └── 000001.png
```

Use aligned source frames with matching filename stems. The runner sorts them naturally, starts a fresh state for each sequence, and writes one color PNG per pair at the source size using the visible chrominance. It selects CUDA when available; pass `--device cpu` to use the CPU or `--device cuda:0` to select a GPU.

## Training

Place aligned clips under `data/train/infrared/SEQUENCE/` and `data/train/visible/SEQUENCE/`, with matching frame filenames. Edit [the configuration](configs/train_PTLUTFuse.yml) to set your roots and output folder.

```bash
python train.py --config configs/train_PTLUTFuse.yml --device cuda:0
```

Training uses paired source frames as supervision and needs no fused targets. Use `--resume` with a training state to continue an existing run.

<details>
<summary><strong>Installation check</strong></summary>

```bash
python -m unittest discover -s tests -v
```

The checks cover strict checkpoint loading, shapes, parameter count, and causal prefix consistency.
</details>

## Citation

If you use PTLUT-Fuse in your research, please cite our [paper](https://arxiv.org/abs/2612.18234).

[View PDF](https://arxiv.org/pdf/2612.18234) &nbsp;·&nbsp; [Get BibTeX](https://arxiv.org/bibtex/2612.18234)

```bibtex
@misc{li2026ptlutfusepersistentstateconditionedlookup,
  title={PTLUT-Fuse: Persistent State-Conditioned Lookup Dynamics for Efficient Infrared-Visible Video Fusion},
  author={Xilai Li and Chusheng Fang and Yang Liu and Huafeng Li and Haishu Tan and Xiaosong Li},
  year={2026},
  eprint={2612.18234},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2612.18234},
}
```

<p align="right"><a href="#ptlut-fuse">↑ Back to top</a></p>
