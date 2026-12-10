#!/usr/bin/env python3
"""Causal color inference for one aligned infrared-visible sequence."""

from __future__ import annotations

import argparse
import re
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from PTLUTFuse import PTLUTFuse
from PTLUTFuse.checkpoint import load_checkpoint


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
DEFAULT_WEIGHTS = Path(__file__).resolve().parent / "weights" / "PTLUTFuse_54000.pth"


def natural_key(value: str) -> list:
    return [
        int(part) if part.isdigit() else part.lower()
        for part in re.split(r"(\d+)", value)
    ]


def list_images(folder: Path) -> list[Path]:
    if not folder.is_dir():
        raise FileNotFoundError(folder)
    return sorted(
        [
            path
            for path in folder.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        ],
        key=lambda path: natural_key(path.name),
    )


def read_infrared(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise RuntimeError(f"Cannot read infrared image: {path}")
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    image = image.astype(np.float32)
    maximum = float(image.max(initial=0))
    if maximum > 1:
        image /= 255.0 if maximum <= 255 else 65535.0
    return np.clip(image, 0, 1)


def read_visible(path: Path) -> tuple[np.ndarray, np.ndarray]:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError(f"Cannot read visible image: {path}")
    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    return ycrcb[:, :, 0].astype(np.float32) / 255.0, ycrcb


def save_color(
    path: Path, fused_y: np.ndarray, visible_ycrcb: np.ndarray
) -> None:
    output = visible_ycrcb.copy()
    output[:, :, 0] = np.clip(
        fused_y * 255.0 + 0.5, 0, 255
    ).astype(np.uint8)
    bgr = cv2.cvtColor(output, cv2.COLOR_YCrCb2BGR)
    if not cv2.imwrite(str(path), bgr):
        raise RuntimeError(f"Cannot write output image: {path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--infrared-dir", default="infrared")
    parser.add_argument("--visible-dir", default="visible")
    parser.add_argument("--device", default="auto", help="auto, cpu, or a CUDA device")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


@torch.inference_mode()
def main() -> None:
    cv2.setNumThreads(1)
    args = parse_args()
    sequence_root = Path(args.input)
    output_root = Path(args.output)
    infrared_dir = sequence_root / args.infrared_dir
    visible_dir = sequence_root / args.visible_dir
    for directory in (infrared_dir, visible_dir):
        if output_root.resolve().is_relative_to(directory.resolve()):
            raise ValueError("Use an output directory outside the input frame folders.")
    infrared_files = list_images(infrared_dir)
    visible_files = list_images(visible_dir)
    if not infrared_files:
        raise RuntimeError("No input frames were found.")
    if len(infrared_files) != len(visible_files):
        raise RuntimeError(
            f"Frame count mismatch: infrared={len(infrared_files)}, "
            f"visible={len(visible_files)}"
        )
    infrared_stems = [p.stem for p in infrared_files]
    visible_stems = [p.stem for p in visible_files]
    if (
        len(set(infrared_stems)) != len(infrared_stems)
        or len(set(visible_stems)) != len(visible_stems)
    ):
        raise ValueError("Each frame stem must be unique within its modality.")
    if infrared_stems != visible_stems:
        raise RuntimeError("Infrared and visible filenames do not match.")
    if output_root.exists() and any(output_root.iterdir()) and not args.overwrite:
        raise RuntimeError(
            f"Output directory is not empty: {output_root}. "
            "Use --overwrite to replace same-named frames."
        )
    output_root.mkdir(parents=True, exist_ok=True)

    requested = args.device
    if requested == "auto":
        requested = "cuda:0" if torch.cuda.is_available() else "cpu"
    if requested.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")
    device = torch.device(requested)
    model = PTLUTFuse()
    load_checkpoint(model, args.checkpoint)
    model.to(device).eval()

    state = None
    previous_features = None
    temporal_memory = None
    model_seconds = 0.0
    for infrared_path, visible_path in zip(infrared_files, visible_files):
        infrared = read_infrared(infrared_path)
        visible_y, visible_ycrcb = read_visible(visible_path)
        if infrared.shape != visible_y.shape:
            raise RuntimeError(
                f"Shape mismatch: {infrared_path} vs {visible_path}"
            )
        if state is not None and state.shape[-2:] != infrared.shape:
            state = None
            previous_features = None
            temporal_memory = None
        infrared_tensor = torch.from_numpy(infrared)[None, None].to(device)
        visible_tensor = torch.from_numpy(visible_y)[None, None].to(device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        started = time.perf_counter()
        (
            fused,
            state,
            previous_features,
            temporal_memory,
        ) = model.forward_step(
            infrared_tensor,
            visible_tensor,
            previous_state=state,
            previous_features=previous_features,
            temporal_memory=temporal_memory,
        )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        model_seconds += time.perf_counter() - started
        save_color(
            output_root / f"{infrared_path.stem}.png",
            fused[0, 0].float().cpu().numpy(),
            visible_ycrcb,
        )
    print(
        f"Fusion complete. Model forward: "
        f"{len(infrared_files) / max(model_seconds, 1e-9):.2f} FPS.",
        flush=True,
    )


if __name__ == "__main__":
    main()
