"""Aligned infrared-visible clip dataset used for PTLUT-Fuse training."""

from __future__ import annotations

import random
import re
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def natural_key(value: str) -> list:
    return [
        int(part) if part.isdigit() else part.lower()
        for part in re.split(r"(\d+)", value)
    ]


def list_images(folder: Path) -> list[Path]:
    return sorted(
        [
            path
            for path in folder.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        ],
        key=lambda path: natural_key(path.name),
    )


def read_rgb(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"Cannot read image: {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0


def to_tensor(image: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(
        np.ascontiguousarray(image.transpose(2, 0, 1))
    ).float()


class PairedVideoClipDataset(Dataset):
    """Sample synchronized clips from matching modality folders."""

    def __init__(
        self,
        infrared_root: str | Path,
        visible_root: str | Path,
        num_frames: int = 7,
        crop_size: int = 256,
        intervals: tuple[int, ...] = (1, 2),
        horizontal_flip: bool = True,
        rotation: bool = True,
    ) -> None:
        super().__init__()
        if num_frames % 2 != 1:
            raise ValueError("num_frames must be odd.")
        self.infrared_root = Path(infrared_root)
        self.visible_root = Path(visible_root)
        self.num_frames = num_frames
        self.crop_size = crop_size
        self.intervals = tuple(intervals)
        self.horizontal_flip = horizontal_flip
        self.rotation = rotation
        self.sequences: dict[str, list[str]] = {}
        self.samples: list[tuple[str, int]] = []
        self._build_index()

    def _build_index(self) -> None:
        if not self.infrared_root.is_dir():
            raise FileNotFoundError(self.infrared_root)
        if not self.visible_root.is_dir():
            raise FileNotFoundError(self.visible_root)

        sequence_names = sorted(
            [
                path.name
                for path in self.infrared_root.iterdir()
                if path.is_dir()
            ],
            key=natural_key,
        )
        for sequence in sequence_names:
            infrared_dir = self.infrared_root / sequence
            visible_dir = self.visible_root / sequence
            if not visible_dir.is_dir():
                raise FileNotFoundError(
                    f"Missing visible sequence: {visible_dir}"
                )
            infrared_names = [p.name for p in list_images(infrared_dir)]
            visible_names = [p.name for p in list_images(visible_dir)]
            if infrared_names != visible_names:
                raise RuntimeError(
                    f"Frame mismatch in sequence '{sequence}'."
                )
            if not infrared_names:
                continue
            self.sequences[sequence] = infrared_names
            self.samples.extend(
                (sequence, index)
                for index in range(len(infrared_names))
            )
        if not self.samples:
            raise RuntimeError("No aligned training frames were found.")

    def _neighbor_indices(
        self, center_index: int, frame_count: int
    ) -> list[int]:
        radius = self.num_frames // 2
        interval = random.choice(self.intervals)
        raw = [
            center_index + (offset - radius) * interval
            for offset in range(self.num_frames)
        ]
        if min(raw) < 0 or max(raw) >= frame_count:
            raw = [
                center_index + (offset - radius)
                for offset in range(self.num_frames)
            ]
        return [
            min(max(index, 0), frame_count - 1) for index in raw
        ]

    def _joint_crop(
        self, infrared: list[np.ndarray], visible: list[np.ndarray]
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        height, width = infrared[0].shape[:2]
        if visible[0].shape[:2] != (height, width):
            raise RuntimeError("Infrared and visible dimensions differ.")
        if height < self.crop_size or width < self.crop_size:
            raise RuntimeError(
                f"Image size {width}x{height} is smaller than "
                f"{self.crop_size}x{self.crop_size}."
            )
        top = random.randint(0, height - self.crop_size)
        left = random.randint(0, width - self.crop_size)

        def crop(image: np.ndarray) -> np.ndarray:
            return image[
                top : top + self.crop_size,
                left : left + self.crop_size,
                :,
            ]

        return [crop(x) for x in infrared], [crop(x) for x in visible]

    def _joint_augment(
        self, images: list[np.ndarray]
    ) -> list[np.ndarray]:
        horizontal = self.horizontal_flip and random.random() < 0.5
        vertical = self.rotation and random.random() < 0.5
        transpose = self.rotation and random.random() < 0.5
        outputs = []
        for image in images:
            if horizontal:
                image = cv2.flip(image, 1)
            if vertical:
                image = cv2.flip(image, 0)
            if transpose:
                image = image.transpose(1, 0, 2)
            outputs.append(np.ascontiguousarray(image))
        return outputs

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        sequence, center_index = self.samples[index]
        names = self.sequences[sequence]
        indices = self._neighbor_indices(center_index, len(names))
        infrared = [
            read_rgb(self.infrared_root / sequence / names[i])
            for i in indices
        ]
        visible = [
            read_rgb(self.visible_root / sequence / names[i])
            for i in indices
        ]
        infrared, visible = self._joint_crop(infrared, visible)
        augmented = self._joint_augment(infrared + visible)
        infrared = augmented[: self.num_frames]
        visible = augmented[self.num_frames :]

        infrared_tensor = torch.stack(
            [to_tensor(image) for image in infrared], dim=0
        )
        visible_tensor = torch.stack(
            [to_tensor(image) for image in visible], dim=0
        )
        return {
            "infrared": infrared_tensor,
            "visible": visible_tensor,
            "target_infrared": infrared_tensor,
            "target_visible": visible_tensor,
            "sequence": sequence,
            "center_index": center_index,
        }

    def __len__(self) -> int:
        return len(self.samples)
