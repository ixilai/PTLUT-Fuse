#!/usr/bin/env python3
"""Train PTLUT-Fuse on aligned infrared–visible clips."""

from __future__ import annotations

import argparse
import copy
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from PTLUTFuse import PTLUTFuse
from PTLUTFuse.data import PairedVideoClipDataset
from PTLUTFuse.losses import (
    FusionObjective,
    state_consistency_loss,
    temporal_consistency_loss,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", default="configs/train_PTLUTFuse.yml"
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--resume", default=None)
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def rgb_to_y(sequence: torch.Tensor) -> torch.Tensor:
    if sequence.shape[2] == 1:
        return sequence
    return (
        0.299 * sequence[:, :, 0:1]
        + 0.587 * sequence[:, :, 1:2]
        + 0.114 * sequence[:, :, 2:3]
    )


@torch.no_grad()
def update_ema(
    ema_model: torch.nn.Module,
    model: torch.nn.Module,
    decay: float,
) -> None:
    ema_state = ema_model.state_dict()
    model_state = model.state_dict()
    for key, ema_value in ema_state.items():
        model_value = model_state[key].detach()
        if torch.is_floating_point(ema_value):
            ema_value.mul_(decay).add_(model_value, alpha=1.0 - decay)
        else:
            ema_value.copy_(model_value)


def save_checkpoint(
    output_dir: Path,
    iteration: int,
    epoch: int,
    model: PTLUTFuse,
    ema_model: PTLUTFuse,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.MultiStepLR,
) -> None:
    model_dir = output_dir / "models"
    state_dir = output_dir / "training_states"
    model_dir.mkdir(parents=True, exist_ok=True)
    state_dir.mkdir(parents=True, exist_ok=True)
    model_payload = {
        "params": model.state_dict(),
        "params_ema": ema_model.state_dict(),
    }
    torch.save(model_payload, model_dir / f"net_g_{iteration}.pth")
    torch.save(model_payload, model_dir / "net_g_latest.pth")
    torch.save(
        {
            "iteration": iteration,
            "epoch": epoch,
            "params": model.state_dict(),
            "params_ema": ema_model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
        },
        state_dir / "latest.state",
    )


def main() -> None:
    cv2.setNumThreads(1)
    args = parse_args()
    with Path(args.config).open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    seed = int(config["experiment"]["seed"])
    set_seed(seed)
    requested_device = args.device
    if requested_device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")
    device = torch.device(requested_device)

    data_config = config["data"]
    dataset = PairedVideoClipDataset(
        infrared_root=data_config["infrared_root"],
        visible_root=data_config["visible_root"],
        num_frames=int(data_config["num_frames"]),
        crop_size=int(data_config["crop_size"]),
        intervals=tuple(data_config["intervals"]),
        horizontal_flip=bool(data_config["horizontal_flip"]),
        rotation=bool(data_config["rotation"]),
    )
    loader = DataLoader(
        dataset,
        batch_size=int(data_config["batch_size"]),
        shuffle=True,
        num_workers=int(data_config["num_workers"]),
        pin_memory=bool(data_config["pin_memory"]),
        drop_last=False,
        persistent_workers=int(data_config["num_workers"]) > 0,
    )

    model = PTLUTFuse(**config["model"]).to(device)
    ema_model = copy.deepcopy(model).eval()
    for parameter in ema_model.parameters():
        parameter.requires_grad_(False)

    objective_config = config["objective"]
    fusion_objective = FusionObjective(
        **objective_config["fusion"]
    ).to(device)
    training_config = config["training"]
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(training_config["optimizer"]["learning_rate"]),
        weight_decay=float(
            training_config["optimizer"]["weight_decay"]
        ),
    )
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer,
        milestones=list(training_config["scheduler"]["milestones"]),
        gamma=float(training_config["scheduler"]["gamma"]),
    )

    iteration = 0
    start_epoch = 0
    if args.resume:
        state = torch.load(args.resume, map_location=device, weights_only=True)
        model.load_state_dict(state["params"], strict=True)
        ema_model.load_state_dict(state["params_ema"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        iteration = int(state["iteration"])
        start_epoch = int(state["epoch"])

    output_dir = Path(config["experiment"]["output_dir"])
    total_iterations = int(training_config["total_iterations"])
    log_every = int(training_config["log_every"])
    save_every = int(training_config["save_every"])
    temporal_weight = float(objective_config["temporal_weight"])
    state_weight = float(objective_config["state_weight"])
    temperature = float(objective_config["temporal_temperature"])
    gradient_clip = float(training_config["gradient_clip"])
    ema_decay = float(training_config["ema_decay"])

    model.train()
    started = time.perf_counter()
    epoch = start_epoch
    while iteration < total_iterations:
        epoch += 1
        for batch in loader:
            if iteration >= total_iterations:
                break
            iteration += 1
            infrared_rgb = batch["infrared"].to(
                device, non_blocking=True
            )
            visible_rgb = batch["visible"].to(
                device, non_blocking=True
            )
            target_ir_rgb = batch["target_infrared"].to(
                device, non_blocking=True
            )
            target_vi_rgb = batch["target_visible"].to(
                device, non_blocking=True
            )
            infrared = rgb_to_y(infrared_rgb)
            visible_y = rgb_to_y(visible_rgb)
            target_ir = rgb_to_y(target_ir_rgb)
            target_vi = rgb_to_y(target_vi_rgb)

            optimizer.zero_grad(set_to_none=True)
            fused, _, auxiliary = model(
                infrared,
                visible_y,
                return_auxiliary=True,
            )
            states = torch.stack(
                [frame["state_t"] for frame in auxiliary], dim=1
            )
            batch_size, frames, channels, height, width = fused.shape
            fusion_losses = fusion_objective(
                fused.reshape(-1, channels, height, width),
                target_ir.reshape(-1, channels, height, width),
                target_vi.reshape(-1, channels, height, width),
            )
            temporal_loss = temporal_consistency_loss(
                fused, temperature=temperature
            )
            state_loss = state_consistency_loss(states)
            total_loss = (
                fusion_losses["fusion"]
                + temporal_weight * temporal_loss
                + state_weight * state_loss
            )
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), gradient_clip
            )
            optimizer.step()
            scheduler.step()
            update_ema(ema_model, model, ema_decay)

            if iteration % log_every == 0:
                elapsed = time.perf_counter() - started
                print(
                    f"epoch={epoch} iter={iteration}/{total_iterations} "
                    f"lr={optimizer.param_groups[0]['lr']:.2e} "
                    f"loss={total_loss.item():.6f} "
                    f"fusion={fusion_losses['fusion'].item():.6f} "
                    f"temp={temporal_loss.item():.6f} "
                    f"state={state_loss.item():.6f} "
                    f"time={elapsed:.1f}s",
                    flush=True,
                )
            if iteration % save_every == 0:
                save_checkpoint(
                    output_dir,
                    iteration,
                    epoch,
                    model,
                    ema_model,
                    optimizer,
                    scheduler,
                )

    save_checkpoint(
        output_dir,
        iteration,
        epoch,
        model,
        ema_model,
        optimizer,
        scheduler,
    )
    print(f"Training complete: {output_dir}", flush=True)


if __name__ == "__main__":
    main()
