"""Minimal CPU checks for the clean PTLUT-Fuse release."""

from __future__ import annotations

import unittest
from hashlib import sha256
from pathlib import Path

import torch

from PTLUTFuse import PTLUTFuse
from PTLUTFuse.checkpoint import load_checkpoint


ROOT = Path(__file__).resolve().parents[1]


class ReleaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        torch.set_num_threads(1)

    def test_model_shape_and_parameter_count(self) -> None:
        model = PTLUTFuse().eval()
        infrared = torch.rand(1, 3, 1, 16, 24)
        visible = torch.rand(1, 3, 1, 16, 24)
        with torch.inference_mode():
            fused, state = model(infrared, visible)
        self.assertEqual(fused.shape, infrared.shape)
        self.assertEqual(state.shape, (1, 16, 16, 24))
        self.assertEqual(
            sum(parameter.numel() for parameter in model.parameters()),
            27499,
        )

    def test_released_checkpoint_loads_strictly(self) -> None:
        checkpoint = ROOT / "weights" / "PTLUTFuse_54000.pth"
        self.assertEqual(
            sha256(checkpoint.read_bytes()).hexdigest(),
            "41384402b84bfff5db13a498b299ddbe2dd3778750c7a2e1a99eab733508b4e7",
        )
        model = PTLUTFuse()
        load_checkpoint(model, checkpoint, device="cpu", prefer_ema=True)

    def test_future_frames_do_not_change_the_prefix(self) -> None:
        model = PTLUTFuse().eval()
        load_checkpoint(model, ROOT / "weights" / "PTLUTFuse_54000.pth")
        rng = torch.Generator().manual_seed(7)
        ir = torch.rand(1, 6, 1, 24, 32, generator=rng)
        vi = torch.rand(1, 6, 1, 24, 32, generator=rng)
        with torch.inference_mode():
            prefix, _, aux = model(ir[:, :4], vi[:, :4], return_auxiliary=True)
            full, _ = model(ir, vi)
        torch.testing.assert_close(full[:, :4], prefix, rtol=0, atol=0)
        self.assertEqual(aux[0]["repair_residual"].count_nonzero().item(), 0)


if __name__ == "__main__":
    unittest.main()
