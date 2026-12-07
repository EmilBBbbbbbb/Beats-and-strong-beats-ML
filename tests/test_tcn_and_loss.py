"""Tests for scratch-initialized TCNBeatNet and ShiftTolerantBCELoss."""

from __future__ import annotations

import torch

from qildo_beats.config import ModelConfig
from qildo_beats.losses import BeatTrackingLoss, ShiftTolerantBCELoss
from qildo_beats.models.tcn import TCNBeatNet


def test_tcn_forward_and_backward_from_scratch() -> None:
    cfg = ModelConfig()
    model = TCNBeatNet(cfg)
    n_params = sum(p.numel() for p in model.parameters())
    assert 500_000 < n_params < 3_000_000

    mel = torch.randn(2, 500, 128)
    valid_mask = torch.ones(2, 500)
    out = model(mel, valid_mask=valid_mask)

    assert out["beat_logits"].shape == (2, 500)
    assert out["downbeat_logits"].shape == (2, 500)
    assert out["tempo_logits"].shape == (2, cfg.num_tempo_bins)

    beat_target = torch.zeros(2, 500)
    beat_target[:, ::25] = 1.0
    down_target = torch.zeros(2, 500)
    down_target[:, ::100] = 1.0
    batch = {
        "beat_target": beat_target,
        "downbeat_target": down_target,
        "valid_mask": valid_mask,
        "tempo_bin": torch.tensor([65, 65], dtype=torch.long),
    }

    loss_fn = BeatTrackingLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

    loss0, _ = loss_fn(out, batch)
    assert torch.isfinite(loss0)
    loss0.backward()
    opt.step()
    opt.zero_grad()

    out2 = model(mel, valid_mask=valid_mask)
    loss1, _ = loss_fn(out2, batch)
    assert float(loss1.item()) < float(loss0.item())


def test_shift_tolerant_bce_accepts_40ms_shift() -> None:
    loss_fn = ShiftTolerantBCELoss(tolerance_frames=2, pos_weight=8.0)
    target = torch.zeros(1, 100)
    target[0, 50] = 1.0

    logits_exact = torch.full((1, 100), -5.0)
    logits_exact[0, 50] = 5.0

    logits_shifted = torch.full((1, 100), -5.0)
    logits_shifted[0, 52] = 5.0  # +2 frames = +40 ms

    logits_far = torch.full((1, 100), -5.0)
    logits_far[0, 60] = 5.0  # +10 frames = +200 ms

    l_exact = float(loss_fn(logits_exact, target).item())
    l_shift = float(loss_fn(logits_shifted, target).item())
    l_far = float(loss_fn(logits_far, target).item())

    assert abs(l_exact - l_shift) < 1e-4
    assert l_far > l_shift * 5.0
