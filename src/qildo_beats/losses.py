"""Shift-tolerant BCE loss for +-40 ms annotation jitter and combined multi-task loss."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ShiftTolerantBCELoss(nn.Module):
    """BCE loss allowing +-tolerance_frames peak alignment and masking neighbor negatives."""

    def __init__(self, tolerance_frames: int = 2, pos_weight: float = 8.0) -> None:
        super().__init__()
        self.tolerance_frames = int(tolerance_frames)
        self.pos_weight = float(pos_weight)

    def forward(
        self,
        logits: torch.Tensor,
        target: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute shift-tolerant BCE loss over (B, T) logits and binary target."""
        if valid_mask is None:
            mask = torch.ones_like(target, dtype=logits.dtype)
        else:
            mask = valid_mask.to(logits.dtype)

        tol = self.tolerance_frames
        if tol > 0:
            k = 2 * tol + 1
            logits_max = F.max_pool1d(logits.unsqueeze(1), kernel_size=k, stride=1, padding=tol).squeeze(1)
            pos_zone = F.max_pool1d(target.unsqueeze(1), kernel_size=k, stride=1, padding=tol).squeeze(1)
        else:
            logits_max = logits
            pos_zone = target

        pos_loss = (
            F.binary_cross_entropy_with_logits(
                logits_max, torch.ones_like(logits_max), reduction="none"
            )
            * target
            * self.pos_weight
        )
        neg_mask = (1.0 - pos_zone).clamp(min=0.0)
        neg_loss = (
            F.binary_cross_entropy_with_logits(
                logits, torch.zeros_like(logits), reduction="none"
            )
            * neg_mask
        )

        total = (pos_loss + neg_loss) * mask
        return total.sum() / mask.sum().clamp(min=1.0)


class BeatTrackingLoss(nn.Module):
    """Combined shift-tolerant beat + downbeat loss and auxiliary tempo classification loss."""

    def __init__(
        self,
        tolerance_frames: int = 2,
        pos_weight: float = 8.0,
        downbeat_weight: float = 1.5,
        tempo_weight: float = 0.1,
    ) -> None:
        super().__init__()
        self.beat_loss_fn = ShiftTolerantBCELoss(
            tolerance_frames=tolerance_frames, pos_weight=pos_weight
        )
        self.downbeat_loss_fn = ShiftTolerantBCELoss(
            tolerance_frames=tolerance_frames, pos_weight=pos_weight * 1.5
        )
        self.downbeat_weight = float(downbeat_weight)
        self.tempo_weight = float(tempo_weight)
        self.tempo_ce = nn.CrossEntropyLoss(ignore_index=-100)

    def forward(
        self,
        outputs: dict[str, torch.Tensor],
        batch: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, dict[str, float]]:
        valid_mask = batch.get("valid_mask")
        l_beat = self.beat_loss_fn(outputs["beat_logits"], batch["beat_target"], valid_mask)
        l_down = self.downbeat_loss_fn(
            outputs["downbeat_logits"], batch["downbeat_target"], valid_mask
        )
        loss = l_beat + self.downbeat_weight * l_down

        l_tempo_val = 0.0
        if "tempo_bin" in batch and self.tempo_weight > 0.0:
            tempo_targets = batch["tempo_bin"]
            if (tempo_targets != -100).any():
                l_tempo = self.tempo_ce(outputs["tempo_logits"], tempo_targets)
                loss = loss + self.tempo_weight * l_tempo
                l_tempo_val = float(l_tempo.detach().item())

        metrics = {
            "loss": float(loss.detach().item()),
            "beat_loss": float(l_beat.detach().item()),
            "downbeat_loss": float(l_down.detach().item()),
            "tempo_loss": l_tempo_val,
        }
        return loss, metrics
