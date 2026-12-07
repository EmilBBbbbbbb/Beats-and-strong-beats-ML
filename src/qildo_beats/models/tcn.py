"""2D-CNN + Non-causal Dilated Gated TCN beat/downbeat model trained strictly from scratch."""

from __future__ import annotations

import torch
import torch.nn as nn

from qildo_beats.config import ModelConfig


class _GatedDilatedTCNBlock(nn.Module):
    """Non-causal residual gated dilated convolution block with skip output."""

    def __init__(self, channels: int, kernel_size: int, dilation: int, dropout: float) -> None:
        super().__init__()
        padding = ((kernel_size - 1) * dilation) // 2
        self.conv = nn.Conv1d(
            channels,
            2 * channels,
            kernel_size=kernel_size,
            dilation=dilation,
            padding=padding,
        )
        self.norm = nn.GroupNorm(num_groups=min(8, channels), num_channels=channels)
        self.dropout = nn.Dropout(dropout)
        self.res_proj = nn.Conv1d(channels, channels, kernel_size=1)
        self.skip_proj = nn.Conv1d(channels, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.conv(x)
        a, b = h.chunk(2, dim=1)
        z = torch.tanh(a) * torch.sigmoid(b)
        z = self.norm(z)
        z = self.dropout(z)
        res = x + self.res_proj(z)
        skip = self.skip_proj(z)
        return res, skip


class TCNBeatNet(nn.Module):
    """Stage-1 baseline: 2D-CNN acoustic frontend + 10-layer Dilated TCN (~1.1M params)."""

    def __init__(self, cfg: ModelConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or ModelConfig()
        c_conv = self.cfg.conv_channels
        c_tcn = self.cfg.tcn_channels

        # 3-stage 2D-CNN pooling only along frequency (128 -> 32 -> 8 -> 2), keeping 50 fps intact.
        self.frontend = nn.Sequential(
            nn.Conv2d(1, c_conv, kernel_size=3, padding=1),
            nn.BatchNorm2d(c_conv),
            nn.ELU(inplace=True),
            nn.MaxPool2d(kernel_size=(1, 4)),
            nn.Conv2d(c_conv, c_conv, kernel_size=3, padding=1),
            nn.BatchNorm2d(c_conv),
            nn.ELU(inplace=True),
            nn.MaxPool2d(kernel_size=(1, 4)),
            nn.Conv2d(c_conv, c_conv * 2, kernel_size=3, padding=1),
            nn.BatchNorm2d(c_conv * 2),
            nn.ELU(inplace=True),
            nn.MaxPool2d(kernel_size=(1, 4)),
        )

        freq_after_pool = max(1, self.cfg.in_mels // 64)
        proj_in = (c_conv * 2) * freq_after_pool
        self.in_proj = nn.Conv1d(proj_in, c_tcn, kernel_size=1)

        self.tcn_blocks = nn.ModuleList(
            [
                _GatedDilatedTCNBlock(
                    channels=c_tcn,
                    kernel_size=self.cfg.kernel_size,
                    dilation=2**i,
                    dropout=self.cfg.dropout,
                )
                for i in range(self.cfg.tcn_layers)
            ]
        )

        self.out_act = nn.ELU(inplace=True)
        self.beat_head = nn.Conv1d(c_tcn, 1, kernel_size=1)
        self.downbeat_head = nn.Conv1d(c_tcn, 1, kernel_size=1)
        self.tempo_head = nn.Linear(c_tcn, self.cfg.num_tempo_bins)

        self._init_weights_from_scratch()

    def _init_weights_from_scratch(self) -> None:
        """Explicit random initialization (strictly from scratch per AGENTS.md)."""
        for module in self.modules():
            if isinstance(module, (nn.Conv1d, nn.Conv2d)):
                nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, (nn.BatchNorm2d, nn.GroupNorm)):
                if module.weight is not None:
                    nn.init.ones_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

        # Sparse-event prior bias (~7% initial positive probability) stabilizes early BCE training.
        if self.beat_head.bias is not None:
            nn.init.constant_(self.beat_head.bias, -2.5)
        if self.downbeat_head.bias is not None:
            nn.init.constant_(self.downbeat_head.bias, -3.5)

    def forward(
        self,
        mel: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Forward pass on (B, T, 128) log-Mel -> frame-level logits and aux tempo logits."""
        x = mel.unsqueeze(1)  # (B, 1, T, 128)
        feat = self.frontend(x)  # (B, C', T, 2)
        bsz, ch, t_len, f_bins = feat.shape
        feat = feat.permute(0, 1, 3, 2).reshape(bsz, ch * f_bins, t_len)

        h = self.in_proj(feat)
        skip_sum = torch.zeros_like(h)
        for block in self.tcn_blocks:
            h, skip = block(h)
            skip_sum = skip_sum + skip

        out_feat = self.out_act(skip_sum)  # (B, C_tcn, T)
        beat_logits = self.beat_head(out_feat).squeeze(1)
        downbeat_logits = self.downbeat_head(out_feat).squeeze(1)

        if valid_mask is not None:
            mask = valid_mask.unsqueeze(1).to(out_feat.dtype)
            pooled = (out_feat * mask).sum(dim=-1) / mask.sum(dim=-1).clamp(min=1.0)
        else:
            pooled = out_feat.mean(dim=-1)

        tempo_logits = self.tempo_head(pooled)
        return {
            "beat_logits": beat_logits,
            "downbeat_logits": downbeat_logits,
            "tempo_logits": tempo_logits,
        }
