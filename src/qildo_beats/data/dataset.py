"""PyTorch Dataset with on-the-fly spectrogram augmentations and stem-mixing hooks."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from qildo_beats.config import AudioConfig, ModelConfig
from qildo_beats.data.cache import ManifestEntry, load_track_cache


def build_frame_targets(
    beat_times: np.ndarray,
    downbeat_times: np.ndarray,
    num_frames: int,
    fps: float,
    bpm_median: float,
    model_cfg: ModelConfig,
    valid_frames: int | None = None,
) -> dict[str, torch.Tensor]:
    """Convert beat/downbeat timestamps into dense 50 fps binary targets and aux tempo bin."""
    beat_target = np.zeros(num_frames, dtype=np.float32)
    downbeat_target = np.zeros(num_frames, dtype=np.float32)

    if beat_times.size > 0:
        idx = np.rint(beat_times * fps).astype(np.int64)
        idx = idx[(idx >= 0) & (idx < num_frames)]
        beat_target[idx] = 1.0

    if downbeat_times.size > 0:
        d_idx = np.rint(downbeat_times * fps).astype(np.int64)
        d_idx = d_idx[(d_idx >= 0) & (d_idx < num_frames)]
        downbeat_target[d_idx] = 1.0

    v_len = num_frames if valid_frames is None else min(num_frames, int(valid_frames))
    valid_mask = np.zeros(num_frames, dtype=np.float32)
    valid_mask[:v_len] = 1.0

    tempo_bin = -100
    if model_cfg.min_bpm <= bpm_median <= model_cfg.max_bpm:
        tempo_bin = int(round(bpm_median - model_cfg.min_bpm))
        tempo_bin = max(0, min(model_cfg.num_tempo_bins - 1, tempo_bin))

    return {
        "beat_target": torch.from_numpy(beat_target),
        "downbeat_target": torch.from_numpy(downbeat_target),
        "valid_mask": torch.from_numpy(valid_mask),
        "tempo_bin": torch.tensor(tempo_bin, dtype=torch.long),
    }


def _mix_stems_logsumexp(
    mel_drums: np.ndarray,
    mel_harmonic: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Forward-compatible Stage-2 stem mixing directly in log-Mel space."""
    drop_drums = rng.random() < 0.20
    harmonic_gain = float(rng.uniform(-3.0, 3.0))
    harm_shifted = mel_harmonic + harmonic_gain

    if drop_drums:
        # Simulate drumless intro in the opening 2-8 seconds (100-400 frames at 50 fps).
        t_len = mel_drums.shape[0]
        intro_frames = min(t_len, int(rng.integers(100, 401)))
        drums_gain = np.full((t_len, 1), float(rng.uniform(-4.0, 3.0)), dtype=np.float32)
        drums_gain[:intro_frames] = -30.0
        drums_shifted = mel_drums + drums_gain
    else:
        drums_shifted = mel_drums + float(rng.uniform(-4.0, 3.0))

    stacked = np.stack([drums_shifted, harm_shifted], axis=0)
    max_val = np.max(stacked, axis=0)
    return max_val + np.log(np.sum(np.exp(stacked - max_val), axis=0) + 1e-8)


class BeatTrackDataset(Dataset):
    """Training/validation Dataset reading float16 .npz cache with spectrogram augmentations."""

    def __init__(
        self,
        entries: list[ManifestEntry],
        audio_cfg: AudioConfig | None = None,
        model_cfg: ModelConfig | None = None,
        crop_frames: int = 1500,
        augment: bool = False,
        seed: int = 42,
    ) -> None:
        self.entries = list(entries)
        self.audio_cfg = audio_cfg or AudioConfig()
        self.model_cfg = model_cfg or ModelConfig()
        self.crop_frames = int(crop_frames)
        self.augment = bool(augment)
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.entries)

    def _augment_sample(
        self,
        mel: np.ndarray,
        beat_times: np.ndarray,
        downbeat_times: np.ndarray,
        bpm_median: float,
        crop_start_s: float,
        valid_frames: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, int]:
        """Apply tempo-preserving/scaling augmentations to a cropped log-Mel window."""
        fps = self.audio_cfg.fps
        t_len, n_mels = mel.shape

        # 1. Time-stretch (+-15%), scaling beat timestamps and BPM proportionally.
        if self.rng.random() < 0.7:
            rate = float(self.rng.uniform(0.85, 1.15))
            new_len = max(16, int(round(t_len / rate)))
            mel_t = torch.from_numpy(mel.T).unsqueeze(0)  # (1, M, T)
            stretched = F.interpolate(mel_t, size=new_len, mode="linear", align_corners=False)
            mel = stretched.squeeze(0).transpose(0, 1).numpy()
            beat_times = beat_times / rate
            downbeat_times = downbeat_times / rate
            bpm_median = bpm_median * rate
            valid_frames = min(self.crop_frames, max(1, int(round(valid_frames / rate))))
            # Re-pad or trim back to crop_frames after stretching.
            if mel.shape[0] >= self.crop_frames:
                mel = mel[: self.crop_frames]
            else:
                pad_amt = self.crop_frames - mel.shape[0]
                floor_val = float(np.log(self.audio_cfg.eps))
                mel = np.pad(mel, ((0, pad_amt), (0, 0)), constant_values=floor_val)

        # 2. Random gain and spectral EQ tilt.
        if self.rng.random() < 0.8:
            gain = float(self.rng.uniform(-2.0, 2.0))
            tilt = np.linspace(
                float(self.rng.uniform(-1.5, 1.5)),
                float(self.rng.uniform(-1.5, 1.5)),
                n_mels,
                dtype=np.float32,
            )
            mel = mel + gain + tilt[None, :]

        # 3. Intro attenuation / sparse low-end start simulation (Error #1 defense).
        if crop_start_s < 1.0 and self.rng.random() < 0.35:
            fade_frames = min(mel.shape[0], int(self.rng.integers(int(1.5 * fps), int(5.0 * fps))))
            fade = np.linspace(-6.0, 0.0, fade_frames, dtype=np.float32)[:, None]
            mel[:fade_frames, :24] += fade

        # 4. SpecAugment frequency and short time masks.
        if self.rng.random() < 0.7:
            fill_val = float(np.mean(mel))
            for _ in range(int(self.rng.integers(1, 3))):
                f_w = int(self.rng.integers(4, 18))
                f0 = int(self.rng.integers(0, max(1, n_mels - f_w)))
                mel[:, f0 : f0 + f_w] = fill_val
            for _ in range(int(self.rng.integers(1, 3))):
                t_w = int(self.rng.integers(2, 8))
                t0 = int(self.rng.integers(0, max(1, mel.shape[0] - t_w)))
                mel[t0 : t0 + t_w, :] = fill_val

        return mel.astype(np.float32), beat_times, downbeat_times, float(bpm_median), valid_frames

    def __getitem__(self, index: int) -> dict[str, Any]:
        entry = self.entries[index]
        cached = load_track_cache(entry.cache_path)

        if "mel_drums" in cached and "mel_harmonic" in cached and self.augment:
            mel = _mix_stems_logsumexp(cached["mel_drums"], cached["mel_harmonic"], self.rng)
        else:
            mel = cached["mel"]

        beat_times = cached["beat_times"]
        downbeat_times = cached["downbeat_times"]
        bpm_median = float(entry.bpm_median)
        fps = self.audio_cfg.fps
        total_frames = mel.shape[0]

        if self.augment and self.crop_frames > 0:
            if total_frames > self.crop_frames:
                # Bias 25% of crops to start at frame 0 to reinforce intro tracking.
                if self.rng.random() < 0.25:
                    start = 0
                else:
                    start = int(self.rng.integers(0, total_frames - self.crop_frames + 1))
                end = start + self.crop_frames
                mel_crop = mel[start:end].copy()
                valid_frames = self.crop_frames
            else:
                start = 0
                valid_frames = total_frames
                pad_amt = self.crop_frames - total_frames
                floor_val = float(np.log(self.audio_cfg.eps))
                mel_crop = np.pad(mel, ((0, pad_amt), (0, 0)), constant_values=floor_val)

            start_s = float(start) / fps
            end_s = float(start + valid_frames) / fps
            b_rel = beat_times[(beat_times >= start_s) & (beat_times < end_s)] - start_s
            d_rel = downbeat_times[(downbeat_times >= start_s) & (downbeat_times < end_s)] - start_s

            mel_crop, b_rel, d_rel, bpm_aug, valid_frames = self._augment_sample(
                mel_crop, b_rel, d_rel, bpm_median, start_s, valid_frames
            )
            targets = build_frame_targets(
                b_rel,
                d_rel,
                num_frames=mel_crop.shape[0],
                fps=fps,
                bpm_median=bpm_aug,
                model_cfg=self.model_cfg,
                valid_frames=valid_frames,
            )
            return {
                "mel": torch.from_numpy(mel_crop),
                "track_id": entry.track_id,
                **targets,
            }

        targets = build_frame_targets(
            beat_times,
            downbeat_times,
            num_frames=total_frames,
            fps=fps,
            bpm_median=bpm_median,
            model_cfg=self.model_cfg,
            valid_frames=total_frames,
        )
        return {
            "mel": torch.from_numpy(mel.astype(np.float32)),
            "rms": torch.from_numpy(cached.get("rms", np.ones(total_frames, dtype=np.float32))),
            "beat_times": beat_times,
            "downbeat_times": downbeat_times,
            "beat_positions": cached["beat_positions"],
            "track_id": entry.track_id,
            **targets,
        }
