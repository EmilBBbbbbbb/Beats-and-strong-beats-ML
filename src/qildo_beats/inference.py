"""Offline inference engine (auto CUDA fp16 / CPU fp32) with chunked overlap-add."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from qildo_beats.audio import LogMelExtractor, compute_rms_envelope, load_audio_mono
from qildo_beats.config import AudioConfig, DBNConfig, ModelConfig
from qildo_beats.decoding.dbn import BarPointerDBN
from qildo_beats.models.tcn import TCNBeatNet


def resolve_device(device: str | None = None) -> torch.device:
    """Select CUDA if available when device is None/'auto', else CPU."""
    if device is None or device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


class BeatTracker:
    """Self-contained offline beat & downbeat tracker for Qildo Task 4."""

    def __init__(
        self,
        weights_path: str | Path,
        device: str | None = "auto",
        dbn_cfg_override: DBNConfig | None = None,
        chunk_frames: int = 4500,
        overlap_frames: int = 500,
    ) -> None:
        w_path = Path(weights_path)
        if not w_path.exists():
            raise FileNotFoundError(
                f"Model weights not found at {w_path}. "
                "Train the model first (scripts/train_baseline.py) or pass --weights."
            )

        payload: dict[str, Any] = torch.load(w_path, map_location="cpu", weights_only=True)
        self.audio_cfg = AudioConfig.from_dict(payload["audio_config"])
        self.model_cfg = ModelConfig.from_dict(payload["model_config"])
        self.dbn_cfg = dbn_cfg_override or DBNConfig.from_dict(payload["dbn_config"])

        self.device = resolve_device(device)
        self.use_fp16 = self.device.type == "cuda"
        self.chunk_frames = int(chunk_frames)
        self.overlap_frames = int(overlap_frames)

        self.extractor = LogMelExtractor(self.audio_cfg).to(self.device)
        self.extractor.eval()

        self.model = TCNBeatNet(self.model_cfg).to(self.device)
        self.model.load_state_dict(payload["model_state_dict"], strict=True)
        self.model.eval()

        self.dbn = BarPointerDBN(self.dbn_cfg)

    def _predict_mel_probs(self, mel: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
        """Run TCN on (T, 128) log-Mel using overlap-add if longer than chunk_frames."""
        total_t = mel.shape[0]
        if total_t <= self.chunk_frames:
            inp = mel.unsqueeze(0).to(self.device)
            with torch.inference_mode():
                with torch.amp.autocast(device_type=self.device.type, enabled=self.use_fp16):
                    out = self.model(inp)
                beat_p = torch.sigmoid(out["beat_logits"][0].float()).cpu().numpy()
                down_p = torch.sigmoid(out["downbeat_logits"][0].float()).cpu().numpy()
            return beat_p, down_p

        step = max(1, self.chunk_frames - self.overlap_frames)
        beat_acc = np.zeros(total_t, dtype=np.float64)
        down_acc = np.zeros(total_t, dtype=np.float64)
        weight_acc = np.zeros(total_t, dtype=np.float64)

        start = 0
        while start < total_t:
            end = min(total_t, start + self.chunk_frames)
            chunk = mel[start:end].unsqueeze(0).to(self.device)
            with torch.inference_mode():
                with torch.amp.autocast(device_type=self.device.type, enabled=self.use_fp16):
                    out = self.model(chunk)
                b_chunk = torch.sigmoid(out["beat_logits"][0].float()).cpu().numpy()
                d_chunk = torch.sigmoid(out["downbeat_logits"][0].float()).cpu().numpy()

            c_len = end - start
            w = np.ones(c_len, dtype=np.float64)
            fade = min(self.overlap_frames // 2, c_len // 4)
            if fade > 0:
                if start > 0:
                    w[:fade] = np.linspace(0.05, 1.0, fade)
                if end < total_t:
                    w[-fade:] = np.linspace(1.0, 0.05, fade)

            beat_acc[start:end] += b_chunk * w
            down_acc[start:end] += d_chunk * w
            weight_acc[start:end] += w

            if end == total_t:
                break
            start += step

        weight_acc = np.maximum(weight_acc, 1e-8)
        return (beat_acc / weight_acc).astype(np.float32), (down_acc / weight_acc).astype(np.float32)

    def predict_waveform(self, mono_waveform: np.ndarray) -> list[dict[str, float | int]]:
        """Predict beat and downbeat timeline from a mono float32 waveform at audio_cfg.sr."""
        if mono_waveform.size == 0:
            return []

        rms = compute_rms_envelope(
            mono_waveform,
            hop_length=self.audio_cfg.hop_length,
            frame_length=self.audio_cfg.n_fft,
        )
        wav_tensor = torch.from_numpy(mono_waveform).to(self.device)
        with torch.inference_mode():
            mel = self.extractor(wav_tensor)  # (T, 128)

        beat_p, down_p = self._predict_mel_probs(mel)
        return self.dbn.decode(
            beat_p,
            down_p,
            rms_50fps=rms,
            source_fps=self.audio_cfg.fps,
        )

    def predict_file(self, wav_path: str | Path) -> list[dict[str, float | int]]:
        """Load WAV (44.1 kHz stereo or any WAV), extract features, and decode beats."""
        mono, _sr = load_audio_mono(wav_path, target_sr=self.audio_cfg.sr)
        return self.predict_waveform(mono)
