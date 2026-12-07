"""Serializable configuration dataclasses for Qildo Beat Tracking."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class AudioConfig:
    """Audio frontend parameters producing exact 50.0 fps 128-bin log-Mel frames."""

    sr: int = 22050
    n_fft: int = 1024
    hop_length: int = 441
    n_mels: int = 128
    fmin: float = 30.0
    fmax: float = 11000.0
    eps: float = 1e-6

    @property
    def fps(self) -> float:
        return float(self.sr) / float(self.hop_length)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AudioConfig:
        return cls(**data)


@dataclass(frozen=True)
class ModelConfig:
    """Architecture hyperparameters for the scratch-trained 2D-CNN + Dilated TCN."""

    in_mels: int = 128
    conv_channels: int = 32
    tcn_channels: int = 64
    tcn_layers: int = 10
    kernel_size: int = 5
    dropout: float = 0.1
    num_tempo_bins: int = 161
    min_bpm: float = 55.0
    max_bpm: float = 215.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ModelConfig:
        return cls(**data)


@dataclass(frozen=True)
class DBNConfig:
    """Hyperparameters for the custom NumPy/Numba Bar-Pointer HMM/DBN decoder."""

    fps: int = 100
    min_bpm: float = 55.0
    max_bpm: float = 215.0
    meters: tuple[int, ...] = (3, 4)
    transition_lambda: float = 100.0
    max_tempo_change: float = 0.12
    observation_lambda: float = 16.0
    intro_energy_rel_thresh: float = 0.02
    min_beat_activation: float = 0.05
    tempo_prior_weight: float = 0.02

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["meters"] = list(self.meters)
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DBNConfig:
        copied = dict(data)
        if "meters" in copied:
            copied["meters"] = tuple(int(m) for m in copied["meters"])
        return cls(**copied)


@dataclass
class TrainConfig:
    """Training hyperparameters tailored for Kaggle / Colab T4 and <=15 GB disk."""

    crop_frames: int = 1500
    batch_size: int = 16
    lr: float = 1e-3
    weight_decay: float = 1e-4
    epochs: int = 40
    grad_clip: float = 1.0
    seed: int = 42
    max_disk_gb: float = 15.0
    num_workers: int = 2
    val_decode_every: int = 1
    tempo_loss_weight: float = 0.1
    downbeat_loss_weight: float = 1.5
    pos_weight: float = 8.0
    tolerance_frames: int = 2
    audio: AudioConfig = field(default_factory=AudioConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    dbn: DBNConfig = field(default_factory=DBNConfig)

    def to_dict(self) -> dict[str, Any]:
        return {
            "crop_frames": self.crop_frames,
            "batch_size": self.batch_size,
            "lr": self.lr,
            "weight_decay": self.weight_decay,
            "epochs": self.epochs,
            "grad_clip": self.grad_clip,
            "seed": self.seed,
            "max_disk_gb": self.max_disk_gb,
            "num_workers": self.num_workers,
            "val_decode_every": self.val_decode_every,
            "tempo_loss_weight": self.tempo_loss_weight,
            "downbeat_loss_weight": self.downbeat_loss_weight,
            "pos_weight": self.pos_weight,
            "tolerance_frames": self.tolerance_frames,
            "audio": self.audio.to_dict(),
            "model": self.model.to_dict(),
            "dbn": self.dbn.to_dict(),
        }
