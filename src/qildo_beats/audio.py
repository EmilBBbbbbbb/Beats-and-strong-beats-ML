"""Offline audio loading, resampling, 50 fps log-Mel frontend, and RMS envelope."""

from __future__ import annotations

import io
import math
import wave
from pathlib import Path
from typing import BinaryIO

import numpy as np
import torch
import torch.nn as nn
from scipy.io import wavfile
from scipy.signal import resample_poly

from qildo_beats.config import AudioConfig

try:
    import soundfile as _sf
except ImportError:
    _sf = None


def _normalize_pcm_array(data: np.ndarray) -> np.ndarray:
    """Convert integer or float PCM arrays into float32 in [-1.0, 1.0]."""
    if np.issubdtype(data.dtype, np.floating):
        return data.astype(np.float32, copy=False)
    if data.dtype == np.uint8:
        return ((data.astype(np.float32) - 128.0) / 128.0).astype(np.float32)
    if data.dtype == np.int16:
        return (data.astype(np.float32) / 32768.0).astype(np.float32)
    if data.dtype == np.int32:
        return (data.astype(np.float32) / 2147483648.0).astype(np.float32)
    info = np.iinfo(data.dtype)
    scale = float(max(abs(info.min), info.max))
    return (data.astype(np.float32) / scale).astype(np.float32)


def _read_wav_24bit_stdlib(stream: str | Path | BinaryIO) -> tuple[np.ndarray, int]:
    """Decode 24-bit PCM WAV using standard library `wave` when scipy cannot read it."""
    if isinstance(stream, (str, Path)):
        ctx = wave.open(str(stream), "rb")
        should_close = True
    else:
        stream.seek(0)
        ctx = wave.open(stream, "rb")
        should_close = False

    try:
        n_channels = ctx.getnchannels()
        sampwidth = ctx.getsampwidth()
        sr = ctx.getframerate()
        n_frames = ctx.getnframes()
        raw = ctx.readframes(n_frames)
    finally:
        if should_close:
            ctx.close()

    if sampwidth != 3:
        raise ValueError(f"Unsupported fallback sample width: {sampwidth} bytes")

    raw_bytes = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
    # Sign-extend 24-bit little-endian signed integers into int32.
    padded = np.zeros((raw_bytes.shape[0], 4), dtype=np.uint8)
    padded[:, :3] = raw_bytes
    padded[:, 3] = np.where((raw_bytes[:, 2] & 0x80) != 0, 0xFF, 0x00)
    samples = padded.view(np.int32).reshape(-1, n_channels)
    return (samples.astype(np.float32) / 8388608.0), int(sr)


def load_audio_mono(
    source: str | Path | bytes | BinaryIO,
    target_sr: int = 22050,
) -> tuple[np.ndarray, int]:
    """Load WAV audio from disk or memory, downmix to mono, and resample to target_sr."""
    if isinstance(source, (bytes, bytearray)):
        stream: str | Path | BinaryIO = io.BytesIO(source)
    else:
        stream = source

    data: np.ndarray
    orig_sr: int

    if _sf is not None:
        if not isinstance(stream, (str, Path)):
            stream.seek(0)
        data, orig_sr = _sf.read(stream, dtype="float32", always_2d=True)
    else:
        try:
            if not isinstance(stream, (str, Path)):
                stream.seek(0)
            orig_sr, raw_data = wavfile.read(stream)
            data = _normalize_pcm_array(raw_data)
        except Exception:
            data, orig_sr = _read_wav_24bit_stdlib(stream)

    if data.ndim > 1:
        mono = data.mean(axis=-1, dtype=np.float32)
    else:
        mono = data.astype(np.float32, copy=False)

    if mono.size == 0:
        return np.zeros(0, dtype=np.float32), int(target_sr)

    if int(orig_sr) != int(target_sr):
        gcd = math.gcd(int(orig_sr), int(target_sr))
        up = int(target_sr) // gcd
        down = int(orig_sr) // gcd
        mono = resample_poly(mono, up, down).astype(np.float32)

    return np.ascontiguousarray(mono, dtype=np.float32), int(target_sr)


def _hz_to_mel_slaney(freqs: np.ndarray) -> np.ndarray:
    """Convert Hz to Slaney Mel scale (linear below 1 kHz, log above 1 kHz)."""
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = math.log(6.4) / 27.0

    freqs_arr = np.asarray(freqs, dtype=np.float64)
    mels = freqs_arr / f_sp
    above = freqs_arr >= min_log_hz
    mels = np.where(
        above,
        min_log_mel + np.log(np.maximum(freqs_arr, min_log_hz) / min_log_hz) / logstep,
        mels,
    )
    return mels


def _mel_to_hz_slaney(mels: np.ndarray) -> np.ndarray:
    """Inverse Slaney Mel scale conversion."""
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = math.log(6.4) / 27.0

    mels_arr = np.asarray(mels, dtype=np.float64)
    freqs = f_sp * mels_arr
    above = mels_arr >= min_log_mel
    freqs = np.where(
        above,
        min_log_hz * np.exp(logstep * (mels_arr - min_log_mel)),
        freqs,
    )
    return freqs


def build_slaney_mel_filterbank(
    sr: int,
    n_fft: int,
    n_mels: int,
    fmin: float,
    fmax: float,
) -> torch.Tensor:
    """Build area-normalized Slaney Mel filterbank of shape (n_fft // 2 + 1, n_mels)."""
    n_freqs = n_fft // 2 + 1
    fft_freqs = np.linspace(0.0, float(sr) / 2.0, n_freqs, dtype=np.float64)

    mel_min = float(_hz_to_mel_slaney(np.array([fmin]))[0])
    mel_max = float(_hz_to_mel_slaney(np.array([fmax]))[0])
    mel_points = np.linspace(mel_min, mel_max, n_mels + 2, dtype=np.float64)
    hz_points = _mel_to_hz_slaney(mel_points)

    f_diff = np.diff(hz_points)
    ramps = hz_points[:, None] - fft_freqs[None, :]

    weights = np.zeros((n_mels, n_freqs), dtype=np.float64)
    for i in range(n_mels):
        lower = -ramps[i] / max(f_diff[i], 1e-12)
        upper = ramps[i + 2] / max(f_diff[i + 1], 1e-12)
        weights[i] = np.maximum(0.0, np.minimum(lower, upper))

    # Slaney area normalization preserves constant energy per Mel band.
    enorm = 2.0 / np.maximum(hz_points[2 : n_mels + 2] - hz_points[:n_mels], 1e-12)
    weights *= enorm[:, None]
    return torch.from_numpy(weights.T.astype(np.float32))


class LogMelExtractor(nn.Module):
    """Pure-PyTorch 50 fps, 128-bin log-Mel spectrogram extractor (zero external audio deps)."""

    def __init__(self, cfg: AudioConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or AudioConfig()
        window = torch.hann_window(self.cfg.n_fft, periodic=True, dtype=torch.float32)
        mel_fb = build_slaney_mel_filterbank(
            sr=self.cfg.sr,
            n_fft=self.cfg.n_fft,
            n_mels=self.cfg.n_mels,
            fmin=self.cfg.fmin,
            fmax=self.cfg.fmax,
        )
        self.register_buffer("window", window)
        self.register_buffer("mel_fb", mel_fb)

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        """Compute log-Mel spectrogram of shape (B, T_frames, n_mels) from (T,) or (B, T)."""
        squeeze_batch = False
        if waveform.ndim == 1:
            waveform = waveform.unsqueeze(0)
            squeeze_batch = True

        # Ensure minimum length for reflect padding in torch.stft.
        min_len = self.cfg.n_fft // 2 + 1
        if waveform.shape[-1] < min_len:
            waveform = torch.nn.functional.pad(waveform, (0, min_len - waveform.shape[-1]))

        stft = torch.stft(
            waveform.float(),
            n_fft=self.cfg.n_fft,
            hop_length=self.cfg.hop_length,
            win_length=self.cfg.n_fft,
            window=self.window,
            center=True,
            pad_mode="reflect",
            return_complex=True,
        )
        power = stft.real.square() + stft.imag.square()  # (B, n_freqs, T_frames)
        mel = torch.matmul(power.transpose(1, 2), self.mel_fb)  # (B, T_frames, n_mels)
        log_mel = torch.log(mel + self.cfg.eps)
        return log_mel[0] if squeeze_batch else log_mel


def compute_rms_envelope(
    waveform: np.ndarray,
    hop_length: int = 441,
    frame_length: int = 1024,
) -> np.ndarray:
    """Compute frame-aligned RMS energy envelope matching STFT center=True frame count."""
    wav = np.asarray(waveform, dtype=np.float32)
    n_frames = 1 + wav.shape[0] // hop_length
    pad_left = frame_length // 2
    pad_right = max(frame_length - pad_left, (n_frames - 1) * hop_length + frame_length - wav.shape[0] - pad_left)
    padded = np.pad(wav, (pad_left, pad_right), mode="constant")

    # Vectorized strided framing without Python loops.
    strides = (padded.strides[0] * hop_length, padded.strides[0])
    frames = np.lib.stride_tricks.as_strided(
        padded,
        shape=(n_frames, frame_length),
        strides=strides,
        writeable=False,
    )
    rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1) + 1e-12)
    return rms.astype(np.float32)
