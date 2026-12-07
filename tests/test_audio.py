"""Tests for offline WAV loading, 24-bit fallback, and 50 fps 128 log-Mel frontend."""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
import torch
from scipy.io import wavfile

from qildo_beats.audio import LogMelExtractor, compute_rms_envelope, load_audio_mono
from qildo_beats.config import AudioConfig


def test_load_stereo_44100_and_extract_50fps_mel(tmp_path: Path) -> None:
    sr = 44100
    duration_s = 4.0
    t = np.arange(int(sr * duration_s), dtype=np.float32) / sr
    left = 0.4 * np.sin(2.0 * np.pi * 220.0 * t)
    right = 0.2 * np.sin(2.0 * np.pi * 440.0 * t)
    stereo_i16 = np.stack([left, right], axis=-1)
    stereo_i16 = np.clip(stereo_i16 * 32767.0, -32768, 32767).astype(np.int16)

    wav_path = tmp_path / "stereo_441.wav"
    wavfile.write(wav_path, sr, stereo_i16)

    cfg = AudioConfig()
    mono, out_sr = load_audio_mono(wav_path, target_sr=cfg.sr)
    assert out_sr == 22050
    assert mono.ndim == 1
    assert mono.dtype == np.float32
    assert abs(len(mono) - int(duration_s * cfg.sr)) <= 2

    extractor = LogMelExtractor(cfg)
    mel = extractor(torch.from_numpy(mono))
    rms = compute_rms_envelope(mono, hop_length=cfg.hop_length, frame_length=cfg.n_fft)

    expected_frames = 1 + len(mono) // cfg.hop_length
    assert mel.shape == (expected_frames, 128)
    assert rms.shape == (expected_frames,)
    assert abs(expected_frames - 201) <= 1
    assert torch.isfinite(mel).all()
    assert np.isfinite(rms).all()


def test_load_24bit_pcm_wav(tmp_path: Path) -> None:
    sr = 22050
    n_samples = 2205
    vals = np.linspace(-500000, 500000, n_samples, dtype=np.int32)
    raw = bytearray()
    for v in vals:
        raw.extend(int(v).to_bytes(3, byteorder="little", signed=True))

    wav_path = tmp_path / "pcm24.wav"
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(3)
        wf.setframerate(sr)
        wf.writeframes(bytes(raw))

    mono, out_sr = load_audio_mono(wav_path, target_sr=sr)
    assert out_sr == sr
    assert len(mono) == n_samples
    assert np.isfinite(mono).all()
    assert float(np.max(np.abs(mono))) > 0.04
