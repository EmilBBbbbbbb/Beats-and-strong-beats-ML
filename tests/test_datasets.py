"""Tests for commercial license guards, JAMS/MIDI parsers, streaming ZIP cache, and Dataset."""

from __future__ import annotations

import io
import json
import struct
import zipfile
from pathlib import Path

import numpy as np
import pytest
from scipy.io import wavfile

from qildo_beats.config import AudioConfig, ModelConfig
from qildo_beats.data.cache import (
    ManifestEntry,
    assert_commercial_license,
    assert_disk_budget,
    load_track_cache,
    save_track_cache,
)
from qildo_beats.data.dataset import BeatTrackDataset
from qildo_beats.data.groove import parse_midi_beats, prepare_groove
from qildo_beats.data.guitarset import parse_guitarset_jams, player_split, prepare_guitarset


def _encode_vlq(val: int) -> bytes:
    buf = [val & 0x7F]
    val >>= 7
    while val:
        buf.append((val & 0x7F) | 0x80)
        val >>= 7
    return bytes(reversed(buf))


def _make_synthetic_midi(ppqn: int = 480) -> bytes:
    """Create a Format-0 MIDI with 120 BPM 4/4 for 2 bars, then 150 BPM 3/4 for 2 bars."""
    events = bytearray()
    # Tick 0: Time sig 4/4 (nn=4, dd=2 -> 2^2=4), Tempo 120 BPM (500000 us/q).
    events.extend(_encode_vlq(0) + b"\xFF\x58\x04\x04\x02\x18\x08")
    events.extend(_encode_vlq(0) + b"\xFF\x51\x03" + (500_000).to_bytes(3, "big"))
    # Advance 8 quarter notes (2 bars of 4/4) -> 8 * 480 = 3840 ticks.
    events.extend(_encode_vlq(8 * ppqn) + b"\xFF\x58\x04\x03\x02\x18\x08")
    events.extend(_encode_vlq(0) + b"\xFF\x51\x03" + (400_000).to_bytes(3, "big"))
    # Advance 6 quarter notes (2 bars of 3/4) -> 6 * 480 = 2880 ticks.
    events.extend(_encode_vlq(6 * ppqn) + b"\xFF\x2F\x00")

    mthd = b"MThd" + struct.pack(">IHHH", 6, 0, 1, ppqn)
    mtrk = b"MTrk" + struct.pack(">I", len(events)) + bytes(events)
    return mthd + mtrk


def _make_wav_bytes(duration_s: float = 4.0, sr: int = 22050) -> bytes:
    t = np.arange(int(duration_s * sr), dtype=np.float32) / sr
    samples = np.clip(0.3 * np.sin(2 * np.pi * 220.0 * t) * 32767.0, -32768, 32767).astype(np.int16)
    buf = io.BytesIO()
    wavfile.write(buf, sr, samples)
    return buf.getvalue()


def test_license_guard_blocks_noncommercial() -> None:
    assert_commercial_license("CC BY 4.0")
    assert_commercial_license("CC0")
    assert_commercial_license("MIT")
    assert_commercial_license("Apache 2.0")

    for bad in ("CC BY-NC 4.0", "CC BY-NC-SA", "NonCommercial", "Unknown-Proprietary"):
        with pytest.raises(ValueError):
            assert_commercial_license(bad)


def test_guitarset_jams_parser_and_streaming_zip(tmp_path: Path) -> None:
    jams = {
        "annotations": [
            {
                "namespace": "beat_position",
                "data": [
                    {"time": 0.4, "value": {"position": 4, "num_beats": 4}},
                    {"time": 0.9, "value": {"position": 1, "num_beats": 4}},
                    {"time": 1.4, "value": {"position": 2, "num_beats": 4}},
                    {"time": 1.9, "value": {"position": 3, "num_beats": 4}},
                    {"time": 2.4, "value": {"position": 4, "num_beats": 4}},
                    {"time": 2.9, "value": {"position": 1, "num_beats": 4}},
                ],
            }
        ]
    }
    parsed = parse_guitarset_jams(jams)
    assert parsed["meter"] == 4
    assert np.allclose(parsed["downbeat_times"], [0.9, 2.9], atol=1e-5)
    assert abs(parsed["bpm_median"] - 120.0) < 0.5
    assert player_split("00_BN1") == "train"
    assert player_split("04_BN1") == "val"
    assert player_split("05_BN1") == "test"

    raw_dir = tmp_path / "zips"
    raw_dir.mkdir()
    with zipfile.ZipFile(raw_dir / "annotation.zip", "w") as za:
        za.writestr("04_test_track.jams", json.dumps(jams))
    with zipfile.ZipFile(raw_dir / "audio_mono-mic.zip", "w") as zw:
        zw.writestr("04_test_track_mic.wav", _make_wav_bytes(duration_s=3.5))

    cache_dir = tmp_path / "cache"
    entries = prepare_guitarset(
        output_dir=cache_dir,
        audio_cfg=AudioConfig(),
        download=False,
        raw_dir=raw_dir,
        cleanup_zips=True,
    )
    assert len(entries) == 1
    assert entries[0].split == "val"
    assert entries[0].license == "CC BY 4.0"
    assert not (raw_dir / "annotation.zip").exists()
    assert not (raw_dir / "audio_mono-mic.zip").exists()
    assert assert_disk_budget(cache_dir, limit_gb=15.0) < 0.01


def test_midi_parser_tempo_and_meter_change_and_groove_zip(tmp_path: Path) -> None:
    midi_bytes = _make_synthetic_midi()
    parsed = parse_midi_beats(midi_bytes)
    # 8 beats at 120 BPM (0.5 s each -> 0.0..3.5), then 6 beats at 150 BPM (0.4 s each -> 4.0..6.0).
    assert len(parsed["beat_times"]) == 14
    assert np.allclose(parsed["beat_times"][:3], [0.0, 0.5, 1.0], atol=1e-4)
    assert np.allclose(parsed["beat_times"][8:11], [4.0, 4.4, 4.8], atol=1e-4)
    assert np.allclose(parsed["downbeat_times"], [0.0, 2.0, 4.0, 5.2], atol=1e-4)

    raw_dir = tmp_path / "groove_zips"
    raw_dir.mkdir()
    with zipfile.ZipFile(raw_dir / "groove-v1.0.0.zip", "w") as zf:
        zf.writestr(
            "groove/info.csv",
            "id,split,midi_filename,audio_filename\n"
            "drummer1/session1/1_funk_120_beat_4-4,validation,drummer1/1.mid,drummer1/1.wav\n",
        )
        zf.writestr("groove/drummer1/1.mid", midi_bytes)
        zf.writestr("groove/drummer1/1.wav", _make_wav_bytes(duration_s=6.5))

    entries = prepare_groove(
        output_dir=tmp_path / "cache",
        audio_cfg=AudioConfig(),
        download=False,
        raw_dir=raw_dir,
        cleanup_zips=True,
    )
    assert len(entries) == 1
    assert entries[0].split == "val"
    assert entries[0].license == "CC BY 4.0"
    assert not (raw_dir / "groove-v1.0.0.zip").exists()


def test_dataset_augmentations_and_stem_hook(tmp_path: Path) -> None:
    npz_path = tmp_path / "track.npz"
    mel = np.random.randn(400, 128).astype(np.float32)
    mel_d = np.random.randn(400, 128).astype(np.float32)
    mel_h = np.random.randn(400, 128).astype(np.float32)
    beats = np.arange(0.5, 7.5, 0.5, dtype=np.float32)
    downbeats = beats[::4]
    beat_pos = np.array([(i % 4) + 1 for i in range(len(beats))], dtype=np.int32)

    save_track_cache(
        npz_path,
        mel=mel,
        beat_times=beats,
        downbeat_times=downbeats,
        beat_positions=beat_pos,
        meter=4,
        rms=np.ones(400, dtype=np.float32),
        mel_drums=mel_d,
        mel_harmonic=mel_h,
    )
    loaded = load_track_cache(npz_path)
    assert "mel_drums" in loaded and "mel_harmonic" in loaded

    entry = ManifestEntry(
        track_id="test:1",
        dataset="synthetic",
        license="CC0",
        split="train",
        cache_path=str(npz_path),
        duration_s=8.0,
        num_frames=400,
        meter=4,
        bpm_median=120.0,
    )
    ds = BeatTrackDataset(
        [entry],
        audio_cfg=AudioConfig(),
        model_cfg=ModelConfig(),
        crop_frames=300,
        augment=True,
        seed=7,
    )
    sample = ds[0]
    assert sample["mel"].shape == (300, 128)
    assert sample["beat_target"].shape == (300,)
    assert sample["downbeat_target"].shape == (300,)
    assert sample["valid_mask"].shape == (300,)
    assert sample["beat_target"].sum() > 0
