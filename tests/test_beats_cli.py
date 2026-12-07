"""End-to-end smoke test: train -> resume -> evaluate -> beats.py offline CLI."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.io import wavfile

from qildo_beats.audio import LogMelExtractor, compute_rms_envelope
from qildo_beats.config import AudioConfig, DBNConfig, ModelConfig, TrainConfig
from qildo_beats.data.cache import ManifestEntry, save_track_cache, write_manifest
from qildo_beats.train import train_baseline


def _write_synthetic_song(wav_path: Path, duration_s: float = 10.0, sr: int = 44100) -> np.ndarray:
    t = np.arange(int(duration_s * sr), dtype=np.float32) / sr
    beat_times = np.arange(0.5, duration_s - 0.2, 0.5, dtype=np.float32)
    sig = 0.05 * np.sin(2.0 * np.pi * 220.0 * t)
    for idx, bt in enumerate(beat_times):
        env = np.exp(-np.maximum(0.0, t - bt) * 30.0) * (t >= bt)
        freq = 110.0 if (idx % 4 == 0) else 330.0
        sig += 0.35 * env * np.sin(2.0 * np.pi * freq * t)
    stereo = np.stack([sig, sig], axis=-1)
    pcm16 = np.clip(stereo * 32767.0, -32768, 32767).astype(np.int16)
    wavfile.write(wav_path, sr, pcm16)
    return beat_times


def test_end_to_end_train_resume_evaluate_and_beats_cli(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    audio_cfg = AudioConfig()
    extractor = LogMelExtractor(audio_cfg)

    entries: list[ManifestEntry] = []
    for split, count in (("train", 3), ("val", 1), ("test", 1)):
        for i in range(count):
            t_s = 10.0
            n_22k = int(t_s * audio_cfg.sr)
            t = np.arange(n_22k, dtype=np.float32) / audio_cfg.sr
            beat_times = np.arange(0.5, t_s - 0.2, 0.5, dtype=np.float32)
            wav = 0.25 * np.sin(2.0 * np.pi * 220.0 * t)
            mel = extractor(torch.from_numpy(wav)).numpy()
            rms = compute_rms_envelope(wav, hop_length=audio_cfg.hop_length, frame_length=audio_cfg.n_fft)
            beat_pos = np.array([(k % 4) + 1 for k in range(len(beat_times))], dtype=np.int32)
            downbeats = beat_times[beat_pos == 1]

            npz_path = tmp_path / "cache" / f"{split}_{i}.npz"
            save_track_cache(
                npz_path,
                mel=mel,
                beat_times=beat_times,
                downbeat_times=downbeats,
                beat_positions=beat_pos,
                meter=4,
                rms=rms,
            )
            entries.append(
                ManifestEntry(
                    track_id=f"synth:{split}_{i}",
                    dataset="synthetic",
                    license="CC0",
                    split=split,
                    cache_path=str(npz_path),
                    duration_s=t_s,
                    num_frames=int(mel.shape[0]),
                    meter=4,
                    bpm_median=120.0,
                )
            )

    manifest_path = write_manifest(entries, tmp_path / "cache" / "manifest.json")
    ckpt_dir = tmp_path / "ckpts"
    weights_path = tmp_path / "weights" / "tcn_test.pt"

    # Train 1 epoch, then resume to epoch 2 using small TCN for fast CI execution.
    small_model_cfg = ModelConfig(conv_channels=16, tcn_channels=32, tcn_layers=4)
    cfg1 = TrainConfig(
        crop_frames=400,
        batch_size=2,
        epochs=1,
        num_workers=0,
        val_decode_every=1,
        model=small_model_cfg,
        dbn=DBNConfig(),
    )
    res1 = train_baseline(manifest_path, ckpt_dir, weights_path, cfg=cfg1, resume=False, device="cpu")
    assert len(res1["history"]) == 1
    assert weights_path.exists()

    cfg2 = TrainConfig(
        crop_frames=400,
        batch_size=2,
        epochs=2,
        num_workers=0,
        val_decode_every=1,
        model=small_model_cfg,
        dbn=DBNConfig(),
    )
    res2 = train_baseline(manifest_path, ckpt_dir, weights_path, cfg=cfg2, resume=True, device="cpu")
    assert len(res2["history"]) == 2

    # Run scripts/evaluate.py on test split.
    eval_proc = subprocess.run(
        [
            sys.executable,
            str(repo_root / "scripts" / "evaluate.py"),
            "--manifest",
            str(manifest_path),
            "--weights",
            str(weights_path),
            "--split",
            "test",
            "--device",
            "cpu",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert eval_proc.returncode == 0, eval_proc.stderr
    eval_json = json.loads(eval_proc.stdout)
    assert eval_json["num_tracks"] == 1

    # Run exact Qildo offline CLI: python beats.py song.wav out.json --weights ...
    song_wav = tmp_path / "song.wav"
    out_json = tmp_path / "out.json"
    _write_synthetic_song(song_wav, duration_s=10.0, sr=44100)

    cli_proc = subprocess.run(
        [
            sys.executable,
            str(repo_root / "beats.py"),
            str(song_wav),
            str(out_json),
            "--weights",
            str(weights_path),
            "--device",
            "cpu",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert cli_proc.returncode == 0, cli_proc.stderr
    assert cli_proc.stdout.strip() == ""
    assert out_json.exists()

    events = json.loads(out_json.read_text(encoding="utf-8"))
    assert isinstance(events, list)
    assert len(events) > 0
    prev_t = -1.0
    for ev in events:
        assert set(ev.keys()) == {"time", "beat"}
        assert isinstance(ev["time"], float)
        assert isinstance(ev["beat"], int) and ev["beat"] >= 1
        assert ev["time"] > prev_t
        prev_t = ev["time"]
