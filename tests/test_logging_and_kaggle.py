"""Tests for stratified subset selection, real-time/file logging, CSV metrics, and Kaggle notebooks."""

from __future__ import annotations

import csv
import io
import json
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import torch
from scipy.io import wavfile

from qildo_beats.audio import LogMelExtractor, compute_rms_envelope
from qildo_beats.config import AudioConfig
from qildo_beats.data.cache import ManifestEntry, save_track_cache, select_stratified, write_manifest
from qildo_beats.data.guitarset import player_split
from qildo_beats.logging_utils import close_logging, setup_logging, write_metrics_csv


def _make_wav_bytes(duration_s: float = 2.0, sr: int = 22050) -> bytes:
    t = np.arange(int(duration_s * sr), dtype=np.float32) / sr
    samples = np.clip(0.3 * np.sin(2 * np.pi * 220.0 * t) * 32767.0, -32768, 32767).astype(np.int16)
    buf = io.BytesIO()
    wavfile.write(buf, sr, samples)
    return buf.getvalue()


def test_select_stratified_preserves_all_splits() -> None:
    # 240 train (players 00-03), 60 val (player 04), 60 test (player 05) -> 360 total.
    ids = (
        [f"00_t{i}" for i in range(60)]
        + [f"01_t{i}" for i in range(60)]
        + [f"02_t{i}" for i in range(60)]
        + [f"03_t{i}" for i in range(60)]
        + [f"04_t{i}" for i in range(60)]
        + [f"05_t{i}" for i in range(60)]
    )
    selected = select_stratified(ids, player_split, max_tracks=30)
    assert len(selected) == 30
    splits = [player_split(tid) for tid in selected]
    assert splits.count("train") == 20
    assert splits.count("val") == 5
    assert splits.count("test") == 5

    # Small budget still keeps at least 1 per active split when max_tracks >= 3.
    tiny = select_stratified(ids, player_split, max_tracks=3)
    assert len(tiny) == 3
    assert {player_split(tid) for tid in tiny} == {"train", "val", "test"}


def test_setup_logging_and_metrics_csv(tmp_path: Path) -> None:
    log_path = tmp_path / "logs" / "test.log"
    stream = io.StringIO()
    try:
        logger = setup_logging(log_file=log_path, stream=stream, logger_name="qildo_beats_test")
        logger.info("hello %s", "world")
    finally:
        close_logging("qildo_beats_test")

    assert log_path.exists()
    text = log_path.read_text(encoding="utf-8")
    assert "hello world" in text
    assert "hello world" in stream.getvalue()

    csv_path = tmp_path / "logs" / "metrics.csv"
    history = [
        {"epoch": 1.0, "train_loss": 1.5, "val_loss": 1.4, "score": -1.4},
        {
            "epoch": 2.0,
            "train_loss": 1.1,
            "val_loss": 1.0,
            "beat_f1": 0.75,
            "downbeat_f1": 0.55,
            "score": 0.63,
        },
    ]
    write_metrics_csv(csv_path, history)
    with open(csv_path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2
    assert "beat_f1" in rows[0]
    assert rows[0]["beat_f1"] == ""
    assert rows[1]["beat_f1"] == "0.75"


def test_train_baseline_cli_save_dir_and_logs(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    audio_cfg = AudioConfig()
    extractor = LogMelExtractor(audio_cfg)

    entries: list[ManifestEntry] = []
    for split, count in (("train", 2), ("val", 1)):
        for i in range(count):
            t_s = 4.0
            t = np.arange(int(t_s * audio_cfg.sr), dtype=np.float32) / audio_cfg.sr
            wav = 0.25 * np.sin(2.0 * np.pi * 220.0 * t)
            mel = extractor(torch.from_numpy(wav)).numpy()
            rms = compute_rms_envelope(wav, hop_length=audio_cfg.hop_length, frame_length=audio_cfg.n_fft)
            beats = np.arange(0.5, 3.8, 0.5, dtype=np.float32)
            pos = np.array([(k % 4) + 1 for k in range(len(beats))], dtype=np.int32)
            npz_path = tmp_path / "cache" / f"{split}_{i}.npz"
            save_track_cache(
                npz_path,
                mel=mel,
                beat_times=beats,
                downbeat_times=beats[pos == 1],
                beat_positions=pos,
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
    save_dir = tmp_path / "out"

    proc = subprocess.run(
        [
            sys.executable,
            str(repo_root / "scripts" / "train_baseline.py"),
            "--manifest",
            str(manifest_path),
            "--save-dir",
            str(save_dir),
            "--epochs",
            "1",
            "--batch-size",
            "2",
            "--crop-frames",
            "150",
            "--num-workers",
            "0",
            "--log-every",
            "1",
            "--device",
            "cpu",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    assert (save_dir / "tcn_baseline.pt").exists()
    assert (save_dir / "checkpoints" / "last_checkpoint.pt").exists()
    train_log = save_dir / "logs" / "train.log"
    metrics_csv = save_dir / "logs" / "metrics.csv"
    metrics_jsonl = save_dir / "logs" / "metrics.jsonl"
    assert train_log.exists() and train_log.stat().st_size > 0
    assert metrics_csv.exists() and metrics_csv.stat().st_size > 0
    assert metrics_jsonl.exists() and metrics_jsonl.stat().st_size > 0
    assert "Epoch 01/01" in train_log.read_text(encoding="utf-8")


def test_prepare_data_cli_subset_and_log_file(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    jams = {
        "annotations": [
            {
                "namespace": "beat_position",
                "data": [
                    {"time": 0.5, "value": {"position": 1, "num_beats": 4}},
                    {"time": 1.0, "value": {"position": 2, "num_beats": 4}},
                    {"time": 1.5, "value": {"position": 3, "num_beats": 4}},
                    {"time": 2.0, "value": {"position": 4, "num_beats": 4}},
                ],
            }
        ]
    }
    wav_bytes = _make_wav_bytes(duration_s=2.5)
    with zipfile.ZipFile(raw_dir / "annotation.zip", "w") as za, zipfile.ZipFile(
        raw_dir / "audio_mono-mic.zip", "w"
    ) as zw:
        for player in ("00", "04", "05"):
            za.writestr(f"{player}_track.jams", json.dumps(jams))
            zw.writestr(f"{player}_track_mic.wav", wav_bytes)

    out_dir = tmp_path / "cache"
    log_file = tmp_path / "logs" / "prepare.log"
    proc = subprocess.run(
        [
            sys.executable,
            str(repo_root / "scripts" / "prepare_data.py"),
            "--datasets",
            "guitarset",
            "--subset",
            "--no-download",
            "--raw-dir",
            str(raw_dir),
            "--keep-zips",
            "--output-dir",
            str(out_dir),
            "--log-file",
            str(log_file),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    assert log_file.exists()
    assert "GuitarSet ready:" in log_file.read_text(encoding="utf-8")
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert {item["split"] for item in manifest} == {"train", "val", "test"}


def test_kaggle_notebooks_valid_and_clean() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    for nb_rel in ("run_kaggle.ipynb", "notebooks/kaggle_train_vertical_slice.ipynb"):
        nb_path = repo_root / nb_rel
        assert nb_path.exists(), f"Missing {nb_rel}"
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        assert nb["nbformat"] == 4
        all_source = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
        assert "https://github.com/EmilBBbbbbbb/Beats-and-strong-beats-ML.git" in all_source
        assert "GITHUB_TOKEN" in all_source
        assert "http.extraheader" in all_source
        assert "--log-file" in all_source
        assert "scripts/prepare_data.py" in all_source
        assert "scripts/train_baseline.py" in all_source
        for cell in nb["cells"]:
            if cell["cell_type"] == "code":
                assert cell.get("outputs", []) == []
                assert cell.get("execution_count") is None
