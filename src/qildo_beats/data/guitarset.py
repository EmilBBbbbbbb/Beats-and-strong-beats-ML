"""GuitarSet (CC BY 4.0) pure-Python JAMS parser and streaming ZIP cache builder."""

from __future__ import annotations

import json
import logging
import time
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import torch

from qildo_beats.audio import LogMelExtractor, compute_rms_envelope, load_audio_mono
from qildo_beats.config import AudioConfig
from qildo_beats.data.cache import (
    ManifestEntry,
    assert_commercial_license,
    assert_disk_budget,
    download_file,
    get_dir_size_gb,
    save_track_cache,
    select_stratified,
)
from qildo_beats.logging_utils import format_duration

logger = logging.getLogger("qildo_beats.data.guitarset")

GUITARSET_LICENSE = "CC BY 4.0"
GUITARSET_ANNOTATION_URL = "https://zenodo.org/records/3371780/files/annotation.zip?download=1"
GUITARSET_AUDIO_MIC_URL = "https://zenodo.org/records/3371780/files/audio_mono-mic.zip?download=1"


def player_split(track_id: str) -> str:
    """Deterministic player-disjoint split: players 00-03 train, 04 val, 05 test."""
    prefix = track_id.split("_", 1)[0]
    if prefix == "04":
        return "val"
    if prefix == "05":
        return "test"
    return "train"


def _extract_beat_position(obs_value: Any) -> tuple[int, int | None]:
    """Handle JAMS beat_position value formats across GuitarSet/JAMS revisions."""
    if isinstance(obs_value, dict):
        pos = obs_value.get("position", obs_value.get("beat_position", obs_value.get("beat", 1)))
        meter = obs_value.get("num_beats", obs_value.get("meter"))
        return int(pos), (int(meter) if meter is not None else None)
    if isinstance(obs_value, (int, float)):
        return int(obs_value), None
    if isinstance(obs_value, str) and obs_value.strip().isdigit():
        return int(obs_value.strip()), None
    return 1, None


def parse_guitarset_jams(jams_source: dict[str, Any] | str | Path) -> dict[str, Any]:
    """Parse beat times, downbeat times, beat positions, and meter from a JAMS file/dict."""
    if isinstance(jams_source, (str, Path)):
        raw = json.loads(Path(jams_source).read_text(encoding="utf-8"))
    else:
        raw = jams_source

    annotations = raw.get("annotations", [])
    beat_ann = None
    for ann in annotations:
        if ann.get("namespace") == "beat_position":
            beat_ann = ann
            break

    if beat_ann is None:
        raise ValueError("No 'beat_position' annotation namespace found in JAMS.")

    obs_list = sorted(beat_ann.get("data", []), key=lambda x: float(x["time"]))
    beat_times: list[float] = []
    beat_positions: list[int] = []
    meters_seen: list[int] = []

    for obs in obs_list:
        t = float(obs["time"])
        pos, m = _extract_beat_position(obs.get("value"))
        beat_times.append(t)
        beat_positions.append(max(1, pos))
        if m is not None and m >= 2:
            meters_seen.append(m)

    beat_times_arr = np.asarray(beat_times, dtype=np.float32)
    beat_pos_arr = np.asarray(beat_positions, dtype=np.int32)
    downbeat_times_arr = beat_times_arr[beat_pos_arr == 1]

    if meters_seen:
        vals, counts = np.unique(meters_seen, return_counts=True)
        meter = int(vals[np.argmax(counts)])
    elif beat_pos_arr.size > 0:
        meter = int(np.max(beat_pos_arr))
    else:
        meter = 4

    if beat_times_arr.size >= 2:
        ibis = np.diff(beat_times_arr)
        ibis = ibis[ibis > 1e-3]
        bpm_median = float(60.0 / np.median(ibis)) if ibis.size > 0 else 120.0
    else:
        bpm_median = 120.0

    return {
        "beat_times": beat_times_arr,
        "downbeat_times": downbeat_times_arr,
        "beat_positions": beat_pos_arr,
        "meter": meter,
        "bpm_median": bpm_median,
    }


def _match_track_id(name: str) -> str:
    """Normalize JAMS or GuitarSet mic WAV filename into common track_id."""
    stem = Path(name).stem
    for suffix in ("_mic", "_mix", "_hex_cln", "_hex"):
        if stem.endswith(suffix):
            return stem[: -len(suffix)]
    return stem


def prepare_guitarset(
    output_dir: str | Path,
    audio_cfg: AudioConfig | None = None,
    download: bool = True,
    raw_dir: str | Path | None = None,
    cleanup_zips: bool = True,
    max_disk_gb: float = 15.0,
    max_tracks: int | None = None,
) -> list[ManifestEntry]:
    """Stream-process GuitarSet (CC BY 4.0) from ZIPs into float16 50 fps .npz cache."""
    assert_commercial_license(GUITARSET_LICENSE)
    cfg = audio_cfg or AudioConfig()
    out_root = Path(output_dir)
    cache_dir = out_root / "guitarset"
    cache_dir.mkdir(parents=True, exist_ok=True)
    zip_dir = Path(raw_dir) if raw_dir is not None else out_root / "_tmp_zips"
    zip_dir.mkdir(parents=True, exist_ok=True)

    ann_zip_path = zip_dir / "annotation.zip"
    wav_zip_path = zip_dir / "audio_mono-mic.zip"

    if download:
        if not ann_zip_path.exists():
            download_file(GUITARSET_ANNOTATION_URL, ann_zip_path)
        if not wav_zip_path.exists():
            download_file(GUITARSET_AUDIO_MIC_URL, wav_zip_path)

    if not ann_zip_path.exists() or not wav_zip_path.exists():
        raise FileNotFoundError(
            f"Missing GuitarSet archives: {ann_zip_path} and/or {wav_zip_path}"
        )

    assert_disk_budget(out_root, limit_gb=max_disk_gb)

    extractor = LogMelExtractor(cfg)
    extractor.eval()

    entries: list[ManifestEntry] = []
    with zipfile.ZipFile(ann_zip_path, "r") as z_ann, zipfile.ZipFile(wav_zip_path, "r") as z_wav:
        jams_map = {
            _match_track_id(n): n
            for n in z_ann.namelist()
            if n.lower().endswith(".jams") and not Path(n).name.startswith(".")
        }
        wav_map = {
            _match_track_id(n): n
            for n in z_wav.namelist()
            if n.lower().endswith(".wav") and not Path(n).name.startswith(".")
        }

        common_ids = sorted(set(jams_map.keys()) & set(wav_map.keys()))
        total_matched = len(common_ids)
        if max_tracks is not None:
            common_ids = select_stratified(common_ids, player_split, max_tracks)

        total = len(common_ids)
        logger.info(
            "Preparing GuitarSet (%s): selected %d/%d tracks -> %s",
            GUITARSET_LICENSE,
            total,
            total_matched,
            cache_dir,
        )
        t_start = time.perf_counter()
        log_step = max(1, min(25, (total // 10) or 1))

        for idx, track_id in enumerate(common_ids, start=1):
            jams_bytes = z_ann.read(jams_map[track_id])
            jams_dict = json.loads(jams_bytes.decode("utf-8"))
            parsed = parse_guitarset_jams(jams_dict)

            wav_bytes = z_wav.read(wav_map[track_id])
            mono, sr = load_audio_mono(wav_bytes, target_sr=cfg.sr)
            if mono.size == 0:
                logger.warning("Skipping GuitarSet track %s: empty audio", track_id)
                continue

            with torch.inference_mode():
                mel = extractor(torch.from_numpy(mono)).cpu().numpy()
            rms = compute_rms_envelope(mono, hop_length=cfg.hop_length, frame_length=cfg.n_fft)

            npz_path = cache_dir / f"{track_id}.npz"
            save_track_cache(
                npz_path,
                mel=mel,
                beat_times=parsed["beat_times"],
                downbeat_times=parsed["downbeat_times"],
                beat_positions=parsed["beat_positions"],
                meter=parsed["meter"],
                rms=rms,
            )

            duration_s = float(mono.shape[0]) / float(sr)
            entries.append(
                ManifestEntry(
                    track_id=f"guitarset:{track_id}",
                    dataset="guitarset",
                    license=GUITARSET_LICENSE,
                    split=player_split(track_id),
                    cache_path=str(npz_path),
                    duration_s=duration_s,
                    num_frames=int(mel.shape[0]),
                    meter=int(parsed["meter"]),
                    bpm_median=float(parsed["bpm_median"]),
                )
            )

            if idx % log_step == 0 or idx == total:
                elapsed = max(1e-6, time.perf_counter() - t_start)
                rate = idx / elapsed
                eta = (total - idx) / rate if rate > 0 else 0.0
                used_gb = get_dir_size_gb(out_root)
                logger.info(
                    "GuitarSet %d/%d (%.0f%%) | elapsed=%s | rate=%.2f tr/s | ETA=%s | disk=%.3f GB",
                    idx,
                    total,
                    100.0 * idx / max(1, total),
                    format_duration(elapsed),
                    rate,
                    format_duration(eta),
                    used_gb,
                )

    if cleanup_zips:
        if ann_zip_path.exists():
            ann_zip_path.unlink()
        if wav_zip_path.exists():
            wav_zip_path.unlink()
        try:
            zip_dir.rmdir()
        except OSError:
            pass
        logger.info("Cleaned up temporary GuitarSet ZIP archives")

    used_gb = assert_disk_budget(out_root, limit_gb=max_disk_gb)
    splits = {s: sum(1 for e in entries if e.split == s) for s in ("train", "val", "test")}
    logger.info(
        "GuitarSet ready: %d tracks (train=%d, val=%d, test=%d) | disk=%.3f GB",
        len(entries),
        splits["train"],
        splits["val"],
        splits["test"],
        used_gb,
    )
    return entries
