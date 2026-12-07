"""Groove MIDI Dataset v1.0.0 (CC BY 4.0) pure-Python SMF MIDI parser & cache builder."""

from __future__ import annotations

import csv
import io
import logging
import struct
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

logger = logging.getLogger("qildo_beats.data.groove")

GROOVE_LICENSE = "CC BY 4.0"
GROOVE_ZIP_URL = "https://storage.googleapis.com/magentadata/datasets/groove/groove-v1.0.0.zip"


def _read_vlq(buf: bytes, pos: int) -> tuple[int, int]:
    """Read a MIDI variable-length quantity starting at `pos`."""
    value = 0
    while True:
        b = buf[pos]
        pos += 1
        value = (value << 7) | (b & 0x7F)
        if (b & 0x80) == 0:
            break
    return value, pos


def parse_midi_beats(midi_bytes: bytes, duration_s: float | None = None) -> dict[str, Any]:
    """Parse tempo-map and time-signature meta-events from SMF bytes into beat grid."""
    if len(midi_bytes) < 14 or midi_bytes[:4] != b"MThd":
        raise ValueError("Invalid Standard MIDI File header.")

    hdr_len = struct.unpack(">I", midi_bytes[4:8])[0]
    _fmt, n_tracks, division = struct.unpack(">HHH", midi_bytes[8:14])
    if division & 0x8000:
        raise ValueError("SMPTE timecode MIDI division is not supported.")
    ppqn = int(division)

    pos = 8 + hdr_len
    tempo_events: list[tuple[int, int]] = [(0, 500_000)]  # default 120 BPM
    ts_events: list[tuple[int, int, int]] = [(0, 4, 4)]  # (tick, numerator, denominator)
    max_tick = 0

    for _ in range(n_tracks):
        if pos + 8 > len(midi_bytes) or midi_bytes[pos : pos + 4] != b"MTrk":
            break
        trk_len = struct.unpack(">I", midi_bytes[pos + 4 : pos + 8])[0]
        trk_end = min(len(midi_bytes), pos + 8 + trk_len)
        pos += 8

        tick = 0
        running_status = 0
        while pos < trk_end:
            delta, pos = _read_vlq(midi_bytes, pos)
            tick += delta
            if pos >= trk_end:
                break
            status = midi_bytes[pos]
            if status < 0x80:
                status = running_status
            else:
                pos += 1
                if status < 0xF0:
                    running_status = status

            if status == 0xFF:
                if pos >= trk_end:
                    break
                meta_type = midi_bytes[pos]
                pos += 1
                length, pos = _read_vlq(midi_bytes, pos)
                data = midi_bytes[pos : pos + length]
                pos += length
                if meta_type == 0x51 and len(data) == 3:
                    us_per_quarter = (data[0] << 16) | (data[1] << 8) | data[2]
                    tempo_events.append((tick, max(1, us_per_quarter)))
                elif meta_type == 0x58 and len(data) >= 2:
                    nn = int(data[0])
                    dd = 2 ** int(data[1])
                    ts_events.append((tick, max(1, nn), max(1, dd)))
                elif meta_type == 0x2F:
                    break
            elif status in (0xF0, 0xF7):
                length, pos = _read_vlq(midi_bytes, pos)
                pos += length
            elif status in (0xC0, 0xD0) or (0xC0 <= (status & 0xF0) <= 0xDF):
                pos += 1
            else:
                pos += 2

        if tick > max_tick:
            max_tick = tick
        pos = trk_end

    # Deduplicate same-tick tempo and time-signature events, keeping latest.
    tempo_map: dict[int, int] = {}
    for t_tick, us in tempo_events:
        tempo_map[t_tick] = us
    sorted_tempos = sorted(tempo_map.items())

    ts_map: dict[int, tuple[int, int]] = {}
    for t_tick, nn, dd in ts_events:
        ts_map[t_tick] = (nn, dd)
    sorted_ts = sorted(ts_map.items())

    def ticks_to_seconds(target_tick: float) -> float:
        elapsed_s = 0.0
        prev_tick = 0
        prev_us = sorted_tempos[0][1]
        for t_tick, us in sorted_tempos[1:]:
            if target_tick <= t_tick:
                break
            elapsed_s += ((t_tick - prev_tick) / ppqn) * (prev_us / 1_000_000.0)
            prev_tick = t_tick
            prev_us = us
        elapsed_s += ((target_tick - prev_tick) / ppqn) * (prev_us / 1_000_000.0)
        return elapsed_s

    def seconds_to_ticks(target_s: float) -> float:
        elapsed_s = 0.0
        prev_tick = 0
        prev_us = sorted_tempos[0][1]
        for t_tick, us in sorted_tempos[1:]:
            seg_s = ((t_tick - prev_tick) / ppqn) * (prev_us / 1_000_000.0)
            if elapsed_s + seg_s >= target_s:
                rem_s = target_s - elapsed_s
                return prev_tick + (rem_s / (prev_us / 1_000_000.0)) * ppqn
            elapsed_s += seg_s
            prev_tick = t_tick
            prev_us = us
        rem_s = max(0.0, target_s - elapsed_s)
        return prev_tick + (rem_s / (prev_us / 1_000_000.0)) * ppqn

    end_tick = float(max_tick)
    if duration_s is not None and duration_s > 0.0:
        end_tick = max(end_tick, seconds_to_ticks(duration_s))

    beat_times: list[float] = []
    beat_positions: list[int] = []
    meters_seen: list[int] = []

    for idx, (seg_start, (nn, dd)) in enumerate(sorted_ts):
        seg_end = float(sorted_ts[idx + 1][0]) if idx + 1 < len(sorted_ts) else end_tick
        if seg_end <= seg_start:
            continue

        # Treat compound meters (6/8, 9/8, 12/8) as dotted-quarter beats (2, 3, 4 beats/bar).
        if dd == 8 and nn >= 6 and nn % 3 == 0:
            beats_per_bar = nn // 3
            beat_ticks = 1.5 * ppqn
        else:
            beats_per_bar = nn
            beat_ticks = (4.0 / dd) * ppqn

        meters_seen.append(beats_per_bar)
        cur_tick = float(seg_start)
        beat_in_bar = 0
        while cur_tick < seg_end - 1e-4:
            t_sec = ticks_to_seconds(cur_tick)
            if duration_s is None or t_sec <= duration_s + 1e-4:
                beat_times.append(t_sec)
                beat_positions.append(beat_in_bar + 1)
            beat_in_bar = (beat_in_bar + 1) % beats_per_bar
            cur_tick += beat_ticks

    beat_times_arr = np.asarray(beat_times, dtype=np.float32)
    beat_pos_arr = np.asarray(beat_positions, dtype=np.int32)
    downbeat_times_arr = beat_times_arr[beat_pos_arr == 1]

    if meters_seen:
        vals, counts = np.unique(meters_seen, return_counts=True)
        meter = int(vals[np.argmax(counts)])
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


def _normalize_split(raw_split: str) -> str:
    s = raw_split.strip().lower()
    if s in {"validation", "val"}:
        return "val"
    if s == "test":
        return "test"
    return "train"


def prepare_groove(
    output_dir: str | Path,
    audio_cfg: AudioConfig | None = None,
    download: bool = True,
    raw_dir: str | Path | None = None,
    cleanup_zips: bool = True,
    max_disk_gb: float = 15.0,
    max_tracks: int | None = None,
) -> list[ManifestEntry]:
    """Stream-process Groove MIDI v1.0.0 (CC BY 4.0) from ZIP into float16 .npz cache."""
    assert_commercial_license(GROOVE_LICENSE)
    cfg = audio_cfg or AudioConfig()
    out_root = Path(output_dir)
    cache_dir = out_root / "groove"
    cache_dir.mkdir(parents=True, exist_ok=True)
    zip_dir = Path(raw_dir) if raw_dir is not None else out_root / "_tmp_zips"
    zip_dir.mkdir(parents=True, exist_ok=True)

    zip_path = zip_dir / "groove-v1.0.0.zip"
    if download and not zip_path.exists():
        download_file(GROOVE_ZIP_URL, zip_path)

    if not zip_path.exists():
        raise FileNotFoundError(f"Missing Groove MIDI archive: {zip_path}")

    assert_disk_budget(out_root, limit_gb=max_disk_gb)

    extractor = LogMelExtractor(cfg)
    extractor.eval()

    entries: list[ManifestEntry] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        all_names = zf.namelist()
        info_candidates = [n for n in all_names if n.endswith("info.csv")]
        if not info_candidates:
            raise FileNotFoundError("info.csv not found inside groove archive.")

        info_name = info_candidates[0]
        prefix = info_name[: -len("info.csv")]
        name_set = set(all_names)

        csv_text = zf.read(info_name).decode("utf-8")
        reader = csv.DictReader(io.StringIO(csv_text))
        valid_rows: list[tuple[dict[str, str], str, str]] = []
        for row in reader:
            midi_rel = (row.get("midi_filename") or "").strip()
            audio_rel = (row.get("audio_filename") or "").strip()
            if not midi_rel or not audio_rel:
                continue
            midi_member = prefix + midi_rel if (prefix + midi_rel) in name_set else midi_rel
            audio_member = prefix + audio_rel if (prefix + audio_rel) in name_set else audio_rel
            if midi_member not in name_set or audio_member not in name_set:
                continue
            valid_rows.append((row, midi_member, audio_member))

        total_matched = len(valid_rows)
        if max_tracks is not None:
            valid_rows = select_stratified(
                valid_rows,
                lambda item: _normalize_split(item[0].get("split", "train")),
                max_tracks,
            )

        total = len(valid_rows)
        logger.info(
            "Preparing Groove MIDI (%s): selected %d/%d tracks -> %s",
            GROOVE_LICENSE,
            total,
            total_matched,
            cache_dir,
        )
        t_start = time.perf_counter()
        log_step = max(1, min(25, (total // 10) or 1))

        for idx, (row, midi_member, audio_member) in enumerate(valid_rows, start=1):
            midi_rel = (row.get("midi_filename") or "").strip()
            wav_bytes = zf.read(audio_member)
            mono, sr = load_audio_mono(wav_bytes, target_sr=cfg.sr)
            if mono.size == 0:
                logger.warning("Skipping Groove track %s: empty audio", row.get("id") or midi_rel)
                continue
            duration_s = float(mono.shape[0]) / float(sr)

            midi_bytes = zf.read(midi_member)
            parsed = parse_midi_beats(midi_bytes, duration_s=duration_s)
            if parsed["beat_times"].size == 0:
                logger.warning("Skipping Groove track %s: no MIDI beats parsed", row.get("id") or midi_rel)
                continue

            with torch.inference_mode():
                mel = extractor(torch.from_numpy(mono)).cpu().numpy()
            rms = compute_rms_envelope(mono, hop_length=cfg.hop_length, frame_length=cfg.n_fft)

            track_id = (row.get("id") or Path(midi_rel).stem).replace("/", "_")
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

            entries.append(
                ManifestEntry(
                    track_id=f"groove:{track_id}",
                    dataset="groove",
                    license=GROOVE_LICENSE,
                    split=_normalize_split(row.get("split", "train")),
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
                    "Groove %d/%d (%.0f%%) | elapsed=%s | rate=%.2f tr/s | ETA=%s | disk=%.3f GB",
                    idx,
                    total,
                    100.0 * idx / max(1, total),
                    format_duration(elapsed),
                    rate,
                    format_duration(eta),
                    used_gb,
                )

    if cleanup_zips and zip_path.exists():
        zip_path.unlink()
        try:
            zip_dir.rmdir()
        except OSError:
            pass
        logger.info("Cleaned up temporary Groove ZIP archive")

    used_gb = assert_disk_budget(out_root, limit_gb=max_disk_gb)
    splits = {s: sum(1 for e in entries if e.split == s) for s in ("train", "val", "test")}
    logger.info(
        "Groove ready: %d tracks (train=%d, val=%d, test=%d) | disk=%.3f GB",
        len(entries),
        splits["train"],
        splits["val"],
        splits["test"],
        used_gb,
    )
    return entries
