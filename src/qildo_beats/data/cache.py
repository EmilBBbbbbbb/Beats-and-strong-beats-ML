"""Disk-budgeted float16 spectrogram caching, manifest I/O, and license guardrails."""

from __future__ import annotations

import json
import logging
import time
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, TypeVar

import numpy as np

from qildo_beats.logging_utils import format_duration

logger = logging.getLogger("qildo_beats.data.cache")
T = TypeVar("T")

ALLOWED_LICENSES: frozenset[str] = frozenset(
    {
        "CC BY 4.0",
        "CC BY 3.0",
        "CC BY",
        "CC0",
        "CC0 1.0",
        "MIT",
        "Apache 2.0",
    }
)


def assert_commercial_license(license_str: str) -> None:
    """Enforce project rule #2: only permissive commercial-compatible licenses allowed."""
    norm = license_str.strip()
    upper = norm.upper()
    if "NC" in upper.replace("(", " ").replace(")", " ").replace("-", " ").split() or "NONCOMMERCIAL" in upper:
        raise ValueError(f"NonCommercial license forbidden by AGENTS.md: {license_str!r}")
    if norm not in ALLOWED_LICENSES:
        raise ValueError(
            f"Unverified/disallowed dataset license {license_str!r}. "
            f"Allowed: {sorted(ALLOWED_LICENSES)}"
        )


@dataclass
class ManifestEntry:
    """Metadata for a single cached track in float16 .npz format."""

    track_id: str
    dataset: str
    license: str
    split: str
    cache_path: str
    duration_s: float
    num_frames: int
    meter: int
    bpm_median: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ManifestEntry:
        return cls(**data)


def write_manifest(entries: list[ManifestEntry], path: str | Path) -> Path:
    """Write dataset manifest JSON after validating every entry's license."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    for entry in entries:
        assert_commercial_license(entry.license)
    payload = [entry.to_dict() for entry in entries]
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out_path


def read_manifest(path: str | Path) -> list[ManifestEntry]:
    """Read dataset manifest JSON and re-verify commercial licenses."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    entries = [ManifestEntry.from_dict(item) for item in raw]
    for entry in entries:
        assert_commercial_license(entry.license)
    return entries


def save_track_cache(
    path: str | Path,
    mel: np.ndarray,
    beat_times: np.ndarray,
    downbeat_times: np.ndarray,
    beat_positions: np.ndarray,
    meter: int,
    rms: np.ndarray | None = None,
    mel_drums: np.ndarray | None = None,
    mel_harmonic: np.ndarray | None = None,
) -> Path:
    """Save track spectrogram (float16) and aligned annotations into compressed .npz."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    payload: dict[str, np.ndarray] = {
        "mel": np.asarray(mel, dtype=np.float16),
        "beat_times": np.asarray(beat_times, dtype=np.float32),
        "downbeat_times": np.asarray(downbeat_times, dtype=np.float32),
        "beat_positions": np.asarray(beat_positions, dtype=np.int16),
        "meter": np.asarray([int(meter)], dtype=np.int16),
    }
    if rms is not None:
        payload["rms"] = np.asarray(rms, dtype=np.float16)
    if mel_drums is not None:
        payload["mel_drums"] = np.asarray(mel_drums, dtype=np.float16)
    if mel_harmonic is not None:
        payload["mel_harmonic"] = np.asarray(mel_harmonic, dtype=np.float16)

    np.savez_compressed(out_path, **payload)
    return out_path


def load_track_cache(path: str | Path) -> dict[str, Any]:
    """Load cached .npz track into float32/int32 arrays ready for training/eval."""
    with np.load(path, allow_pickle=False) as data:
        out: dict[str, Any] = {
            "mel": data["mel"].astype(np.float32),
            "beat_times": data["beat_times"].astype(np.float32),
            "downbeat_times": data["downbeat_times"].astype(np.float32),
            "beat_positions": data["beat_positions"].astype(np.int32),
            "meter": int(data["meter"][0]),
        }
        if "rms" in data:
            out["rms"] = data["rms"].astype(np.float32)
        if "mel_drums" in data:
            out["mel_drums"] = data["mel_drums"].astype(np.float32)
        if "mel_harmonic" in data:
            out["mel_harmonic"] = data["mel_harmonic"].astype(np.float32)
    return out


def get_dir_size_gb(path: str | Path) -> float:
    """Compute total directory size in decimal gigabytes (1e9 bytes)."""
    root = Path(path)
    if not root.exists():
        return 0.0
    total = 0
    for item in root.rglob("*"):
        if item.is_file():
            total += item.stat().st_size
    return float(total) / 1e9


def assert_disk_budget(path: str | Path, limit_gb: float = 15.0) -> float:
    """Raise RuntimeError if directory size exceeds the Kaggle/Colab disk budget."""
    used = get_dir_size_gb(path)
    if used > limit_gb:
        raise RuntimeError(
            f"Disk budget exceeded in {path}: {used:.2f} GB > {limit_gb:.2f} GB limit."
        )
    return used


def select_stratified(
    items: Sequence[T],
    split_fn: Callable[[T], str],
    max_tracks: int,
) -> list[T]:
    """Select up to `max_tracks` items proportionally across splits, keeping all active splits."""
    if max_tracks <= 0:
        return []
    if max_tracks >= len(items):
        return list(items)

    grouped: dict[str, list[T]] = {}
    for item in items:
        split = split_fn(item)
        grouped.setdefault(split, []).append(item)

    ordered_splits = [s for s in ("train", "val", "test") if s in grouped]
    ordered_splits.extend(s for s in grouped if s not in ("train", "val", "test"))
    active_splits = [s for s in ordered_splits if grouped[s]]
    total_items = len(items)

    counts: dict[str, int] = {
        s: int(round(max_tracks * (len(grouped[s]) / float(total_items))))
        for s in active_splits
    }
    if max_tracks >= len(active_splits):
        for s in active_splits:
            if counts[s] == 0:
                counts[s] = 1

    for s in active_splits:
        counts[s] = min(counts[s], len(grouped[s]))

    diff = max_tracks - sum(counts.values())
    if diff > 0:
        for s in sorted(active_splits, key=lambda k: len(grouped[k]) - counts[k], reverse=True):
            avail = len(grouped[s]) - counts[s]
            if avail <= 0:
                continue
            add = min(diff, avail)
            counts[s] += add
            diff -= add
            if diff == 0:
                break
    elif diff < 0:
        min_floor = 1 if max_tracks >= len(active_splits) else 0
        for s in sorted(active_splits, key=lambda k: counts[k], reverse=True):
            reducible = counts[s] - min_floor
            if reducible <= 0:
                continue
            sub = min(-diff, reducible)
            counts[s] -= sub
            diff += sub
            if diff == 0:
                break

    selected: list[T] = []
    for s in active_splits:
        selected.extend(grouped[s][: counts[s]])
    return selected


def download_file(url: str, dest_path: str | Path, timeout: int = 120) -> Path:
    """Stream-download a file to disk without loading the whole archive into memory."""
    dest = Path(dest_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "qildo-beats/0.1"})
    t0 = time.perf_counter()
    downloaded = 0
    next_pct = 10
    next_bytes_log = 50 * 1024 * 1024
    last_log_t = t0

    with urllib.request.urlopen(req, timeout=timeout) as resp, open(tmp_path, "wb") as f:
        cl_header = resp.headers.get("Content-Length") if resp.headers else None
        total_bytes = int(cl_header) if cl_header and cl_header.isdigit() else 0
        if total_bytes > 0:
            logger.info("Downloading %s -> %s (%.1f MB)", url, dest.name, total_bytes / 1e6)
        else:
            logger.info("Downloading %s -> %s", url, dest.name)

        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            f.write(chunk)
            downloaded += len(chunk)
            now = time.perf_counter()
            elapsed = max(1e-6, now - t0)
            speed_mb_s = (downloaded / 1e6) / elapsed

            if total_bytes > 0:
                pct = int((downloaded * 100) / total_bytes)
                if pct >= next_pct and next_pct < 100:
                    logger.info(
                        "Download %s: %d%% (%.1f/%.1f MB, %.1f MB/s)",
                        dest.name,
                        pct,
                        downloaded / 1e6,
                        total_bytes / 1e6,
                        speed_mb_s,
                    )
                    while next_pct <= pct:
                        next_pct += 10
                    last_log_t = now
            elif downloaded >= next_bytes_log or (now - last_log_t) >= 10.0:
                logger.info(
                    "Download %s: %.1f MB (%.1f MB/s)",
                    dest.name,
                    downloaded / 1e6,
                    speed_mb_s,
                )
                next_bytes_log = downloaded + 50 * 1024 * 1024
                last_log_t = now

    total_elapsed = max(1e-6, time.perf_counter() - t0)
    logger.info(
        "Downloaded %s (%.1f MB) in %s (%.1f MB/s)",
        dest.name,
        downloaded / 1e6,
        format_duration(total_elapsed),
        (downloaded / 1e6) / total_elapsed,
    )
    tmp_path.replace(dest)
    return dest
