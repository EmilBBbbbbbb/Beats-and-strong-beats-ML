"""Centralized real-time flushing logging and per-epoch metrics persistence."""

from __future__ import annotations

import csv
import json
import logging
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import torch

LOG_FORMAT = "%(asctime)s | %(levelname)-5s | %(name)s | %(message)s"
LOG_DATEFMT = "%Y-%m-%d %H:%M:%S"

PREFERRED_METRIC_COLUMNS: tuple[str, ...] = (
    "epoch",
    "train_loss",
    "train_beat_loss",
    "train_downbeat_loss",
    "train_tempo_loss",
    "val_loss",
    "beat_f1",
    "downbeat_f1",
    "cmlt",
    "amlt",
    "intro_beat_f1",
    "missed_leading_beats",
    "first_beat_error_s",
    "octave_jump_rate",
    "has_octave_jump",
    "downbeat_phase_shift_rate",
    "phase_switches",
    "score",
    "lr",
    "elapsed_s",
    "vram_peak_gb",
)


class FlushingStreamHandler(logging.StreamHandler):
    """StreamHandler that flushes on every record for live Kaggle/Colab output."""

    def emit(self, record: logging.LogRecord) -> None:
        super().emit(record)
        self.flush()


class FlushingFileHandler(logging.FileHandler):
    """FileHandler that flushes on every record so logs survive early termination."""

    def emit(self, record: logging.LogRecord) -> None:
        super().emit(record)
        self.flush()


def close_logging(logger_name: str = "qildo_beats") -> None:
    """Remove and close all handlers attached to `logger_name`."""
    logger = logging.getLogger(logger_name)
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        try:
            handler.flush()
        except Exception:
            pass
        try:
            handler.close()
        except Exception:
            pass


def setup_logging(
    log_file: str | Path | None = None,
    level: int = logging.INFO,
    stream: Any = sys.stdout,
    logger_name: str = "qildo_beats",
) -> logging.Logger:
    """Configure real-time stream and optional file logging for `logger_name`."""
    close_logging(logger_name)
    logger = logging.getLogger(logger_name)
    logger.setLevel(level)
    logger.propagate = False

    formatter = logging.Formatter(fmt=LOG_FORMAT, datefmt=LOG_DATEFMT)

    if stream is not None:
        stream_handler = FlushingStreamHandler(stream)
        stream_handler.setLevel(level)
        stream_handler.setFormatter(formatter)
        logger.addHandler(stream_handler)

    if log_file is not None:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = FlushingFileHandler(str(log_path), mode="a", encoding="utf-8")
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def format_duration(seconds: float) -> str:
    """Format elapsed seconds into a compact human-readable duration string."""
    secs = max(0.0, float(seconds))
    if secs < 60.0:
        return f"{secs:.1f}s"
    total_s = int(round(secs))
    mins, rem_s = divmod(total_s, 60)
    if mins < 60:
        return f"{mins}m{rem_s:02d}s"
    hours, rem_m = divmod(mins, 60)
    return f"{hours}h{rem_m:02d}m{rem_s:02d}s"


def _get_git_commit() -> str | None:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        if proc.returncode == 0:
            commit = proc.stdout.strip()
            return commit or None
    except Exception:
        pass
    return None


def log_environment(logger: logging.Logger, work_dir: str | Path | None = None) -> None:
    """Log runtime environment, GPU availability, disk budget, and git revision."""
    py_ver = sys.version.split()[0]
    torch_ver = torch.__version__
    cuda_ok = torch.cuda.is_available()
    if cuda_ok:
        props = torch.cuda.get_device_properties(0)
        vram_gb = float(props.total_memory) / (1024.0**3)
        gpu_info = f"CUDA ({props.name}, {vram_gb:.2f} GB VRAM)"
    else:
        gpu_info = "CPU only"

    cwd = Path.cwd()
    disk_target = Path(work_dir) if work_dir is not None else cwd
    if not disk_target.exists():
        disk_target = disk_target.parent if disk_target.parent.exists() else cwd
    usage = shutil.disk_usage(disk_target)
    free_gb = float(usage.free) / 1e9
    total_gb = float(usage.total) / 1e9
    commit = _get_git_commit() or "unknown"

    logger.info(
        "Env: python=%s | torch=%s | device=%s | cpus=%s | git=%s | cwd=%s | disk_free=%.2f/%.2f GB",
        py_ver,
        torch_ver,
        gpu_info,
        os.cpu_count(),
        commit,
        cwd,
        free_gb,
        total_gb,
    )


def append_metrics_jsonl(path: str | Path, record: dict[str, Any]) -> None:
    """Append a single JSON metrics record as a line and flush immediately."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
        f.flush()


def write_metrics_csv(path: str | Path, history: list[dict[str, Any]]) -> None:
    """Write full epoch metrics history to CSV with consistent ordered columns."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not history:
        out_path.write_text("", encoding="utf-8")
        return

    all_keys: set[str] = set()
    for row in history:
        all_keys.update(row.keys())

    fieldnames = [col for col in PREFERRED_METRIC_COLUMNS if col in all_keys]
    extra_cols = sorted(k for k in all_keys if k not in fieldnames)
    fieldnames.extend(extra_cols)

    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in history:
            writer.writerow(row)
        f.flush()
