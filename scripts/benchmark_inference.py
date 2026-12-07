"""Benchmark offline beats.py / BeatTracker on a 4-minute 44.1 kHz stereo WAV."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
import tracemalloc
from pathlib import Path

import numpy as np
import torch
from scipy.io import wavfile

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from qildo_beats.config import TrainConfig  # noqa: E402
from qildo_beats.inference import BeatTracker  # noqa: E402
from qildo_beats.logging_utils import log_environment, setup_logging  # noqa: E402
from qildo_beats.models.tcn import TCNBeatNet  # noqa: E402
from qildo_beats.train import save_exported_weights  # noqa: E402


def generate_test_song_wav(path: Path, duration_s: float = 240.0, sr: int = 44100, stereo: bool = True) -> None:
    """Synthesize a 44.1 kHz stereo WAV with rhythmic 120 BPM impulses for realistic DBN timing."""
    n_samples = int(round(duration_s * sr))
    t = np.arange(n_samples, dtype=np.float32) / float(sr)
    # Periodic click + bass tone at 120 BPM (0.5 s period).
    beat_phase = np.mod(t, 0.5)
    env = np.exp(-beat_phase * 25.0)
    mono = (0.35 * env * np.sin(2.0 * np.pi * 110.0 * t) + 0.05 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    pcm16 = np.clip(mono * 32767.0, -32768.0, 32767.0).astype(np.int16)
    if stereo:
        audio = np.stack([pcm16, pcm16], axis=-1)
    else:
        audio = pcm16
    wavfile.write(path, sr, audio)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark 4-min WAV offline inference.")
    parser.add_argument("--duration", type=float, default=240.0)
    parser.add_argument("--sr", type=int, default=44100)
    parser.add_argument("--stereo", action="store_true", default=True)
    parser.add_argument("--weights", type=Path, default=None)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--log-file", type=Path, default=None)
    args = parser.parse_args(argv)

    logger = setup_logging(log_file=args.log_file, stream=sys.stderr)
    log_environment(logger)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        wav_path = tmp / "bench_4min.wav"
        out_json = tmp / "out.json"
        logger.info(
            "Generating synthetic WAV for benchmark: duration=%.1fs | sr=%d | stereo=%s",
            args.duration,
            args.sr,
            args.stereo,
        )
        generate_test_song_wav(wav_path, duration_s=args.duration, sr=args.sr, stereo=args.stereo)

        weights_path = args.weights
        if weights_path is None:
            weights_path = tmp / "temp_weights.pt"
            cfg = TrainConfig()
            model = TCNBeatNet(cfg.model)
            save_exported_weights(weights_path, model, cfg, meta={"benchmark": True})
            logger.info("Using scratch-initialized temporary weights: %s", weights_path)
        else:
            logger.info("Using weights: %s", weights_path)

        # Warm-up Numba JIT once outside or measure cold CLI execution directly.
        logger.info("Running cold beats.py CLI benchmark (device=%s)...", args.device)
        tracemalloc.start()
        t0 = time.perf_counter()
        proc = subprocess.run(
            [
                sys.executable,
                str(_REPO_ROOT / "beats.py"),
                str(wav_path),
                str(out_json),
                "--weights",
                str(weights_path),
                "--device",
                args.device,
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        cli_elapsed_s = time.perf_counter() - t0
        _cur, peak_py_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        if proc.returncode != 0:
            logger.error("beats.py failed (%d): %s", proc.returncode, proc.stderr)
            raise RuntimeError(f"beats.py failed ({proc.returncode}): {proc.stderr}")

        events = json.loads(out_json.read_text(encoding="utf-8"))

        # Also measure in-process BeatTracker warm runtime & CUDA peak VRAM if available.
        logger.info("Running warm in-process BeatTracker benchmark...")
        tracker = BeatTracker(weights_path=weights_path, device=args.device)
        if tracker.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(tracker.device)
        t1 = time.perf_counter()
        _ = tracker.predict_file(wav_path)
        warm_elapsed_s = time.perf_counter() - t1
        peak_vram_mb = (
            float(torch.cuda.max_memory_allocated(tracker.device)) / (1024.0**2)
            if tracker.device.type == "cuda"
            else 0.0
        )

        report = {
            "duration_s": args.duration,
            "sr": args.sr,
            "stereo": args.stereo,
            "device": str(tracker.device),
            "cli_cold_elapsed_s": round(cli_elapsed_s, 3),
            "warm_elapsed_s": round(warm_elapsed_s, 3),
            "under_120s_limit": cli_elapsed_s < 120.0,
            "peak_vram_mb": round(peak_vram_mb, 2),
            "under_8gb_vram_limit": peak_vram_mb < 8192.0,
            "num_predicted_beats": len(events),
            "first_events": events[:4],
        }
        status_str = (
            "PASS"
            if report["under_120s_limit"] and report["under_8gb_vram_limit"]
            else "FAIL"
        )
        logger.info(
            "Benchmark %s | device=%s | cold=%.3fs (<120s=%s) | warm=%.3fs | peak_vram=%.2f MB (<8GB=%s) | beats=%d",
            status_str,
            report["device"],
            report["cli_cold_elapsed_s"],
            report["under_120s_limit"],
            report["warm_elapsed_s"],
            report["peak_vram_mb"],
            report["under_8gb_vram_limit"],
            report["num_predicted_beats"],
        )
        if args.out_json is not None:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
            logger.info("Saved benchmark JSON -> %s", args.out_json)
        print(json.dumps(report, indent=2))
        if not report["under_120s_limit"] or not report["under_8gb_vram_limit"]:
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
