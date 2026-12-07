"""Qildo Beat Tracking (Task 4) offline CLI.

Usage:
    python beats.py song.wav out.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from qildo_beats.inference import BeatTracker  # noqa: E402

DEFAULT_WEIGHTS_PATH = _REPO_ROOT / "weights" / "tcn_baseline.pt"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Offline beat and downbeat tracker (Qildo Task 4).",
    )
    parser.add_argument("input_wav", type=Path, help="Path to input WAV audio file.")
    parser.add_argument("output_json", type=Path, help="Path to output JSON file.")
    parser.add_argument(
        "--weights",
        type=Path,
        default=DEFAULT_WEIGHTS_PATH,
        help="Path to local trained PyTorch checkpoint (.pt).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Inference device (default: auto-detect CUDA fp16 or CPU fp32).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    tracker = BeatTracker(weights_path=args.weights, device=args.device)
    events = tracker.predict_file(args.input_wav)

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(events, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
