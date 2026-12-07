"""Train Stage-1 2D-CNN + Dilated TCN baseline strictly from scratch."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from qildo_beats.config import TrainConfig  # noqa: E402
from qildo_beats.logging_utils import log_environment, setup_logging  # noqa: E402
from qildo_beats.train import train_baseline  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Train TCNBeatNet from scratch with resume support."
    )
    parser.add_argument("--manifest", type=Path, default=_REPO_ROOT / "data_cache" / "manifest.json")
    parser.add_argument("--save-dir", type=Path, default=None, help="Optional base output dir for weights, checkpoints, and logs.")
    parser.add_argument("--checkpoint-dir", type=Path, default=None)
    parser.add_argument("--weights-out", type=Path, default=None)
    parser.add_argument("--log-dir", type=Path, default=None, help="Directory for metrics.csv, metrics.jsonl, and train.log.")
    parser.add_argument("--log-file", type=Path, default=None, help="Explicit path to training log file.")
    parser.add_argument("--log-every", type=int, default=10, help="Log batch stats every N steps.")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--crop-frames", type=int, default=1500)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--val-decode-every", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--datasets", nargs="*", default=None)
    args = parser.parse_args(argv)

    if args.save_dir is not None:
        weights_out = args.weights_out or (args.save_dir / "tcn_baseline.pt")
        checkpoint_dir = args.checkpoint_dir or (args.save_dir / "checkpoints")
        log_dir = args.log_dir or (args.save_dir / "logs")
    else:
        weights_out = args.weights_out or (_REPO_ROOT / "weights" / "tcn_baseline.pt")
        checkpoint_dir = args.checkpoint_dir or (_REPO_ROOT / "checkpoints" / "tcn_baseline")
        log_dir = args.log_dir or checkpoint_dir

    log_file = args.log_file or (log_dir / "train.log")
    logger = setup_logging(log_file=log_file, stream=sys.stdout)
    log_environment(logger, work_dir=checkpoint_dir)

    cfg = TrainConfig(
        crop_frames=args.crop_frames,
        batch_size=args.batch_size,
        lr=args.lr,
        epochs=args.epochs,
        seed=args.seed,
        num_workers=args.num_workers,
        val_decode_every=args.val_decode_every,
    )
    result = train_baseline(
        manifest_path=args.manifest,
        checkpoint_dir=checkpoint_dir,
        weights_out_path=weights_out,
        cfg=cfg,
        resume=args.resume,
        device=args.device,
        datasets_filter=set(args.datasets) if args.datasets else None,
        log_dir=log_dir,
        log_every=args.log_every,
    )
    print(
        json.dumps(
            {
                "best_score": result["best_score"],
                "weights_path": result["weights_path"],
                "last_checkpoint": result["last_checkpoint"],
                "history_path": result["history_path"],
                "metrics_csv": result["metrics_csv"],
                "final_epoch": result["history"][-1] if result["history"] else {},
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
