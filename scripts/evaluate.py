"""Evaluate trained weights on cached val/test splits (mir_eval + Qildo diagnostics)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from qildo_beats.config import DBNConfig, ModelConfig  # noqa: E402
from qildo_beats.data.cache import load_track_cache, read_manifest  # noqa: E402
from qildo_beats.decoding.dbn import BarPointerDBN  # noqa: E402
from qildo_beats.inference import resolve_device  # noqa: E402
from qildo_beats.logging_utils import format_duration, log_environment, setup_logging  # noqa: E402
from qildo_beats.metrics import aggregate_metrics, evaluate_track  # noqa: E402
from qildo_beats.models.tcn import TCNBeatNet  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate beat/downbeat checkpoint on cached split."
    )
    parser.add_argument("--manifest", type=Path, default=_REPO_ROOT / "data_cache" / "manifest.json")
    parser.add_argument("--weights", type=Path, default=_REPO_ROOT / "weights" / "tcn_baseline.pt")
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--log-file", type=Path, default=None)
    args = parser.parse_args(argv)

    logger = setup_logging(log_file=args.log_file, stream=sys.stderr)
    log_environment(logger, work_dir=args.manifest.parent)

    entries = [e for e in read_manifest(args.manifest) if e.split == args.split]
    if not entries:
        raise ValueError(f"No entries for split={args.split!r} in {args.manifest}")

    payload = torch.load(args.weights, map_location="cpu", weights_only=True)
    model_cfg = ModelConfig.from_dict(payload["model_config"])
    dbn_cfg = DBNConfig.from_dict(payload["dbn_config"])
    fps = float(payload["audio_config"]["sr"]) / float(payload["audio_config"]["hop_length"])

    dev = resolve_device(args.device)
    use_amp = dev.type == "cuda"
    model = TCNBeatNet(model_cfg).to(dev)
    model.load_state_dict(payload["model_state_dict"], strict=True)
    model.eval()
    dbn = BarPointerDBN(dbn_cfg)

    total = len(entries)
    logger.info(
        "Evaluating split=%r (%d tracks) | weights=%s | device=%s",
        args.split,
        total,
        args.weights,
        dev,
    )
    t_start = time.perf_counter()
    log_step = max(1, min(10, (total // 5) or 1))

    per_track: list[dict[str, float]] = []
    with torch.inference_mode():
        for idx, entry in enumerate(entries, start=1):
            cached = load_track_cache(entry.cache_path)
            mel = torch.from_numpy(cached["mel"]).unsqueeze(0).to(dev)
            with torch.amp.autocast(device_type=dev.type, enabled=use_amp):
                out = model(mel)
            b_prob = torch.sigmoid(out["beat_logits"][0].float()).cpu().numpy()
            d_prob = torch.sigmoid(out["downbeat_logits"][0].float()).cpu().numpy()
            est = dbn.decode(b_prob, d_prob, rms_50fps=cached.get("rms"), source_fps=fps)
            m = evaluate_track(
                ref_beats=cached["beat_times"],
                ref_downbeats=cached["downbeat_times"],
                est_events=est,
                ref_beat_positions=cached["beat_positions"],
            )
            per_track.append(m)

            if idx % log_step == 0 or idx == total:
                elapsed = max(1e-6, time.perf_counter() - t_start)
                eta = (elapsed / idx) * (total - idx)
                logger.info(
                    "Eval %d/%d (%.0f%%) | elapsed=%s | ETA=%s | last_track=%s | beat_f1=%.4f | down_f1=%.4f",
                    idx,
                    total,
                    100.0 * idx / total,
                    format_duration(elapsed),
                    format_duration(eta),
                    entry.track_id,
                    m["beat_f1"],
                    m["downbeat_f1"],
                )

    summary = {"split": args.split, "num_tracks": len(per_track), **aggregate_metrics(per_track)}
    logger.info(
        "Eval summary (%s, %d tracks): beat_f1=%.4f | down_f1=%.4f | cmlt=%.4f | amlt=%.4f | "
        "intro_f1=%.4f | oct_jump=%.4f | phase_err=%.4f",
        args.split,
        len(per_track),
        summary.get("beat_f1", 0.0),
        summary.get("downbeat_f1", 0.0),
        summary.get("cmlt", 0.0),
        summary.get("amlt", 0.0),
        summary.get("intro_beat_f1", 0.0),
        summary.get("octave_jump_rate", 0.0),
        summary.get("downbeat_phase_shift_rate", 0.0),
    )
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        logger.info("Saved evaluation JSON -> %s", args.out_json)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
