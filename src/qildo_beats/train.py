"""Scratch training loop with AMP fp16, resume checkpointing, and DBN validation."""

from __future__ import annotations

import json
import logging
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from qildo_beats.config import TrainConfig
from qildo_beats.data.cache import ManifestEntry, read_manifest
from qildo_beats.data.dataset import BeatTrackDataset
from qildo_beats.decoding.dbn import BarPointerDBN
from qildo_beats.logging_utils import append_metrics_jsonl, format_duration, write_metrics_csv
from qildo_beats.losses import BeatTrackingLoss
from qildo_beats.metrics import aggregate_metrics, evaluate_track
from qildo_beats.models.tcn import TCNBeatNet

logger = logging.getLogger("qildo_beats.train")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_exported_weights(
    path: str | Path,
    model: TCNBeatNet,
    cfg: TrainConfig,
    meta: dict[str, Any] | None = None,
) -> Path:
    """Save self-contained weights compatible with `torch.load(..., weights_only=True)`."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cpu_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    payload = {
        "model_state_dict": cpu_state,
        "audio_config": cfg.audio.to_dict(),
        "model_config": cfg.model.to_dict(),
        "dbn_config": cfg.dbn.to_dict(),
        "meta": meta or {},
    }
    torch.save(payload, out_path)
    return out_path


def _evaluate_validation(
    model: TCNBeatNet,
    val_ds: BeatTrackDataset,
    loss_fn: BeatTrackingLoss,
    dbn: BarPointerDBN,
    device: torch.device,
    use_amp: bool,
    decode_tracks: bool = True,
) -> dict[str, float]:
    model.eval()
    val_losses: list[float] = []
    track_metrics: list[dict[str, float]] = []

    with torch.inference_mode():
        for idx in range(len(val_ds)):
            item = val_ds[idx]
            mel = item["mel"].unsqueeze(0).to(device)
            valid_mask = item["valid_mask"].unsqueeze(0).to(device)
            batch = {
                "beat_target": item["beat_target"].unsqueeze(0).to(device),
                "downbeat_target": item["downbeat_target"].unsqueeze(0).to(device),
                "valid_mask": valid_mask,
                "tempo_bin": item["tempo_bin"].unsqueeze(0).to(device),
            }
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                out = model(mel, valid_mask=valid_mask)
                loss, _ = loss_fn(out, batch)
            val_losses.append(float(loss.item()))

            if decode_tracks:
                b_prob = torch.sigmoid(out["beat_logits"][0].float()).cpu().numpy()
                d_prob = torch.sigmoid(out["downbeat_logits"][0].float()).cpu().numpy()
                rms = item["rms"].numpy() if "rms" in item else None
                est_events = dbn.decode(
                    b_prob,
                    d_prob,
                    rms_50fps=rms,
                    source_fps=val_ds.audio_cfg.fps,
                )
                m = evaluate_track(
                    ref_beats=item["beat_times"],
                    ref_downbeats=item["downbeat_times"],
                    est_events=est_events,
                    ref_beat_positions=item["beat_positions"],
                )
                track_metrics.append(m)

    summary: dict[str, float] = {"val_loss": float(np.mean(val_losses)) if val_losses else 0.0}
    if track_metrics:
        summary.update(aggregate_metrics(track_metrics))
    return summary


def train_baseline(
    manifest_path: str | Path,
    checkpoint_dir: str | Path,
    weights_out_path: str | Path,
    cfg: TrainConfig | None = None,
    resume: bool = False,
    device: str = "auto",
    datasets_filter: set[str] | None = None,
    log_dir: str | Path | None = None,
    log_every: int = 10,
) -> dict[str, Any]:
    """Train TCNBeatNet strictly from scratch with checkpoint resume and best export."""
    cfg = cfg or TrainConfig()
    set_seed(cfg.seed)

    if device == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(device)
    use_amp = dev.type == "cuda"

    entries: list[ManifestEntry] = read_manifest(manifest_path)
    if datasets_filter:
        entries = [e for e in entries if e.dataset in datasets_filter]

    train_entries = [e for e in entries if e.split == "train"]
    val_entries = [e for e in entries if e.split == "val"]
    if not train_entries:
        raise ValueError(f"No training entries found in manifest {manifest_path}")
    if not val_entries:
        val_entries = train_entries[: min(8, len(train_entries))]

    train_ds = BeatTrackDataset(
        train_entries,
        audio_cfg=cfg.audio,
        model_cfg=cfg.model,
        crop_frames=cfg.crop_frames,
        augment=True,
        seed=cfg.seed,
    )
    val_ds = BeatTrackDataset(
        val_entries,
        audio_cfg=cfg.audio,
        model_cfg=cfg.model,
        crop_frames=0,
        augment=False,
        seed=cfg.seed,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=min(cfg.batch_size, len(train_ds)),
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=(dev.type == "cuda"),
        drop_last=False,
    )

    model = TCNBeatNet(cfg.model).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    loss_fn = BeatTrackingLoss(
        tolerance_frames=cfg.tolerance_frames,
        pos_weight=cfg.pos_weight,
        downbeat_weight=cfg.downbeat_loss_weight,
        tempo_weight=cfg.tempo_loss_weight,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, cfg.epochs))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    dbn = BarPointerDBN(cfg.dbn)

    ckpt_root = Path(checkpoint_dir)
    ckpt_root.mkdir(parents=True, exist_ok=True)
    last_ckpt_path = ckpt_root / "last_checkpoint.pt"
    history_path = ckpt_root / "history.json"

    metrics_dir = Path(log_dir) if log_dir is not None else ckpt_root
    metrics_dir.mkdir(parents=True, exist_ok=True)
    metrics_jsonl_path = metrics_dir / "metrics.jsonl"
    metrics_csv_path = metrics_dir / "metrics.csv"

    dev_desc = (
        f"cuda ({torch.cuda.get_device_name(dev)}, "
        f"{torch.cuda.get_device_properties(dev).total_memory / (1024.0**3):.2f} GB VRAM)"
        if dev.type == "cuda"
        else "cpu"
    )
    logger.info(
        "Train init: device=%s | amp_fp16=%s | params=%d (random scratch init) | "
        "train_tracks=%d | val_tracks=%d | batch_size=%d | crop_frames=%d | epochs=%d | lr=%.2e",
        dev_desc,
        use_amp,
        n_params,
        len(train_ds),
        len(val_ds),
        cfg.batch_size,
        cfg.crop_frames,
        cfg.epochs,
        cfg.lr,
    )
    logger.info(
        "Artifacts: checkpoint_dir=%s | weights_out=%s | metrics_dir=%s",
        ckpt_root,
        weights_out_path,
        metrics_dir,
    )

    start_epoch = 0
    best_score = -1e9
    history: list[dict[str, float]] = []

    if resume and last_ckpt_path.exists():
        state = torch.load(last_ckpt_path, map_location=dev, weights_only=False)
        model.load_state_dict(state["model_state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        scheduler.load_state_dict(state["scheduler_state_dict"])
        if use_amp and "scaler_state_dict" in state:
            scaler.load_state_dict(state["scaler_state_dict"])
        start_epoch = int(state["epoch"]) + 1
        best_score = float(state.get("best_score", -1e9))
        history = list(state.get("history", []))
        logger.info(
            "Resumed from %s at epoch %d/%d (best_score=%.4f)",
            last_ckpt_path,
            start_epoch,
            cfg.epochs,
            best_score,
        )
    else:
        logger.info("Starting fresh training from epoch 1/%d", cfg.epochs)

    train_t0 = time.perf_counter()
    num_steps = len(train_loader)
    log_interval = max(1, int(log_every))

    for epoch in range(start_epoch, cfg.epochs):
        t0 = time.perf_counter()
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)

        model.train()
        epoch_losses: list[float] = []
        beat_losses: list[float] = []
        downbeat_losses: list[float] = []
        tempo_losses: list[float] = []

        for step_idx, batch in enumerate(train_loader, start=1):
            mel = batch["mel"].to(dev, non_blocking=True)
            valid_mask = batch["valid_mask"].to(dev, non_blocking=True)
            targets = {
                "beat_target": batch["beat_target"].to(dev, non_blocking=True),
                "downbeat_target": batch["downbeat_target"].to(dev, non_blocking=True),
                "valid_mask": valid_mask,
                "tempo_bin": batch["tempo_bin"].to(dev, non_blocking=True),
            }

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=dev.type, enabled=use_amp):
                outputs = model(mel, valid_mask=valid_mask)
                loss, loss_parts = loss_fn(outputs, targets)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(optimizer)
            scaler.update()

            epoch_losses.append(float(loss_parts["loss"]))
            beat_losses.append(float(loss_parts["beat_loss"]))
            downbeat_losses.append(float(loss_parts["downbeat_loss"]))
            tempo_losses.append(float(loss_parts["tempo_loss"]))

            if step_idx % log_interval == 0 or (num_steps > 1 and step_idx == num_steps):
                vram_msg = (
                    f" | vram={torch.cuda.max_memory_allocated(dev) / (1024.0**3):.2f} GB"
                    if dev.type == "cuda"
                    else ""
                )
                logger.info(
                    "[Epoch %02d/%02d] step %d/%d | loss=%.4f (beat=%.4f, down=%.4f, tempo=%.4f) | lr=%.2e%s",
                    epoch + 1,
                    cfg.epochs,
                    step_idx,
                    num_steps,
                    loss_parts["loss"],
                    loss_parts["beat_loss"],
                    loss_parts["downbeat_loss"],
                    loss_parts["tempo_loss"],
                    optimizer.param_groups[0]["lr"],
                    vram_msg,
                )

        scheduler.step()

        decode_now = ((epoch + 1) % max(1, cfg.val_decode_every) == 0) or (epoch + 1 == cfg.epochs)
        val_summary = _evaluate_validation(
            model, val_ds, loss_fn, dbn, dev, use_amp=use_amp, decode_tracks=decode_now
        )

        epoch_elapsed = float(time.perf_counter() - t0)
        vram_peak_gb = (
            float(torch.cuda.max_memory_allocated(dev)) / (1024.0**3)
            if dev.type == "cuda"
            else 0.0
        )

        if "beat_f1" in val_summary and "downbeat_f1" in val_summary:
            score = 0.4 * val_summary["beat_f1"] + 0.6 * val_summary["downbeat_f1"]
        else:
            score = -val_summary["val_loss"]

        record: dict[str, float] = {
            "epoch": float(epoch + 1),
            "train_loss": float(np.mean(epoch_losses)) if epoch_losses else 0.0,
            "train_beat_loss": float(np.mean(beat_losses)) if beat_losses else 0.0,
            "train_downbeat_loss": float(np.mean(downbeat_losses)) if downbeat_losses else 0.0,
            "train_tempo_loss": float(np.mean(tempo_losses)) if tempo_losses else 0.0,
            "lr": float(optimizer.param_groups[0]["lr"]),
            "elapsed_s": epoch_elapsed,
            "vram_peak_gb": vram_peak_gb,
            "score": float(score),
            **val_summary,
        }
        history.append(record)

        is_best = score > best_score or not Path(weights_out_path).exists()
        if is_best:
            best_score = score
            save_exported_weights(
                weights_out_path,
                model,
                cfg,
                meta={"epoch": epoch + 1, "best_score": best_score, **val_summary},
            )
            logger.info("Saved best weights -> %s (score=%.4f)", weights_out_path, best_score)

        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
                "best_score": best_score,
                "history": history,
            },
            last_ckpt_path,
        )

        history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
        append_metrics_jsonl(metrics_jsonl_path, record)
        write_metrics_csv(metrics_csv_path, history)

        epochs_done_now = (epoch - start_epoch) + 1
        avg_epoch_s = (time.perf_counter() - train_t0) / max(1, epochs_done_now)
        eta_s = avg_epoch_s * max(0, cfg.epochs - (epoch + 1))

        if decode_now and "beat_f1" in val_summary:
            decode_msg = (
                f"beat_f1={val_summary['beat_f1']:.4f} | down_f1={val_summary['downbeat_f1']:.4f} | "
                f"cmlt={val_summary['cmlt']:.4f} | amlt={val_summary['amlt']:.4f} | "
                f"intro_f1={val_summary['intro_beat_f1']:.4f} | "
                f"oct_jump={val_summary['octave_jump_rate']:.4f} | "
                f"phase_err={val_summary['downbeat_phase_shift_rate']:.4f}"
            )
        else:
            decode_msg = "decode=skipped"

        logger.info(
            "Epoch %02d/%02d | time=%s | ETA=%s | train_loss=%.4f (b=%.4f, d=%.4f, t=%.4f) | "
            "val_loss=%.4f | %s | score=%.4f%s",
            epoch + 1,
            cfg.epochs,
            format_duration(epoch_elapsed),
            format_duration(eta_s),
            record["train_loss"],
            record["train_beat_loss"],
            record["train_downbeat_loss"],
            record["train_tempo_loss"],
            record["val_loss"],
            decode_msg,
            score,
            " [BEST]" if is_best else "",
        )

    if not history_path.exists():
        history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    if not metrics_csv_path.exists() and history:
        write_metrics_csv(metrics_csv_path, history)

    total_elapsed = time.perf_counter() - train_t0
    logger.info(
        "Training finished in %s | best_score=%.4f | weights=%s | last_ckpt=%s | history=%s | csv=%s",
        format_duration(total_elapsed),
        best_score,
        weights_out_path,
        last_ckpt_path,
        history_path,
        metrics_csv_path,
    )
    return {
        "best_score": best_score,
        "weights_path": str(weights_out_path),
        "last_checkpoint": str(last_ckpt_path),
        "history_path": str(history_path),
        "metrics_csv": str(metrics_csv_path),
        "history": history,
    }
