"""Custom NumPy/Numba Bar-Pointer HMM/DBN decoder engineered for Qildo requirements."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from qildo_beats.config import DBNConfig

try:
    from numba import njit
except ImportError:  # pragma: no cover - pure NumPy fallback
    def njit(*args: Any, **kwargs: Any):  # type: ignore[misc]
        def _decorator(fn: Any) -> Any:
            return fn
        return _decorator


@njit(cache=True)
def _viterbi_bar_pointer_kernel(
    log_down: np.ndarray,
    log_beat: np.ndarray,
    log_none: np.ndarray,
    meter: int,
    p_min: int,
    p_max: int,
    obs_lambda: float,
    trans_lambda: float,
    max_tempo_change: float,
    tempo_prior: np.ndarray,
) -> tuple[float, np.ndarray, int, int, int]:
    """Run exact Bar-Pointer Viterbi for a single fixed meter with boundary-only backpointers."""
    n_frames = log_down.shape[0]
    n_periods = p_max - p_min + 1
    neg_inf = -1e30

    # Precompute beat-zone widths w(P) = max(1, round(P / obs_lambda)).
    widths = np.empty(n_periods, dtype=np.int32)
    for p_idx in range(n_periods):
        p_val = p_min + p_idx
        w = int(round(p_val / obs_lambda))
        widths[p_idx] = 1 if w < 1 else w

    # Precompute transition window [lo, hi] and log-tempo penalty for each target period.
    trans_lo = np.empty(n_periods, dtype=np.int32)
    trans_hi = np.empty(n_periods, dtype=np.int32)
    trans_cost = np.full((n_periods, n_periods), neg_inf, dtype=np.float64)

    for p_curr in range(n_periods):
        pc_val = p_min + p_curr
        lo = n_periods
        hi = -1
        for p_prev in range(n_periods):
            pp_val = p_min + p_prev
            delta_lim = int(round(max_tempo_change * pp_val))
            if delta_lim < 1:
                delta_lim = 1
            if abs(pc_val - pp_val) <= delta_lim:
                if p_prev < lo:
                    lo = p_prev
                if p_prev > hi:
                    hi = p_prev
                ratio = abs(math.log(float(pc_val) / float(pp_val)))
                trans_cost[p_curr, p_prev] = -trans_lambda * ratio
        trans_lo[p_curr] = lo
        trans_hi[p_curr] = hi

    curr_score = np.full((meter, n_periods, p_max), neg_inf, dtype=np.float64)
    next_score = np.full((meter, n_periods, p_max), neg_inf, dtype=np.float64)
    backptr = np.full((n_frames, meter, n_periods), -1, dtype=np.int16)

    # t = 0: uniform initialization over all (beat_idx, period, phase) supports pickup beats.
    ld0 = log_down[0]
    lb0 = log_beat[0]
    ln0 = log_none[0]
    for b in range(meter):
        for p_idx in range(n_periods):
            p_val = p_min + p_idx
            w = widths[p_idx]
            prior = tempo_prior[p_idx]
            obs_b = ld0 if b == 0 else lb0
            for phi in range(p_val):
                obs = obs_b if phi < w else ln0
                curr_score[b, p_idx, phi] = prior + obs

    # Forward pass for t = 1 .. n_frames - 1.
    for t in range(1, n_frames):
        ldt = log_down[t]
        lbt = log_beat[t]
        lnt = log_none[t]

        # 1. Deterministic intra-beat phase advance: phi -> phi + 1.
        for b in range(meter):
            obs_b = ldt if b == 0 else lbt
            for p_idx in range(n_periods):
                p_val = p_min + p_idx
                w = widths[p_idx]
                for phi in range(1, p_val):
                    obs = obs_b if phi < w else lnt
                    next_score[b, p_idx, phi] = curr_score[b, p_idx, phi - 1] + obs

        # 2. Beat-boundary transition: phi == 0 <- (b_prev, p_prev, P_prev - 1).
        for b in range(meter):
            b_prev = (b - 1) % meter
            obs_b = ldt if b == 0 else lbt
            for p_curr in range(n_periods):
                lo = trans_lo[p_curr]
                hi = trans_hi[p_curr]
                best_val = neg_inf
                best_prev = -1
                for p_prev in range(lo, hi + 1):
                    p_prev_val = p_min + p_prev
                    cand = curr_score[b_prev, p_prev, p_prev_val - 1] + trans_cost[p_curr, p_prev]
                    if cand > best_val:
                        best_val = cand
                        best_prev = p_prev
                next_score[b, p_curr, 0] = best_val + obs_b + tempo_prior[p_curr]
                backptr[t, b, p_curr] = best_prev

        # Swap buffers.
        tmp = curr_score
        curr_score = next_score
        next_score = tmp

    # Select best terminal state.
    best_total = neg_inf
    best_b = 0
    best_p = 0
    best_phi = 0
    for b in range(meter):
        for p_idx in range(n_periods):
            p_val = p_min + p_idx
            for phi in range(p_val):
                val = curr_score[b, p_idx, phi]
                if val > best_total:
                    best_total = val
                    best_b = b
                    best_p = p_idx
                    best_phi = phi

    return float(best_total), backptr, int(best_b), int(best_p), int(best_phi)


def _backtrace_events(
    backptr: np.ndarray,
    meter: int,
    p_min: int,
    best_b: int,
    best_p: int,
    best_phi: int,
    t_start: int,
) -> list[tuple[int, int]]:
    """Backtrace (frame_idx_100fps, beat_num_1based) from boundary-only backpointers."""
    n_frames = backptr.shape[0]
    events: list[tuple[int, int]] = []
    b = best_b
    p_idx = best_p
    phi = best_phi

    for t in range(n_frames - 1, -1, -1):
        if phi == 0:
            events.append((t_start + t, b + 1))
            if t == 0:
                break
            p_prev = int(backptr[t, b, p_idx])
            if p_prev < 0:
                break
            b = (b - 1) % meter
            p_idx = p_prev
            phi = (p_min + p_idx) - 1
        else:
            phi -= 1

    events.reverse()
    return events


def _parabolic_refine(prob: np.ndarray, center_idx: int, radius: int = 3) -> float:
    """Sub-frame parabolic peak refinement within +-radius frames at 100 fps."""
    lo = max(0, center_idx - radius)
    hi = min(len(prob), center_idx + radius + 1)
    if hi <= lo:
        return float(center_idx)

    local = prob[lo:hi]
    rel_idx = int(np.argmax(local))
    if local[rel_idx] > prob[center_idx] + 1e-4:
        pk = lo + rel_idx
    else:
        pk = center_idx

    if 0 < pk < len(prob) - 1:
        y0 = float(prob[pk - 1])
        y1 = float(prob[pk])
        y2 = float(prob[pk + 1])
        denom = y0 - 2.0 * y1 + y2
        if denom < -1e-9:
            delta = 0.5 * (y0 - y2) / denom
            delta = max(-0.5, min(0.5, delta))
            return float(pk) + delta
    return float(pk)


class BarPointerDBN:
    """Fast custom Bar-Pointer HMM/DBN decoder with intro gate and octave-jump guard."""

    def __init__(self, cfg: DBNConfig | None = None) -> None:
        self.cfg = cfg or DBNConfig()

    def decode(
        self,
        beat_prob_50fps: np.ndarray,
        downbeat_prob_50fps: np.ndarray,
        rms_50fps: np.ndarray | None = None,
        source_fps: float = 50.0,
    ) -> list[dict[str, float | int]]:
        """Decode 50 fps beat & downbeat probabilities into sorted [{time, beat}]."""
        b50 = np.asarray(beat_prob_50fps, dtype=np.float64)
        d50 = np.asarray(downbeat_prob_50fps, dtype=np.float64)
        if b50.size < 4:
            return []

        n50 = b50.shape[0]
        target_fps = float(self.cfg.fps)
        n100 = max(4, int(round(n50 * (target_fps / source_fps))))
        t50 = np.arange(n50, dtype=np.float64) / source_fps
        t100 = np.arange(n100, dtype=np.float64) / target_fps

        b100 = np.interp(t100, t50, b50)
        d100 = np.interp(t100, t50, d50)

        # Adaptive intro/outro energy gate (Error #1: catch quiet first sounding beats, skip pure silence).
        if rms_50fps is not None and len(rms_50fps) == n50:
            rms100 = np.interp(t100, t50, np.asarray(rms_50fps, dtype=np.float64))
            peak_rms = float(np.percentile(rms100, 98))
            energy_active = (
                rms100 >= (self.cfg.intro_energy_rel_thresh * peak_rms)
                if peak_rms > 1e-8
                else np.ones(n100, dtype=bool)
            )
            act_active = b100 >= max(self.cfg.min_beat_activation, 0.15)
            active = energy_active | act_active
        else:
            active = b100 >= self.cfg.min_beat_activation

        if not np.any(active):
            return []

        first_active = int(np.argmax(active))
        last_active = int(n100 - 1 - np.argmax(active[::-1]))
        t_start = max(0, first_active - 10)
        t_end = min(n100, last_active + 15)
        if t_end - t_start < 10:
            return []

        b_seg = np.clip(b100[t_start:t_end], 1e-4, 0.999)
        d_seg = np.clip(d100[t_start:t_end], 1e-4, 0.999)

        p_down = np.clip(b_seg * d_seg, 1e-6, 1.0)
        p_beat = np.clip(b_seg * (1.0 - d_seg), 1e-6, 1.0)
        p_none = np.clip(1.0 - b_seg, 1e-6, 1.0)

        log_down = np.log(p_down).astype(np.float64)
        log_beat = np.log(p_beat).astype(np.float64)
        log_none = np.log(p_none).astype(np.float64)

        p_min = max(10, int(round(60.0 * target_fps / self.cfg.max_bpm)))
        p_max = max(p_min + 1, int(round(60.0 * target_fps / self.cfg.min_bpm)))
        n_periods = p_max - p_min + 1

        # Mild log-normal tempo prior centered around 115 BPM to gently discourage spurious sub/super-harmonics.
        periods = np.arange(p_min, p_max + 1, dtype=np.float64)
        bpms = 60.0 * target_fps / periods
        tempo_prior = (
            -self.cfg.tempo_prior_weight
            * ((np.log(bpms / 115.0)) / 0.55) ** 2
        ).astype(np.float64)

        best_score = -1e30
        best_result: tuple[np.ndarray, int, int, int, int] | None = None

        for meter in self.cfg.meters:
            score, backptr, b_end, p_end, phi_end = _viterbi_bar_pointer_kernel(
                log_down,
                log_beat,
                log_none,
                int(meter),
                int(p_min),
                int(p_max),
                float(self.cfg.observation_lambda),
                float(self.cfg.transition_lambda),
                float(self.cfg.max_tempo_change),
                tempo_prior,
            )
            # Tiny 4/4 tie-breaker when meters score virtually identically.
            adj_score = score + (0.5 if int(meter) == 4 else 0.0)
            if adj_score > best_score:
                best_score = adj_score
                best_result = (backptr, int(meter), b_end, p_end, phi_end)

        if best_result is None:
            return []

        backptr, best_meter, b_end, p_end, phi_end = best_result
        raw_events = _backtrace_events(
            backptr, best_meter, p_min, b_end, p_end, phi_end, t_start
        )

        # Refine beat timestamps and enforce strict ascending order.
        out: list[dict[str, float | int]] = []
        last_time = -1.0
        for frame_100, beat_num in raw_events:
            # Skip trailing silent beats past actual audio energy if activation is near zero.
            if frame_100 >= n100:
                continue
            refined_frame = _parabolic_refine(b100, frame_100, radius=3)
            t_sec = round(max(0.0, refined_frame / target_fps), 3)
            if t_sec <= last_time:
                t_sec = round(last_time + 0.001, 3)
            last_time = t_sec
            out.append({"time": float(t_sec), "beat": int(beat_num)})

        return out
