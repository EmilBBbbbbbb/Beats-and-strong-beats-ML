"""Beat & downbeat evaluation metrics (mir_eval + 3 Qildo diagnostic error metrics)."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

try:
    import mir_eval.beat as _mir_beat
except ImportError:
    _mir_beat = None


def match_events(
    ref_times: np.ndarray,
    est_times: np.ndarray,
    tolerance_s: float = 0.07,
) -> list[tuple[int, int]]:
    """Optimal 1-to-1 greedy bipartite matching on sorted 1D timestamps within +-tolerance_s."""
    ref = np.sort(np.asarray(ref_times, dtype=np.float64))
    est = np.sort(np.asarray(est_times, dtype=np.float64))
    matches: list[tuple[int, int]] = []
    i = 0
    j = 0
    while i < len(ref) and j < len(est):
        diff = est[j] - ref[i]
        if abs(diff) <= tolerance_s:
            matches.append((i, j))
            i += 1
            j += 1
        elif diff < -tolerance_s:
            j += 1
        else:
            i += 1
    return matches


def compute_f_measure(
    ref_times: np.ndarray,
    est_times: np.ndarray,
    tolerance_s: float = 0.07,
) -> float:
    """Compute F-measure within +-tolerance_s (mirrors mir_eval.beat.f_measure)."""
    ref = np.asarray(ref_times, dtype=np.float64)
    est = np.asarray(est_times, dtype=np.float64)
    if ref.size == 0 and est.size == 0:
        return 1.0
    if ref.size == 0 or est.size == 0:
        return 0.0
    if _mir_beat is not None:
        return float(_mir_beat.f_measure(ref, est, f_measure_threshold=tolerance_s))
    n_match = len(match_events(ref, est, tolerance_s=tolerance_s))
    if n_match == 0:
        return 0.0
    prec = n_match / float(len(est))
    rec = n_match / float(len(ref))
    return float(2.0 * prec * rec / (prec + rec))


def _continuity_scores_numpy(
    ref_beats: np.ndarray,
    est_beats: np.ndarray,
    phase_tol: float = 0.175,
    period_tol: float = 0.175,
) -> tuple[float, float]:
    """Built-in NumPy equivalent of mir_eval.beat.continuity (CMLt, AMLt)."""
    ref = np.sort(np.asarray(ref_beats, dtype=np.float64))
    est = np.sort(np.asarray(est_beats, dtype=np.float64))
    ref = ref[ref >= 5.0]
    est = est[est >= 5.0]
    if ref.size < 2 or est.size < 2:
        return 0.0, 0.0

    def _single_level_total(r: np.ndarray, e: np.ndarray) -> float:
        r_ibi = np.diff(r)
        e_ibi = np.diff(e)
        # Associate each est beat with nearest ref beat.
        correct = np.zeros(len(e), dtype=bool)
        for j, ej in enumerate(e):
            idx = int(np.argmin(np.abs(r - ej)))
            ri = r[idx]
            local_r_ibi = r_ibi[min(idx, len(r_ibi) - 1)]
            local_e_ibi = e_ibi[min(j, len(e_ibi) - 1)]
            phase_ok = abs(ej - ri) <= phase_tol * local_r_ibi
            period_ok = abs(local_e_ibi - local_r_ibi) <= period_tol * local_r_ibi
            correct[j] = phase_ok and period_ok
        return float(np.sum(correct) / max(len(e), len(r)))

    cmlt = _single_level_total(ref, est)
    # Allowed metrical variations: 1x, 2x, 0.5x, and 180-deg offbeat variants.
    mid_ref = 0.5 * (ref[:-1] + ref[1:])
    variants = [
        ref,
        np.sort(np.concatenate([ref, mid_ref])),  # 2x
        ref[::2],  # 0.5x even
        ref[1::2],  # 0.5x odd
        mid_ref,  # offbeat
    ]
    amlt = max((_single_level_total(v, est) for v in variants if v.size >= 2), default=cmlt)
    return float(cmlt), float(amlt)


def evaluate_track(
    ref_beats: np.ndarray,
    ref_downbeats: np.ndarray,
    est_events: Sequence[dict[str, Any]],
    ref_beat_positions: np.ndarray | None = None,
    tolerance_s: float = 0.07,
) -> dict[str, float]:
    """Evaluate a single track on mir_eval.beat metrics + 3 Qildo diagnostic error metrics."""
    ref_b = np.sort(np.asarray(ref_beats, dtype=np.float64))
    ref_d = np.sort(np.asarray(ref_downbeats, dtype=np.float64))

    est_b = np.asarray([float(ev["time"]) for ev in est_events], dtype=np.float64)
    est_pos = np.asarray([int(ev["beat"]) for ev in est_events], dtype=np.int32)
    est_d = est_b[est_pos == 1]

    # 1. Standard mir_eval metrics (with 5.0 s trim as in mir_eval.beat.evaluate).
    ref_b_trim = ref_b[ref_b >= 5.0] if np.any(ref_b >= 5.0) else ref_b
    est_b_trim = est_b[est_b >= 5.0] if np.any(est_b >= 5.0) else est_b
    ref_d_trim = ref_d[ref_d >= 5.0] if np.any(ref_d >= 5.0) else ref_d
    est_d_trim = est_d[est_d >= 5.0] if np.any(est_d >= 5.0) else est_d

    if _mir_beat is not None and ref_b_trim.size >= 2 and est_b_trim.size >= 2:
        scores = _mir_beat.evaluate(ref_b, est_b)
        beat_f1 = float(scores["F-measure"])
        cmlt = float(scores["CMLt"])
        amlt = float(scores["AMLt"])
    else:
        beat_f1 = compute_f_measure(ref_b_trim, est_b_trim, tolerance_s=tolerance_s)
        cmlt, amlt = _continuity_scores_numpy(ref_b, est_b)

    downbeat_f1 = compute_f_measure(ref_d_trim, est_d_trim, tolerance_s=tolerance_s)

    # 2. Qildo Diagnostic #1: Intro coverage (untrimmed first 10 seconds from ref_b[0]).
    if ref_b.size > 0:
        intro_end = float(ref_b[0]) + 10.0
        ref_intro = ref_b[ref_b <= intro_end]
        est_intro = est_b[est_b <= intro_end + tolerance_s]
        intro_beat_f1 = compute_f_measure(ref_intro, est_intro, tolerance_s=tolerance_s)

        intro_matches = match_events(ref_b, est_b, tolerance_s=tolerance_s)
        if intro_matches:
            missed_leading_beats = float(intro_matches[0][0])
            first_beat_error_s = float(abs(est_b[intro_matches[0][1]] - ref_b[0]))
        else:
            missed_leading_beats = float(len(ref_b))
            first_beat_error_s = float(abs(est_b[0] - ref_b[0])) if est_b.size > 0 else 10.0
    else:
        intro_beat_f1 = 1.0 if est_b.size == 0 else 0.0
        missed_leading_beats = 0.0
        first_beat_error_s = 0.0

    # 3. Qildo Diagnostic #2: Mid-song octave tempo jumps (2x / 0.5x).
    octave_jumps = 0
    if est_b.size >= 3:
        e_ibi = np.diff(est_b)
        r_ibi = np.diff(ref_b) if ref_b.size >= 2 else np.array([], dtype=np.float64)
        for k in range(len(e_ibi) - 1):
            if e_ibi[k] <= 1e-4:
                continue
            ratio = e_ibi[k + 1] / e_ibi[k]
            is_est_octave = (0.42 <= ratio <= 0.58) or (1.72 <= ratio <= 2.38)
            if not is_est_octave:
                continue
            # Check if reference actually jumped at this timestamp.
            ref_also_jumped = False
            if r_ibi.size >= 2:
                t_mid = est_b[k + 1]
                r_idx = int(np.argmin(np.abs(ref_b[:-1] - t_mid)))
                if 0 <= r_idx < len(r_ibi) - 1 and r_ibi[r_idx] > 1e-4:
                    r_ratio = r_ibi[r_idx + 1] / r_ibi[r_idx]
                    if r_ratio < 0.75 or r_ratio > 1.33:
                        ref_also_jumped = True
            if not ref_also_jumped:
                octave_jumps += 1
        octave_jump_rate = float(octave_jumps / max(1, len(e_ibi) - 1))
    else:
        octave_jump_rate = 0.0

    # 4. Qildo Diagnostic #3: Downbeat phase shifts.
    matches = match_events(ref_b, est_b, tolerance_s=tolerance_s)
    if matches:
        ref_is_down = np.zeros(len(ref_b), dtype=bool)
        if ref_beat_positions is not None and len(ref_beat_positions) == len(ref_b):
            ref_is_down = np.asarray(ref_beat_positions, dtype=np.int32) == 1
        elif ref_d.size > 0:
            for d_t in ref_d:
                idx = int(np.argmin(np.abs(ref_b - d_t)))
                if abs(ref_b[idx] - d_t) <= tolerance_s:
                    ref_is_down[idx] = True

        # Measure agreement on downbeat indicator and phase switches across matched pairs.
        phase_errors = 0
        phase_switches = 0
        prev_offset: int | None = None
        for r_i, e_j in matches:
            r_down = bool(ref_is_down[r_i])
            e_down = bool(est_pos[e_j] == 1)
            if r_down != e_down:
                phase_errors += 1
            if ref_beat_positions is not None and len(ref_beat_positions) == len(ref_b):
                offset = int(est_pos[e_j]) - int(ref_beat_positions[r_i])
                if prev_offset is not None and offset != prev_offset:
                    phase_switches += 1
                prev_offset = offset
        downbeat_phase_shift_rate = float(phase_errors / len(matches))
    else:
        downbeat_phase_shift_rate = 1.0 if ref_d.size > 0 else 0.0
        phase_switches = 0

    return {
        "beat_f1": float(beat_f1),
        "downbeat_f1": float(downbeat_f1),
        "cmlt": float(cmlt),
        "amlt": float(amlt),
        "intro_beat_f1": float(intro_beat_f1),
        "missed_leading_beats": float(missed_leading_beats),
        "first_beat_error_s": float(first_beat_error_s),
        "octave_jump_rate": float(octave_jump_rate),
        "has_octave_jump": float(1.0 if octave_jumps > 0 else 0.0),
        "downbeat_phase_shift_rate": float(downbeat_phase_shift_rate),
        "phase_switches": float(phase_switches),
    }


def aggregate_metrics(track_results: Sequence[dict[str, float]]) -> dict[str, float]:
    """Compute mean metrics across a list of evaluated tracks."""
    if not track_results:
        return {}
    keys = list(track_results[0].keys())
    return {
        k: float(np.mean([r[k] for r in track_results]))
        for k in keys
    }
