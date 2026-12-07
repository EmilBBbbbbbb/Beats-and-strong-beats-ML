"""Tests for mir_eval-compatible metrics and Qildo's 3 diagnostic error metrics."""

from __future__ import annotations

import numpy as np

from qildo_beats.metrics import evaluate_track


def test_metrics_perfect_and_failure_modes() -> None:
    ref_b = np.arange(0.5, 20.5, 0.5)  # 40 beats at 120 BPM
    ref_pos = np.array([(i % 4) + 1 for i in range(len(ref_b))])
    ref_d = ref_b[ref_pos == 1]

    perfect = [{"time": float(t), "beat": int(p)} for t, p in zip(ref_b, ref_pos)]
    m_perf = evaluate_track(ref_b, ref_d, perfect, ref_beat_positions=ref_pos)
    assert m_perf["beat_f1"] > 0.99
    assert m_perf["downbeat_f1"] > 0.99
    assert m_perf["intro_beat_f1"] > 0.99
    assert m_perf["missed_leading_beats"] == 0.0
    assert m_perf["has_octave_jump"] == 0.0
    assert m_perf["downbeat_phase_shift_rate"] == 0.0

    # Failure #1: missed first 4 beats (2 seconds of intro skipped).
    intro_miss = perfect[4:]
    m_intro = evaluate_track(ref_b, ref_d, intro_miss, ref_beat_positions=ref_pos)
    assert m_intro["missed_leading_beats"] == 4.0
    assert m_intro["intro_beat_f1"] < m_perf["intro_beat_f1"]

    # Failure #2: mid-song octave tempo jump (half-second -> quarter-second step).
    octave_err = perfect[:20] + [
        {"time": float(t), "beat": 2} for t in np.arange(10.25, 14.0, 0.25)
    ] + perfect[28:]
    octave_err = sorted(octave_err, key=lambda x: x["time"])
    m_oct = evaluate_track(ref_b, ref_d, octave_err, ref_beat_positions=ref_pos)
    assert m_oct["has_octave_jump"] == 1.0
    assert m_oct["octave_jump_rate"] > 0.0

    # Failure #3: downbeat phase shifted by 1 beat in the second half.
    shifted = perfect[:20] + [
        {"time": float(ev["time"]), "beat": ((ev["beat"]) % 4) + 1} for ev in perfect[20:]
    ]
    m_phase = evaluate_track(ref_b, ref_d, shifted, ref_beat_positions=ref_pos)
    assert m_phase["downbeat_phase_shift_rate"] > 0.2
    assert m_phase["phase_switches"] >= 1.0
