"""Tests for custom Numba Bar-Pointer DBN decoder and Qildo's 3 error modes."""

from __future__ import annotations

import numpy as np

from qildo_beats.config import DBNConfig
from qildo_beats.decoding.dbn import BarPointerDBN


def _synthesize_activations(
    duration_s: float,
    bpm: float,
    meter: int,
    start_s: float = 0.0,
    start_beat: int = 1,
    fps: float = 50.0,
    sigma_s: float = 0.02,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = int(round(duration_s * fps))
    t = np.arange(n, dtype=np.float64) / fps
    period = 60.0 / bpm
    beat_times = np.arange(start_s, duration_s - 0.1, period)

    b_prob = np.full(n, 0.01, dtype=np.float32)
    d_prob = np.full(n, 0.01, dtype=np.float32)
    rms = np.full(n, 0.0001, dtype=np.float32)
    rms[t >= max(0.0, start_s - 0.05)] = 0.25

    downbeats: list[float] = []
    beat_pos = start_beat - 1
    for bt in beat_times:
        b_prob = np.maximum(b_prob, 0.95 * np.exp(-0.5 * ((t - bt) / sigma_s) ** 2))
        if (beat_pos % meter) == 0:
            d_prob = np.maximum(d_prob, 0.92 * np.exp(-0.5 * ((t - bt) / sigma_s) ** 2))
            downbeats.append(float(bt))
        beat_pos += 1

    return b_prob, d_prob, rms, beat_times, np.asarray(downbeats, dtype=np.float64)


def test_dbn_decodes_4_4_and_3_4_accurately() -> None:
    dbn = BarPointerDBN(DBNConfig())

    for bpm, meter in ((120.0, 4), (96.0, 3)):
        b_p, d_p, rms, ref_b, ref_d = _synthesize_activations(
            duration_s=16.0, bpm=bpm, meter=meter, start_s=0.4
        )
        events = dbn.decode(b_p, d_p, rms_50fps=rms)
        assert len(events) >= len(ref_b) - 1

        est_b = np.array([e["time"] for e in events])
        est_d = np.array([e["time"] for e in events if e["beat"] == 1])
        # All interior reference beats should match within 35 ms.
        for rb in ref_b[1:-1]:
            assert np.min(np.abs(est_b - rb)) <= 0.035
        for rd in ref_d[1:-1]:
            assert np.min(np.abs(est_d - rd)) <= 0.04


def test_dbn_intro_pickup_after_silence_error1() -> None:
    """Error #1 stress test: 3.0s leading silence + anacrusis starting on beat 4."""
    dbn = BarPointerDBN(DBNConfig())
    b_p, d_p, rms, ref_b, ref_d = _synthesize_activations(
        duration_s=18.0, bpm=120.0, meter=4, start_s=3.0, start_beat=4
    )
    events = dbn.decode(b_p, d_p, rms_50fps=rms)
    est_b = np.array([e["time"] for e in events])
    est_d = np.array([e["time"] for e in events if e["beat"] == 1])

    # Must not place beats deep inside the 3s silence and must capture the pickup beat at 3.0s.
    assert est_b[0] >= 2.85
    assert abs(est_b[0] - 3.0) <= 0.05
    assert abs(est_d[0] - ref_d[0]) <= 0.05


def test_dbn_resists_mid_song_octave_jump_error2() -> None:
    """Error #2 stress test: spurious eighth-note peaks mid-song must not double tempo."""
    dbn = BarPointerDBN(DBNConfig())
    b_p, d_p, rms, ref_b, _ = _synthesize_activations(
        duration_s=20.0, bpm=100.0, meter=4, start_s=0.3
    )
    t = np.arange(len(b_p), dtype=np.float64) / 50.0
    # Inject strong offbeat (half-period) peaks between 6s and 12s.
    period = 60.0 / 100.0
    for bt in ref_b:
        if 6.0 <= bt <= 12.0:
            off_t = bt + 0.5 * period
            b_p = np.maximum(b_p, 0.80 * np.exp(-0.5 * ((t - off_t) / 0.02) ** 2))

    events = dbn.decode(b_p, d_p, rms_50fps=rms)
    est_b = np.array([e["time"] for e in events])
    ibis = np.diff(est_b)
    # Every IBI should stay close to 0.6s (100 BPM), never jumping down to 0.3s (200 BPM).
    assert np.all(ibis > 0.48)
    assert np.all(ibis < 0.72)


def test_dbn_maintains_downbeat_phase_under_noise_error3() -> None:
    """Error #3 stress test: noisy downbeat activations should keep beat=1 locked."""
    rng = np.random.default_rng(123)
    dbn = BarPointerDBN(DBNConfig())
    b_p, d_p, rms, _ref_b, ref_d = _synthesize_activations(
        duration_s=20.0, bpm=120.0, meter=4, start_s=0.5
    )
    # Add random noise spikes to downbeat probabilities.
    noise = rng.uniform(0.0, 0.25, size=d_p.shape).astype(np.float32)
    d_p = np.clip(d_p + noise, 0.0, 0.99)

    events = dbn.decode(b_p, d_p, rms_50fps=rms)
    est_d = np.array([e["time"] for e in events if e["beat"] == 1])
    matches = sum(1 for rd in ref_d if np.min(np.abs(est_d - rd)) <= 0.05)
    assert matches >= len(ref_d) - 1
