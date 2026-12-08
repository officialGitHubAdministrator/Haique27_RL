"""Evaluation metrics, response indicators, hierarchical aggregation, and Decision-7 selection."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from haique27_rl.envs.config import RAD2DEG


def compute_step_metrics(
    time_s: np.ndarray,
    omega_axis_deg_s: np.ndarray,
    step_amplitude_deg_s: float,
    *,
    step_start_s: float = 2.0,
    step_end_s: float = 3.0,
    min_hold_s: float = 0.10,
    dt: float = 0.01,
) -> dict[str, Any]:
    """Compute generalized bidirectional settling time and overshoot over a step plateau.

    - Overshoot (%): 100 * max(0, (max(sign(A) * omega) - |A|) / |A|)
    - Settling band: +/- max(2.0 deg/s, 0.10 * |A|) (exactly +/-2 deg/s for +/-20 deg/s steps)
    - Settling time: earliest t in [step_start_s, step_end_s) such that |omega - A| <= band
      continuously from t until the end of the plateau, spanning at least min_hold_s.
    """
    abs_amp = abs(float(step_amplitude_deg_s))
    if abs_amp < 1.0e-6:
        return {
            "settling_time_s": float("nan"),
            "settled": False,
            "overshoot_pct": float("nan"),
            "settling_band_deg_s": float("nan"),
        }

    mask = (time_s >= step_start_s - 1.0e-9) & (time_s < step_end_s - 1.0e-9)
    t_win = time_s[mask]
    w_win = omega_axis_deg_s[mask]
    expected_min_samples = max(1, int(round(min_hold_s / dt)))

    # Incomplete plateau window (e.g. episode failed before plateau ended)
    if t_win.size < expected_min_samples or (t_win[-1] + dt) < (step_end_s - 0.5 * dt):
        return {
            "settling_time_s": float("nan"),
            "settled": False,
            "overshoot_pct": float("nan"),
            "settling_band_deg_s": max(2.0, 0.10 * abs_amp),
        }

    sign = 1.0 if step_amplitude_deg_s > 0.0 else -1.0
    signed_resp = sign * w_win
    peak_along = float(np.max(signed_resp))
    overshoot_pct = 100.0 * max(0.0, (peak_along - abs_amp) / abs_amp)

    band = max(2.0, 0.10 * abs_amp)
    in_band = np.abs(w_win - step_amplitude_deg_s) <= band

    # Find earliest index i such that in_band[i:] are ALL True and duration >= min_hold_s
    settling_time = float("nan")
    settled = False
    if bool(in_band[-1]):
        # Walk backwards from end to find start of final contiguous True suffix
        first_true = len(in_band) - 1
        while first_true > 0 and bool(in_band[first_true - 1]):
            first_true -= 1
        hold_duration = float((t_win[-1] - t_win[first_true]) + dt)
        if hold_duration >= min_hold_s - 1.0e-9:
            settling_time = float(t_win[first_true] - step_start_s)
            settled = True

    return {
        "settling_time_s": settling_time,
        "settled": settled,
        "overshoot_pct": overshoot_pct,
        "settling_band_deg_s": band,
    }


def compute_disturbance_recovery(
    time_s: np.ndarray,
    omega_deg_s: np.ndarray,
    *,
    pulse_start_s: float = 2.0,
    pulse_end_s: float = 2.1,
    window_end_s: float = 4.0,
    band_deg_s: float = 5.0,
    hold_s: float = 0.10,
    dt: float = 0.01,
) -> dict[str, Any]:
    """Compute S6 recovery time, peak deviation, and exceeded-band status."""
    full_mask = (time_s >= pulse_start_s - 1.0e-9) & (time_s < window_end_s - 1.0e-9)
    rec_mask = (time_s >= pulse_end_s - 1.0e-9) & (time_s < window_end_s - 1.0e-9)

    w_full = omega_deg_s[full_mask]
    t_rec = time_s[rec_mask]
    w_rec = omega_deg_s[rec_mask]

    min_hold_samples = max(1, int(round(hold_s / dt)))
    if w_full.size == 0 or t_rec.size < min_hold_samples:
        return {
            "recovery_time_s": float("nan"),
            "recovered": False,
            "peak_dev_deg_s": float("nan"),
            "exceeded_band": False,
        }

    peak_dev = float(np.max(np.abs(w_full)))
    exceeded = bool(peak_dev > band_deg_s)

    # Check if trajectory stayed within +/- band throughout recovery window
    in_band = np.all(np.abs(w_rec) <= band_deg_s, axis=-1)
    if not exceeded and bool(np.all(in_band[:min_hold_samples])):
        return {
            "recovery_time_s": 0.0,
            "recovered": True,
            "peak_dev_deg_s": peak_dev,
            "exceeded_band": False,
        }

    # Find earliest index i where in_band[i : i + min_hold_samples] are all True
    recovery_time = float("nan")
    recovered = False
    n = len(in_band)
    for i in range(0, n - min_hold_samples + 1):
        if bool(np.all(in_band[i : i + min_hold_samples])):
            recovery_time = float(t_rec[i] - pulse_end_s)
            recovered = True
            break

    return {
        "recovery_time_s": recovery_time,
        "recovered": recovered,
        "peak_dev_deg_s": peak_dev,
        "exceeded_band": exceeded,
    }


