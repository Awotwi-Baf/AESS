"""
Dead-reckoning CUSUM divergence detector -- a non-neural-network alternative
to the LSTM/GRU sensor validator, built specifically to test whether a
physics-based mechanism can catch the gradual-drift spoofing that both
sequence models (gps_sensor_validator.py) were proven blind to.

WHY THIS IS A DIFFERENT MECHANISM, NOT JUST A DIFFERENT MODEL
----------------------------------------------------------------
The LSTM/GRU predict the next GPS+IMU state FROM recent GPS+IMU history --
so a slowly, smoothly drifting GPS feed is already baked into the model's
own input context, and extrapolating a smooth trend from a smooth trend
looks locally normal. That blind spot survives any choice of recurrent
architecture (see models/gru_model.py's docstring).

This detector's prediction of where the vehicle is comes ONLY from the IMU
(accelerometer + gyro), via dead_reckon_window() from dead_reckoning.py --
GPS is never part of the predictor's input, only what it's checked against.
A spoofed GPS feed cannot bias a predictor that never reads GPS. Each
short-horizon (2s) dead-reckoning step re-anchors from the most recent GPS
fix (as dead_reckoning.py already does for its mitigation use case), so a
single step only ever sees the LOCAL drift increment over 2s -- usually too
small to clear a per-step threshold on its own. The CUSUM (cumulative sum)
statistic is what makes a small-but-persistent per-step excess detectable:
real sensor noise random-walks around zero, but a systematic drift adds the
same small excess every step, which a running sum accumulates linearly
while noise only accumulates as its square root -- the classic
change-point-detection argument for why CUSUM beats single-window checks
for slow drifts.

CALIBRATION: median + MAD of per-step dead-reckoning divergence on a clean
calibration flight (same unsupervised, no-attack-labels philosophy as every
other detector in this project), then the CUSUM threshold is calibrated to
the worst cumulative value observed during that same clean run (same
"worst normal case + margin" convention jamming_detector.py uses, for the
same reason: a MAD-based threshold on a quantized/already-noisy per-step
statistic is the wrong tool here too).

LIMITATION, STATED PLAINLY: the per-step horizon (2s) is the one
dead_reckoning.py's own validation found still beats a freeze-position
baseline (6.2m vs 10.5m mean error); past that, IMU drift itself grows
faster than attacker-induced drift might, so this mechanism is only
expected to work for drift *rates* within roughly that regime, not an
arbitrarily slow attack spread over an arbitrarily long mission.
"""
import math
from dataclasses import dataclass, field
from typing import List

import numpy as np
import pandas as pd

from dead_reckoning import dead_reckon_window

STEP_S = 2.0  # dead_reckoning.py's own validated horizon where DR beats freeze-baseline


@dataclass
class CusumResult:
    step_times_s: np.ndarray
    step_divergence_m: np.ndarray
    cusum: np.ndarray
    is_flagged: np.ndarray
    num_steps: int
    flagged_indices: List[int] = field(default_factory=list)


class DeadReckoningCusumDetector:
    def __init__(self, step_s: float = STEP_S, slack_k: float = 0.5, margin_frac: float = 0.10):
        """Default slack_k=0.5: the larger of the two settings (0.25, 0.5)
        found in eval_dead_reckoning_cusum.py's sweep to produce ZERO false
        alarms on held-out clean flight data -- chosen over 0.25 for its
        smaller, tighter threshold (more sensitive) while still clean;
        slack_k=1.0 false-alarms on clean data, slack_k=2.0 degenerates the
        threshold to 0. See that script for the full sweep and why."""
        """
        step_s: horizon of each individual dead-reckoning check (seconds)
        slack_k: the CUSUM reference/slack value is set to
           (calib_median + slack_k * calib_mad) -- the standard CUSUM
           recipe sets this just above the in-control mean so ordinary
           noise doesn't accumulate a false trend, while a persistent
           attack-induced excess still clears it most steps. NOTE: an
           earlier version of this detector used slack = k * 1.4826 * MAD
           with k=4 (this project's usual outlier-rejection scale for a
           THRESHOLD) -- that is the wrong role for a CUSUM slack and
           produced a degenerate, always-zero calibration (slack so large
           no normal OR attack step ever cleared it). slack_k is a small
           multiplier on top of the median, not a replacement threshold
           scale; the actual decision threshold is calibrated separately
           below, same "worst normal case + margin" convention as
           jamming_detector.py.
        margin_frac: extra safety margin added on top of the worst
           normal-flight cumulative value observed during calibration
        """
        self.step_s = step_s
        self.slack_k = slack_k
        self.margin_frac = margin_frac
        self.calib_median = None
        self.calib_mad = None
        self.threshold = None

    def _step_divergences(self, gps_df: pd.DataFrame, imu_df: pd.DataFrame) -> np.ndarray:
        good = gps_df[gps_df["Status"] >= 3]
        t_min, t_max = good["TimeUS"].min(), good["TimeUS"].max()
        step_us = int(self.step_s * 1e6)
        divergences = []
        t = t_min
        while t + step_us <= t_max:
            try:
                r = dead_reckon_window(gps_df, imu_df, t, t + step_us)
                divergences.append(r.position_error_m)
            except (IndexError, KeyError):
                pass  # no good fix available right at this boundary -- skip this step
            t += step_us
        return np.array(divergences)

    def calibrate(self, gps_file: str, imu_file: str) -> float:
        gps_df, imu_df = pd.read_csv(gps_file), pd.read_csv(imu_file)
        divergences = self._step_divergences(gps_df, imu_df)
        self.calib_median = float(np.median(divergences))
        self.calib_mad = float(np.median(np.abs(divergences - self.calib_median))) or 1e-6

        # Calibrate the CUSUM threshold to the worst cumulative value this
        # same clean run ever reaches -- same "worst normal case + margin"
        # convention as jamming_detector.py, for the same reason (a
        # MAD-scaled threshold on top of an already-noisy per-step
        # statistic over-triggers on real background noise).
        slack = self.calib_median + self.slack_k * self.calib_mad
        cusum = np.zeros(len(divergences))
        running = 0.0
        for i, d in enumerate(divergences):
            running = max(0.0, running + (d - slack))
            cusum[i] = running
        worst = float(cusum.max()) if len(cusum) else 0.0
        self.threshold = worst * (1.0 + self.margin_frac)
        return self.threshold

    def score(self, gps_file: str, imu_file: str) -> CusumResult:
        if self.threshold is None:
            raise RuntimeError("Call calibrate(...) before score(...).")
        gps_df, imu_df = pd.read_csv(gps_file), pd.read_csv(imu_file)
        divergences = self._step_divergences(gps_df, imu_df)

        slack = self.calib_median + self.slack_k * self.calib_mad
        cusum = np.zeros(len(divergences))
        running = 0.0
        for i, d in enumerate(divergences):
            running = max(0.0, running + (d - slack))
            cusum[i] = running

        flagged = cusum > self.threshold
        return CusumResult(
            step_times_s=np.arange(len(divergences)) * self.step_s,
            step_divergence_m=divergences,
            cusum=cusum,
            is_flagged=flagged,
            num_steps=len(divergences),
            flagged_indices=np.where(flagged)[0].tolist(),
        )
