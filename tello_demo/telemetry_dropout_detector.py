# -*- coding: utf-8 -*-
"""
Tello adaptation of challenge1_solution/jamming_detector.py.

WHY THIS IS A REWRITE
----------------------
The original detector works from GPS fix-quality degradation (satellite
count / HDOP trending down), calibrated against the real background GPS
dropout rate rather than assuming a pristine baseline. The Tello has no
GPS fix-quality field at all -- there's nothing to degrade in that sense.

WHAT'S THE SAME MECHANISM, DIFFERENT SIGNAL
---------------------------------------------
GPS jamming is fundamentally a SIGNAL-DENIAL attack: the receiver stops
getting valid fixes. The direct Tello equivalent is the state-telemetry
link itself going quiet -- the UDP broadcast on port 8890 either stops
arriving or arrives late. This detector tracks inter-packet arrival gaps
exactly the way the original tracks fix-quality degradation: it flags a
"jam" when the gap between telemetry samples exceeds what normal Wi-Fi
jitter explains, and clears it the moment fresh telemetry resumes -- the
same onset/recovery shape as the GPS-jamming scenario in the main dataset.

A background-rate calibration step is included for the same reason the
original does it: normal Wi-Fi occasionally drops a UDP packet, and the
detector should be calibrated to that real background rate rather than
false-alarming on it.
"""
import time
from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass
class DropoutResult:
    t: float
    gap_s: float
    is_dropout: bool


class TelemetryDropoutDetector:
    def __init__(self, expected_hz=10.0, k=8.0, calibration_window=100):
        self.expected_period = 1.0 / expected_hz
        self.k = k
        self.calibration_window = calibration_window
        self._gaps = []
        self.gap_median = None
        self.gap_mad = None
        self.calibrated = False
        self._last_t = None
        self.dropout_active = False
        self.dropout_start = None

    def _finalize_calibration(self):
        g = np.array(self._gaps)
        self.gap_median = float(np.median(g))
        mad = float(np.median(np.abs(g - self.gap_median)))
        self.gap_mad = max(mad, 1e-3)
        self.calibrated = True

    def on_sample(self, t: float) -> DropoutResult:
        """Call once per RECEIVED telemetry sample (not called at all
        during a real dropout -- see on_tick for the missing-sample case)."""
        if self._last_t is None:
            self._last_t = t
            return DropoutResult(t, 0.0, False)

        gap = t - self._last_t
        self._last_t = t

        if not self.calibrated:
            self._gaps.append(gap)
            if len(self._gaps) >= self.calibration_window:
                self._finalize_calibration()
            return DropoutResult(t, gap, False)

        thresh = self.gap_median + self.k * 1.4826 * self.gap_mad
        was_active = self.dropout_active
        self.dropout_active = gap > thresh
        if self.dropout_active and not was_active:
            self.dropout_start = t - gap
        return DropoutResult(t, gap, self.dropout_active)

    def on_tick(self, now: float) -> DropoutResult:
        """Call from a wall-clock timer even when NO sample has arrived,
        so a total, ongoing dropout is detected immediately rather than
        waiting for telemetry to resume."""
        if self._last_t is None or not self.calibrated:
            return DropoutResult(now, 0.0, False)
        gap = now - self._last_t
        thresh = self.gap_median + self.k * 1.4826 * self.gap_mad
        self.dropout_active = gap > thresh
        return DropoutResult(now, gap, self.dropout_active)
