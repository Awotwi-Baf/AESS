# -*- coding: utf-8 -*-
"""
Tello adaptation of challenge1_solution/gps_sensor_validator.py.

WHY THIS IS A REWRITE, NOT A PORT
----------------------------------
The original validator is an FL-trained LSTM that predicts next-state
GPS+IMU and flags large residuals as candidate GNSS spoofing. The Tello
has no GPS, so there is nothing in its telemetry with that feature schema
to feed the trained model, and no GNSS to spoof in the first place.

WHAT'S PRESERVED
----------------
The *design philosophy* from the project's own stated approach: lightweight,
real-time, calibrated purely on normal-flight statistics (median + k*MAD,
no attack labels needed) -- same calibration method the original jamming
detector uses, applied here to the sensor set Tello actually exposes:
attitude (pitch/roll/yaw), body velocity (vgx/vgy/vgz), the two independent
height sources (tof = raw rangefinder, h = firmware-fused height/baro), and
acceleration (agx/agy/agz).

TWO DETECTION MECHANISMS
-------------------------
1. Per-feature robust z-score: flags any single feature moving further from
   its calibrated normal range than expected -- catches gross anomalies.
2. Fusion-consistency check (tof vs. h): this is the direct analogue of an
   EKF innovation check. Under normal flight the raw time-of-flight range
   and the firmware's fused height should track each other closely. A
   sensor-spoofing attack that manipulates the fused height estimate but
   can't also fake the independent ToF rangefinder produces exactly the
   kind of cross-sensor mismatch this check is built to catch -- the same
   principle as comparing GPS position against IMU dead-reckoning.
"""
from collections import deque
from dataclasses import dataclass

import numpy as np

from tello_state import TelloState

# Minimum realistic MAD per feature, reflecting the Tello's own reporting
# resolution/noise floor (pitch/roll/yaw/vgx/vgy/vgz/tof/h are reported as
# integers; a MAD of 0 over a calibration window is a sampling artifact of
# that quantization, not genuinely zero variability, and must not be
# treated as one -- an unrealistically tiny floor there turns the next
# +-1 count into a many-thousand-sigma "anomaly").
_MIN_MAD = {
    'pitch': 0.5, 'roll': 0.5, 'yaw': 0.5,
    'vgx': 1.0, 'vgy': 1.0, 'vgz': 1.0,
    'tof': 1.0, 'h': 1.0, 'baro': 0.02,
    'agx': 2.0, 'agy': 2.0, 'agz': 2.0,
}
_MIN_MAD_VEC = np.array([_MIN_MAD[name] for name in TelloState.FEATURE_NAMES])


@dataclass
class AnomalyResult:
    t: float
    zscore_flag: bool
    fusion_flag: bool
    max_feature: str
    max_zscore: float
    tof_h_residual: float

    @property
    def is_anomalous(self):
        return self.zscore_flag or self.fusion_flag


class StateAnomalyDetector:
    def __init__(self, k_zscore=6.0, k_fusion=4.0, calibration_window=50,
                 history_window=200):
        """
        k_zscore: median+k*MAD threshold per feature (robust z-score units)
        k_fusion: threshold (cm) for the tof/h fusion-consistency residual,
                  expressed as k * MAD of the calibrated residual
        calibration_window: min samples of normal flight before the
                  detector will flag anything (matches the "calibrated
                  purely on normal-traffic statistics" approach)
        """
        self.k_zscore = k_zscore
        self.k_fusion = k_fusion
        self.calibration_window = calibration_window
        self._calib_samples = []
        self._calib_residuals = []
        self.median = None
        self.mad = None
        self.residual_median = None
        self.residual_mad = None
        self.calibrated = False
        self.history = deque(maxlen=history_window)

    def _fusion_residual(self, s: TelloState) -> float:
        return s.h - s.tof

    def calibrate(self, s: TelloState):
        """Feed known-normal samples here before going live."""
        self._calib_samples.append(s.as_feature_vector())
        self._calib_residuals.append(self._fusion_residual(s))
        if len(self._calib_samples) >= self.calibration_window and not self.calibrated:
            self._finalize_calibration()

    def _finalize_calibration(self):
        X = np.array(self._calib_samples)
        self.median = np.median(X, axis=0)
        mad = np.median(np.abs(X - self.median), axis=0)
        self.mad = np.maximum(mad, _MIN_MAD_VEC)  # floor at realistic sensor resolution

        r = np.array(self._calib_residuals)
        self.residual_median = np.median(r)
        rmad = np.median(np.abs(r - self.residual_median))
        self.residual_mad = max(rmad, 1.5)  # tof and h are both integer cm
        self.calibrated = True

    def check(self, s: TelloState) -> AnomalyResult:
        if not self.calibrated:
            self.calibrate(s)
            return AnomalyResult(s.recv_time, False, False, '-', 0.0, 0.0)

        x = np.array(s.as_feature_vector())
        z = np.abs(x - self.median) / (1.4826 * self.mad)  # MAD -> robust sigma
        max_idx = int(np.argmax(z))
        max_z = float(z[max_idx])
        zscore_flag = max_z > self.k_zscore

        resid = self._fusion_residual(s)
        resid_z = abs(resid - self.residual_median) / (1.4826 * self.residual_mad)
        fusion_flag = resid_z > self.k_fusion

        result = AnomalyResult(
            t=s.recv_time,
            zscore_flag=zscore_flag,
            fusion_flag=fusion_flag,
            max_feature=TelloState.FEATURE_NAMES[max_idx],
            max_zscore=max_z,
            tof_h_residual=resid,
        )
        self.history.append(result)
        return result
