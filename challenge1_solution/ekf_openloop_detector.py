"""
Open-loop (propagate-only) EKF-style innovation detector -- a direct,
faithful implementation of the "freeze a baseline at window start, then
progressively compare prediction error from start to end of a sufficiently
long window" idea, built properly instead of the way the earlier open-loop
GRU rollout attempted it.

WHY THIS IS DIFFERENT FROM A STANDARD EKF (important, stated plainly)
---------------------------------------------------------------------------
A textbook EKF CONTINUOUSLY corrects: every new GPS fix updates the filter's
internal state estimate. That means a standard EKF re-anchors to the latest
GPS exactly the way GRU's single-step prediction does -- a slow GPS drift
would pull a standard EKF's own corrected state along with it, just
smoothed differently. THIS detector deliberately skips the correction step
for the whole window: it seeds once from the last trusted GPS fix, then
propagates state AND covariance via the IMU process model ONLY, never
touching GPS again until comparison time. That is what makes it the actual
implementation of the suggestion, not a standard EKF.

WHY THIS IS DIFFERENT FROM dead_reckoning_cusum_detector.py
---------------------------------------------------------------------------
Same point-estimate mechanization (reuses dead_reckoning.py's exact
strapdown integration, unchanged), but two real upgrades:
  1. PROPER COVARIANCE PROPAGATION (P_{k+1} = F P_k F^T + Q, discretized
     white-noise-acceleration model) instead of a fixed re-anchor-every-2s
     window with an ad-hoc CUSUM margin. The comparison statistic is a
     Mahalanobis distance -- the innovation normalized by its OWN properly
     grown uncertainty -- not a raw meters threshold.
  2. MULTIPLE comparison points within one long, un-reset window (matching
     "progressively comparing... between start and end"), not a single
     2s-then-reset cycle.

WHAT'S STILL A SIMPLIFICATION, STATED PLAINLY
---------------------------------------------------------------------------
Heading (psi) is still integrated deterministically from gyro alone (same
as dead_reckoning.py), not carried as part of the filter's own uncertainty
state -- a full EKF would also track heading uncertainty and its coupling
into position/velocity. Process noise (accelerometer PSD) is a single
empirically-estimated constant across the whole flight, not re-estimated
per flight phase. Both are reasonable, stated simplifications, not hidden
ones -- same convention as every other detector this project has built.
"""
import math
from dataclasses import dataclass, field
from typing import List, Tuple

import numpy as np
import pandas as pd

from dead_reckoning import latlon_to_local_en

DT_MAX = 1.0  # same stale-sample guard dead_reckoning.py uses


@dataclass
class OpenLoopCheckpoint:
    t_us: int
    horizon_s: float
    mahalanobis_sq: float
    raw_error_m: float


@dataclass
class OpenLoopWindowResult:
    start_time_us: int
    checkpoints: List[OpenLoopCheckpoint] = field(default_factory=list)


def _discretized_q(accel_noise_std: float, dt: float) -> np.ndarray:
    """Standard discretized white-noise-acceleration process noise, for
    state [east, north, v_east, v_north]. Textbook form (e.g. Bar-Shalom),
    applied independently per axis (no east/north cross-coupling in Q)."""
    q = accel_noise_std ** 2
    q_pp = q * dt ** 3 / 3
    q_pv = q * dt ** 2 / 2
    q_vv = q * dt
    return np.array([
        [q_pp, 0, q_pv, 0],
        [0, q_pp, 0, q_pv],
        [q_pv, 0, q_vv, 0],
        [0, q_pv, 0, q_vv],
    ])


def estimate_accel_noise_std(imu_df: pd.DataFrame) -> float:
    """Empirical accelerometer noise estimate: std of consecutive-sample
    differences in AccX/AccY across the whole log. A simplification (not
    restricted to calm-only segments), stated plainly -- see module docstring."""
    diffs = np.concatenate([
        imu_df["AccX"].diff().dropna().to_numpy(),
        imu_df["AccY"].diff().dropna().to_numpy(),
    ])
    return float(np.std(diffs)) / math.sqrt(2)  # std of a difference of two iid samples is sigma*sqrt(2)


def openloop_ekf_window(
    gps_df: pd.DataFrame, imu_df: pd.DataFrame, start_time_us: int,
    horizon_s: float, num_checkpoints: int, accel_noise_std: float,
    pos_var0: float = 9.0, vel_var0: float = 1.0,
) -> OpenLoopWindowResult:
    """Seed once from the last good GPS fix before start_time_us, then
    propagate state+covariance via IMU ONLY (no GPS correction) out to
    horizon_s, comparing against real GPS at num_checkpoints evenly-spaced
    points along the way."""
    good = gps_df[gps_df["Status"] >= 3]
    gps_before = good[good["TimeUS"] <= start_time_us].iloc[-1]
    ref_lat, ref_lon = gps_before["Lat"], gps_before["Lng"]

    speed = float(gps_before["Spd"])
    psi = math.radians(float(gps_before["GCrs"]))
    east, north = 0.0, 0.0
    v_east, v_north = speed * math.sin(psi), speed * math.cos(psi)
    P = np.diag([pos_var0, pos_var0, vel_var0, vel_var0])

    end_time_us = start_time_us + int(horizon_s * 1e6)
    checkpoint_times = [start_time_us + int(horizon_s * (i + 1) / num_checkpoints * 1e6)
                         for i in range(num_checkpoints)]

    # small buffer past end_time_us: the LAST checkpoint sits exactly at the
    # window boundary, and no real IMU sample lands on that exact
    # microsecond, so without this buffer the final checkpoint can never
    # actually trigger (found by checking: 0/40 windows ever reached it)
    imu_win = imu_df[(imu_df["TimeUS"] >= start_time_us)
                      & (imu_df["TimeUS"] <= end_time_us + 1_000_000)].sort_values("TimeUS")
    times = imu_win["TimeUS"].to_numpy()
    times_s = times / 1e6
    gyr_z = imu_win["GyrZ"].to_numpy()
    acc_x = imu_win["AccX"].to_numpy()
    acc_y = imu_win["AccY"].to_numpy()

    result = OpenLoopWindowResult(start_time_us=start_time_us)
    cp_idx = 0

    for i in range(1, len(times_s)):
        dt = times_s[i] - times_s[i - 1]
        if dt <= 0 or dt > DT_MAX:
            continue
        psi += gyr_z[i] * dt
        a_east = acc_x[i] * math.sin(psi) + acc_y[i] * math.cos(psi)
        a_north = acc_x[i] * math.cos(psi) - acc_y[i] * math.sin(psi)

        # point-estimate propagation (identical math to dead_reckoning.py)
        v_east += a_east * dt
        v_north += a_north * dt
        east += v_east * dt
        north += v_north * dt

        # covariance propagation: P = F P F^T + Q
        F = np.array([[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]])
        Q = _discretized_q(accel_noise_std, dt)
        P = F @ P @ F.T + Q

        # checkpoint reached? compare against real GPS near this time
        while cp_idx < len(checkpoint_times) and times[i] >= checkpoint_times[cp_idx]:
            good_near = good[good["TimeUS"] >= checkpoint_times[cp_idx]]
            if len(good_near) == 0:
                cp_idx += 1
                continue
            real_row = good_near.iloc[0]
            true_east, true_north = latlon_to_local_en(real_row["Lat"], real_row["Lng"], ref_lat, ref_lon)
            innovation = np.array([true_east - east, true_north - north])
            P_pos = P[:2, :2]
            try:
                maha_sq = float(innovation @ np.linalg.inv(P_pos) @ innovation)
            except np.linalg.LinAlgError:
                maha_sq = float("nan")
            result.checkpoints.append(OpenLoopCheckpoint(
                t_us=int(times[i]), horizon_s=horizon_s * (cp_idx + 1) / num_checkpoints,
                mahalanobis_sq=maha_sq, raw_error_m=float(np.hypot(*innovation)),
            ))
            cp_idx += 1

    return result
