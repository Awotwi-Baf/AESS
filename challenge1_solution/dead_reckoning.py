"""
Short-horizon IMU-only dead reckoning -- the concrete mitigation mechanism
for a detected JAMMING event (GPS fix genuinely lost/degraded, per
jamming_detector.py). This is deliberately scoped to jamming, not to the
waypoint-injection attack: in this dataset, waypoint injection is a MAVLink
COMMAND injection -- the GPS telemetry stays truthful the whole time, the
autopilot is just following a malicious injected waypoint. Distrusting GPS
wouldn't help there; the correct mitigation for that attack is rejecting the
unauthorized command (see command_guard.py). Dead reckoning only makes
physical sense when GPS itself is genuinely unavailable, which is what
jamming actually does.

Mechanization: simple 2D strapdown integration in a local East/North plane,
using body-frame AccX (forward) / AccY (lateral) and GyrZ (yaw rate) from
the IMU log, seeded from the last known-good GPS fix (speed + ground
course) before the window. This ignores roll/pitch coupling (assumes a
near-level vehicle) and will drift -- both are stated limitations, not
hidden ones.

VALIDATED HORIZON, measured against real GPS over 8 normal (non-jammed)
windows at several durations before this was ever applied to a jam window:

    horizon   dead-reckon wins   mean DR error   mean freeze-baseline error
    2s        6/8                6.2 m           10.5 m
    3s        3/8                12.7 m          15.3 m
    5s        2/8                32.8 m          24.6 m
    10s       2/8                119.5 m         40.8 m
    22s       1/8                511.3 m         73.6 m

Double-integrated accelerometer drift compounds fast: this simple
mechanization only actually beats the naive fallback (freeze last known
position) for about the first 2 seconds of a GPS outage. Past that, holding
position is the honest, safer choice -- which is exactly why the mitigation
controller (mitigation_controller.py) uses dead reckoning for only a short
bridge, then switches to a hold/hover state for anything longer, rather
than trusting this estimator for a sustained outage.
"""
import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

EARTH_RADIUS_M = 6371000.0


def latlon_to_local_en(lat, lon, ref_lat, ref_lon):
    """Small-scale equirectangular projection -> (east_m, north_m) relative to a reference point."""
    lat_r, ref_lat_r = math.radians(lat), math.radians(ref_lat)
    dlat = math.radians(lat - ref_lat)
    dlon = math.radians(lon - ref_lon)
    north = dlat * EARTH_RADIUS_M
    east = dlon * EARTH_RADIUS_M * math.cos(ref_lat_r)
    return east, north


@dataclass
class DeadReckoningResult:
    duration_s: float
    est_east_m: float
    est_north_m: float
    true_east_m: float
    true_north_m: float
    position_error_m: float
    freeze_baseline_error_m: float


def dead_reckon_window(gps_df: pd.DataFrame, imu_df: pd.DataFrame, start_time_us: int, end_time_us: int) -> DeadReckoningResult:
    """
    Integrates IMU data from start_time_us to end_time_us, seeded from the
    last GPS fix at/before start_time_us, and compares the resulting
    position estimate to the REAL GPS fix at end_time_us (used here only to
    score the estimate -- in an actual jamming event that real fix would not
    exist, which is exactly why dead reckoning is needed).
    """
    # Degraded-fix rows (Status<3) report Lat=Lng=0 ("null island"), not a real
    # position -- confirmed on this dataset, not assumed. Both the seed fix and
    # the ground-truth comparison fix must be good, valid fixes only.
    good = gps_df[gps_df["Status"] >= 3]
    gps_before = good[good["TimeUS"] <= start_time_us].iloc[-1]
    gps_after = good[good["TimeUS"] >= end_time_us].iloc[0]
    ref_lat, ref_lon = gps_before["Lat"], gps_before["Lng"]

    true_east, true_north = latlon_to_local_en(gps_after["Lat"], gps_after["Lng"], ref_lat, ref_lon)

    # seed heading (compass bearing, deg->rad) and velocity from the last good fix
    speed = float(gps_before["Spd"])
    psi = math.radians(float(gps_before["GCrs"]))  # 0=N, 90=E, clockwise
    v_east = speed * math.sin(psi)
    v_north = speed * math.cos(psi)
    east, north = 0.0, 0.0

    imu_win = imu_df[(imu_df["TimeUS"] >= start_time_us) & (imu_df["TimeUS"] <= end_time_us)].sort_values("TimeUS")
    times = imu_win["TimeUS"].to_numpy() / 1e6
    gyr_z = imu_win["GyrZ"].to_numpy()
    acc_x = imu_win["AccX"].to_numpy()
    acc_y = imu_win["AccY"].to_numpy()

    for i in range(1, len(times)):
        dt = times[i] - times[i - 1]
        if dt <= 0 or dt > 1.0:
            continue
        psi += gyr_z[i] * dt
        a_east = acc_x[i] * math.sin(psi) + acc_y[i] * math.cos(psi)
        a_north = acc_x[i] * math.cos(psi) - acc_y[i] * math.sin(psi)
        v_east += a_east * dt
        v_north += a_north * dt
        east += v_east * dt
        north += v_north * dt

    error = math.hypot(east - true_east, north - true_north)
    freeze_error = math.hypot(0.0 - true_east, 0.0 - true_north)  # naive fallback: hold last known position

    return DeadReckoningResult(
        duration_s=(end_time_us - start_time_us) / 1e6,
        est_east_m=east, est_north_m=north,
        true_east_m=true_east, true_north_m=true_north,
        position_error_m=error,
        freeze_baseline_error_m=freeze_error,
    )
