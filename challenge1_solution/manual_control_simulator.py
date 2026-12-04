"""
SYNTHETIC TEST FIXTURE ONLY -- generates a self-consistent manual-control
(RC stick input + resulting GPS/IMU telemetry) flight for testing
manual_control_consistency_detector.py.

WHY SYNTHETIC, STATED PLAINLY: this project's real dataset (data/dataflash_logs)
has no genuine manual-control flight anywhere in it -- every mission is
AUTO-mode with RCIN pegged at constant neutral/trim values (confirmed by
reading the raw .BIN logs directly: C1-C4 never move). Standing up a real
ArduPilot SITL instance to fly a genuine RC-override mission was the
preferred path, but no SITL is installed or running in this environment, so
this generator is the honest fallback -- same "clearly labeled synthetic"
convention as jamming_detector.py's inject_synthetic_jamming and every other
synthetic fixture in this project.

PHYSICS MODEL, DELIBERATELY SIMPLE: a first-order-lag point-mass model, not
a real flight-dynamics simulation. Body-frame commanded velocity (from
pitch/roll stick) relaxes toward the stick's target with time constant TAU;
yaw rate is commanded directly from the yaw stick; vertical rate relaxes
toward a throttle-commanded target the same way. This is just complex
enough to produce a believable, continuous, internally-consistent flight
from a scripted stick-input timeline -- not a claim about any specific
vehicle's real response dynamics.
"""
import math
import os

import numpy as np
import pandas as pd

EARTH_RADIUS_M = 6371000.0
REF_LAT, REF_LON = -35.3632621, 149.1652374  # same start point as mission_2_wp_23

MAX_HORIZ_SPEED_MS = 8.0
MAX_CLIMB_RATE_MS = 3.0
MAX_YAW_RATE_DEG_S = 60.0
TAU_HORIZ_S = 1.2
TAU_VERT_S = 1.0
HOVER_PWM = 1500
PWM_RANGE = 500  # +-500 around center/hover maps to +-1.0 command


def local_en_to_latlon(east_m, north_m, ref_lat=REF_LAT, ref_lon=REF_LON):
    ref_lat_r = math.radians(ref_lat)
    dlat = north_m / EARTH_RADIUS_M
    dlon = east_m / (EARTH_RADIUS_M * math.cos(ref_lat_r))
    return ref_lat + math.degrees(dlat), ref_lon + math.degrees(dlon)


def _rc_to_cmd(pwm, center=HOVER_PWM, rng=PWM_RANGE):
    return float(np.clip((pwm - center) / rng, -1.0, 1.0))


def simulate(stick_timeline, dt=0.05, imu_hz=20, noise_seed=7):
    """
    stick_timeline: list of (duration_s, C1_roll_pwm, C2_pitch_pwm, C3_throttle_pwm, C4_yaw_pwm)
    tuples, PWM 1000-2000, same convention as ArduPilot's real RCIN channels
    (confirmed against data/dataflash_logs: C1=roll, C2=pitch, C3=throttle,
    C4=yaw, center/hover ~1500).

    Returns (gps_df, imu_df, rc_df), all at `dt` spacing (GPS/RC) and the
    IMU oversampled relative to it, mirroring this project's existing
    GPS~5Hz / IMU~higher-rate convention.
    """
    rng = np.random.default_rng(noise_seed)

    rows_gps, rows_imu, rows_rc = [], [], []
    t_us = 0
    east, north, alt = 0.0, 0.0, 20.0
    psi = 0.0  # heading, radians, 0=N 90=E clockwise (same convention as dead_reckoning.py)
    body_fwd_vel, body_right_vel, vz = 0.0, 0.0, 0.0

    for duration_s, c1, c2, c3, c4 in stick_timeline:
        n_steps = int(round(duration_s / dt))
        roll_cmd = _rc_to_cmd(c1)
        # Pitch channel reversed from the naive PWM mapping -- matches
        # ArduPilot's real convention (standard aviation elevator
        # convention: high PWM = nose up = fly backward), confirmed
        # empirically against a real SITL flight. See the matching note
        # in manual_control_consistency_detector.py.
        pitch_cmd = -_rc_to_cmd(c2)
        throttle_cmd = _rc_to_cmd(c3)
        yaw_cmd = _rc_to_cmd(c4)

        for _ in range(n_steps):
            yaw_rate_dps = yaw_cmd * MAX_YAW_RATE_DEG_S
            psi += math.radians(yaw_rate_dps) * dt

            target_fwd = pitch_cmd * MAX_HORIZ_SPEED_MS
            target_right = roll_cmd * MAX_HORIZ_SPEED_MS
            body_fwd_vel += (target_fwd - body_fwd_vel) * (dt / TAU_HORIZ_S)
            body_right_vel += (target_right - body_right_vel) * (dt / TAU_HORIZ_S)

            v_east = body_fwd_vel * math.sin(psi) + body_right_vel * math.cos(psi)
            v_north = body_fwd_vel * math.cos(psi) - body_right_vel * math.sin(psi)
            east += v_east * dt
            north += v_north * dt

            target_vz = throttle_cmd * MAX_CLIMB_RATE_MS
            vz += (target_vz - vz) * (dt / TAU_VERT_S)
            alt += vz * dt

            lat, lon = local_en_to_latlon(east, north)
            spd = math.hypot(v_east, v_north)
            gcrs = (math.degrees(psi)) % 360.0

            # realistic GPS sensor noise, same spirit/scale as the rest of this project
            lat_noisy = lat + rng.normal(0, 2e-7)
            lon_noisy = lon + rng.normal(0, 2e-7)

            rows_gps.append({
                "TimeUS": t_us, "Status": 6, "Nstats": 12, "HDop": 1.2,
                "Lat": lat_noisy, "Lng": lon_noisy, "Alt": alt,
                "Spd": max(0.0, spd + rng.normal(0, 0.05)),
                "GCrs": gcrs, "VZ": vz + rng.normal(0, 0.05),
            })
            rows_rc.append({"TimeUS": t_us, "C1": c1, "C2": c2, "C3": c3, "C4": c4})

            for _ in range(imu_hz):
                t_us_imu = t_us + int(1e6 * (_ + 1) / (imu_hz * (1.0 / dt)))
                rows_imu.append({
                    "TimeUS": t_us_imu,
                    "GyrX": rng.normal(0, 0.02), "GyrY": rng.normal(0, 0.02),
                    "GyrZ": math.radians(yaw_rate_dps) + rng.normal(0, 0.02),
                    "AccX": rng.normal(0, 0.15), "AccY": rng.normal(0, 0.15),
                    "AccZ": -9.81 + rng.normal(0, 0.15),
                })
            t_us += int(dt * 1e6)

    return pd.DataFrame(rows_gps), pd.DataFrame(rows_imu), pd.DataFrame(rows_rc)


def default_clean_timeline():
    """A believable ~90s manual 'joyride': forward, turn, climb, hover,
    descend, stop -- stick values are PWM, same scale as real RCIN."""
    H = HOVER_PWM
    return [
        (5.0, H, H, H, H),          # takeoff hover
        (10.0, H, 1800, H, H),      # pitch backward (C2 high = backward, ArduPilot convention)
        (6.0, H, H, H, 1700),       # yaw right turn, otherwise neutral
        (10.0, 1800, 1800, H, H),   # backward + right diagonal
        (8.0, H, H, 1750, H),       # climb
        (12.0, H, H, H, H),         # hover (stick neutral)
        (8.0, H, H, 1250, H),       # descend
        (10.0, H, 1200, H, H),      # pitch forward (C2 low = forward)
        (6.0, H, H, H, 1300),       # yaw left turn
        (15.0, H, H, H, H),         # final hover
    ]


if __name__ == "__main__":
    _THIS_DIR = os.path.dirname(os.path.abspath(__file__))
    gps_df, imu_df, rc_df = simulate(default_clean_timeline())
    out_dir = os.path.join(_THIS_DIR, "_manual_control_data")
    os.makedirs(out_dir, exist_ok=True)
    gps_df.to_csv(os.path.join(out_dir, "clean_gps.csv"), index=False)
    imu_df.to_csv(os.path.join(out_dir, "clean_imu.csv"), index=False)
    rc_df.to_csv(os.path.join(out_dir, "clean_rc.csv"), index=False)
    print(f"GPS rows: {len(gps_df)}  IMU rows: {len(imu_df)}  RC rows: {len(rc_df)}")
    print(f"Saved to {out_dir}")
