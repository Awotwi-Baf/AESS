"""
Test suggestion #1 from outside feedback: instead of (or alongside) adding
a SEPARATE physics-based detector, accumulate the GRU's OWN per-window
prediction residual over time (CUSUM-style), so a sequence of small,
individually-sub-threshold residuals can still trigger an alarm if they're
persistently elevated -- same statistical idea as
dead_reckoning_cusum_detector.py, applied here to the GRU residual itself
instead of to IMU-vs-GPS divergence.

DIRECT QUESTION THIS ANSWERS: does this close the 65m/74s gradual-drift gap
(eval_gru_vs_lstm.py's hardest case -- every individual window's residual
stayed below threshold, max 1.94 vs. 2.37) WITHOUT needing the separate
CUSUM-dead-reckoning or mission-plan detectors built this round? If yes,
a single enhanced GRU might be a simpler fix than the 3-detector fusion
system. If no, that's equally worth knowing -- it means the gap isn't
just "no single window crosses," it's "there's no small persistent excess
to accumulate in the first place."

Same honesty convention as the rest of this round: calibrated on normal-
flight residuals only (no attack labels), slack and threshold both
calibrated empirically, not assumed.
"""
import os
import sys
import json

import numpy as np
import pandas as pd
import torch  # noqa: F401

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_THIS_DIR)
_FL_TS_DIR = os.path.join(_REPO_ROOT, "fl-time-series")
sys.path.insert(0, _THIS_DIR)
sys.path.insert(0, _FL_TS_DIR)

from gps_sensor_validator import GPSSensorValidator, GPS_FEATURES  # noqa: E402
from models.gru_model import GRUModel  # noqa: E402

DATA = os.path.join(_REPO_ROOT, "data")
TRAIN_GPS = os.path.join(DATA, "waypoint_injection", "mission_2_wp_23_attack_add_wp_5_alt_0005_gps.csv")
TRAIN_IMU = os.path.join(DATA, "waypoint_injection", "mission_2_wp_23_attack_add_wp_5_alt_0005_imu.csv")
WP7_GPS = os.path.join(DATA, "waypoint_injection", "mission_2_wp_23_attack_add_wp_7_alt_0001_gps.csv")
WP7_IMU = os.path.join(DATA, "waypoint_injection", "mission_2_wp_23_attack_add_wp_7_alt_0001_imu.csv")
VAL_DIR = os.path.join(DATA, "validate", "gps-imu")

_GEN_DIR = os.path.join(_THIS_DIR, "_gru_cusum_eval_tmp")
os.makedirs(_GEN_DIR, exist_ok=True)

START_ROW, END_ROW = 1068, 1456


def clean_gps(path, out_path):
    df = pd.read_csv(path)
    bad = df["Status"] < 3
    for feat in GPS_FEATURES:
        df.loc[bad, feat] = np.nan
    df[GPS_FEATURES] = df[GPS_FEATURES].ffill().bfill()
    df.to_csv(out_path, index=False)


def inject_abrupt(gps_file, out_path, jump_row, offset_deg):
    df = pd.read_csv(gps_file).copy()
    df.loc[jump_row:, "Lat"] += offset_deg
    df.loc[jump_row:, "Lng"] += offset_deg
    df.to_csv(out_path, index=False)


def inject_gradual(gps_file, out_path, start_row, end_row, total_offset_deg):
    df = pd.read_csv(gps_file).copy()
    n_rows = max(1, end_row - start_row)
    deg_per_row = total_offset_deg / n_rows
    for k, row_i in enumerate(range(start_row, min(end_row, len(df)))):
        df.loc[row_i, "Lat"] += deg_per_row * k
        df.loc[row_i, "Lng"] += deg_per_row * k
    df.loc[end_row:, "Lat"] += total_offset_deg
    df.loc[end_row:, "Lng"] += total_offset_deg
    df.to_csv(out_path, index=False)


def fixed_normalization(validator, gps_file):
    df = pd.read_csv(gps_file)
    good = df[df["Status"] >= 3]
    means, stds = validator.feature_means.copy(), validator.feature_stds.copy()
    for i, feat in enumerate(GPS_FEATURES):
        means[i] = float(good[feat].mean())
        stds[i] = float(good[feat].std())
    return means, stds


def build_calibration_file():
    gps_parts = [pd.read_csv(os.path.join(VAL_DIR, f"gps_client_{i:03d}.csv")) for i in range(3)]
    imu_parts = [pd.read_csv(os.path.join(VAL_DIR, f"imu_client_{i:03d}.csv")) for i in range(3)]
    raw = os.path.join(_GEN_DIR, "calib_gps_raw.csv")
    pd.concat(gps_parts).sort_values("TimeUS").to_csv(raw, index=False)
    pd.concat(imu_parts).sort_values("TimeUS").to_csv(os.path.join(_GEN_DIR, "calib_imu.csv"), index=False)
    clean_gps(raw, os.path.join(_GEN_DIR, "calib_gps_clean.csv"))


def cusum_series(residuals, slack, reset_each_flight=True):
    cusum = np.zeros(len(residuals))
    running = 0.0
    for i, r in enumerate(residuals):
        running = max(0.0, running + (r - slack))
        cusum[i] = running
    return cusum


def main():
    print("Preparing data (same pipeline as eval_gru_vs_lstm.py)...")
    train_clean = os.path.join(_GEN_DIR, "train_gps_clean.csv")
    wp7_clean = os.path.join(_GEN_DIR, "wp7_gps_clean.csv")
    clean_gps(TRAIN_GPS, train_clean)
    clean_gps(WP7_GPS, wp7_clean)
    build_calibration_file()
    calib_clean = os.path.join(_GEN_DIR, "calib_gps_clean.csv")
    calib_imu = os.path.join(_GEN_DIR, "calib_imu.csv")

    abrupt_raw = os.path.join(_GEN_DIR, "wp7_abrupt_200m.csv")
    grad200_raw = os.path.join(_GEN_DIR, "wp7_grad200_74s.csv")
    grad65_raw = os.path.join(_GEN_DIR, "wp7_grad65_74s.csv")
    inject_abrupt(wp7_clean, abrupt_raw, START_ROW, 0.0018)
    inject_gradual(wp7_clean, grad200_raw, START_ROW, END_ROW, 0.0018)
    inject_gradual(wp7_clean, grad65_raw, START_ROW, END_ROW, 0.00058)

    print("Calibrating GRU (standard, per-window threshold -- same as eval_gru_vs_lstm.py)...")
    gru = GPSSensorValidator(checkpoint_path=os.path.join(_THIS_DIR, "checkpoints", "gru_regression_server_round_3.pt"),
                              model_cls=GRUModel)
    gru.fit_normalization(train_clean, TRAIN_IMU)
    gru.feature_means, gru.feature_stds = fixed_normalization(gru, train_clean)
    per_window_threshold = gru.calibrate(calib_clean, calib_imu, k=4.0)
    print(f"  per-window threshold={per_window_threshold:.4f} median={gru.calib_median:.4f} mad={gru.calib_mad:.4f}")

    # ---------- calibrate the CUSUM accumulator on the SAME calibration residuals ----------
    calib_residual, _, _ = gru._residuals(calib_clean, calib_imu)
    calib_median = float(np.median(calib_residual))
    calib_mad = float(np.median(np.abs(calib_residual - calib_median))) or 1e-6
    print(f"  calibration-residual median={calib_median:.4f} mad={calib_mad:.4f}")

    all_results = {}
    for slack_k in (0.25, 0.5, 1.0, 2.0):
        slack = calib_median + slack_k * calib_mad
        calib_cusum = cusum_series(calib_residual, slack)
        cusum_threshold = float(calib_cusum.max()) * 1.10  # same "worst normal + margin" convention as elsewhere
        print(f"\nslack_k={slack_k}: slack={slack:.4f}  cusum_threshold={cusum_threshold:.4f} "
              f"(worst normal cusum={calib_cusum.max():.4f})")

        results = {"slack_k": slack_k, "slack": round(slack, 4), "cusum_threshold": round(cusum_threshold, 4),
                   "per_window_threshold": round(per_window_threshold, 4)}

        for name, gps_f in [
            ("wp7_clean", wp7_clean),
            ("abrupt_200m", abrupt_raw),
            ("gradual_200m_74s", grad200_raw),
            ("gradual_65m_74s", grad65_raw),
        ]:
            residual, ts, _ = gru._residuals(gps_f, WP7_IMU)
            cusum = cusum_series(residual, slack)
            per_window_flag = residual > per_window_threshold
            cusum_flag = cusum > cusum_threshold

            print(f"  [{name}] per-window flagged={int(per_window_flag.sum())}/{len(residual)}  "
                  f"CUSUM flagged={int(cusum_flag.sum())}/{len(residual)}  max_cusum={cusum.max():.4f}")
            results[name] = {
                "num_windows": len(residual),
                "per_window_flagged": int(per_window_flag.sum()),
                "cusum_flagged": int(cusum_flag.sum()),
                "max_cusum": round(float(cusum.max()), 4),
                "cusum_newly_detects": bool(cusum_flag.sum() > 0 and per_window_flag.sum() == 0),
            }
        all_results[f"slack_k={slack_k}"] = results

    out_path = os.path.join(_THIS_DIR, "gru_residual_cusum_eval_results.json")
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
