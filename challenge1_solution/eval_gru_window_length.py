"""
Test suggestion #2 from outside feedback: does retaining a LONGER temporal
history (window_size=100 instead of 50, same 50% overlap ratio) help the
model notice gradual drift that a 50-sample window misses?

A genuinely different model was trained for this (config_regression_gru_w100.py,
same FL pipeline, window_size/overlap as the only change) -- window length
is baked into training via the sliding-window data pipeline, not an
inference-time knob, so this couldn't be tested by just re-scoring the
existing checkpoint with a different window_size argument.

CAVEAT found while training it, stated plainly: WP5's client shards only
yield 12 windows per client at window_size=100 (vs. 26 at window_size=50),
so this model finished training after 2 FedAvg rounds instead of 3 -- it
saw fewer total gradient updates than the window=50 GRU did. That's an
intrinsic tradeoff of a larger window on fixed-length data, not a setup
bug, but it means this isn't a perfectly isolated comparison; noted rather
than ignored.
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

_GEN_DIR = os.path.join(_THIS_DIR, "_gru_window_eval_tmp")
os.makedirs(_GEN_DIR, exist_ok=True)

START_ROW, END_ROW = 1068, 1456
WINDOW_SIZE, OVERLAP = 100, 50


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


def main():
    print("Preparing data (window_size=100, overlap=50)...")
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

    results = {}
    for label, ckpt_name, wsize, wover in [
        ("GRU window=50 (original)", "gru_regression_server_round_3.pt", 50, 25),
        ("GRU window=100 (new)", "gru_w100_regression_server_round_2.pt", 100, 50),
    ]:
        print(f"\n{'=' * 70}\n{label}\n{'=' * 70}")
        gru = GPSSensorValidator(checkpoint_path=os.path.join(_THIS_DIR, "checkpoints", ckpt_name),
                                  model_cls=GRUModel, window_size=wsize, overlap=wover)
        gru.fit_normalization(train_clean, TRAIN_IMU)
        gru.feature_means, gru.feature_stds = fixed_normalization(gru, train_clean)
        threshold = gru.calibrate(calib_clean, calib_imu, k=4.0)
        print(f"threshold={threshold:.4f} median={gru.calib_median:.4f} mad={gru.calib_mad:.4f}")

        r_clean = gru.score(wp7_clean, WP7_IMU)
        row = {"threshold": round(threshold, 4), "num_windows": len(r_clean.residuals)}
        print(f"  clean: windows={len(r_clean.residuals)} flagged={int(r_clean.is_attack.sum())}")

        for name, gps_f in [("abrupt_200m", abrupt_raw), ("gradual_200m_74s", grad200_raw),
                             ("gradual_65m_74s", grad65_raw)]:
            r = gru.score(gps_f, WP7_IMU)
            new_flags = np.array(r.is_attack) & ~np.array(r_clean.is_attack)
            stride = wsize - wover
            injected_windows = [i for i in range(len(r.residuals))
                                 if not (i * stride + wsize <= START_ROW or i * stride >= END_ROW)]
            injected_new_flags = [i for i in injected_windows if new_flags[i]]
            max_in_region = max((r.residuals[i] for i in injected_windows), default=0.0)
            print(f"  {name}: windows_overlapping_injection={len(injected_windows)}  "
                  f"new_flags_in_region={len(injected_new_flags)}  "
                  f"max_residual_in_region={max_in_region:.3f} (threshold={threshold:.3f})  "
                  f"{'DETECTED' if injected_new_flags else 'MISSED'}")
            row[name] = {
                "windows_overlapping_injection": len(injected_windows),
                "new_flags_in_region": len(injected_new_flags),
                "max_residual_in_region": round(float(max_in_region), 4),
                "detected": len(injected_new_flags) > 0,
            }
        results[label] = row

    out_path = os.path.join(_THIS_DIR, "gru_window_length_eval_results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
