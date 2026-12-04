"""
Head-to-head: LSTM (original) vs GRU (drop-in alternative, models/gru_model.py)
for the GPS/IMU sensor-validation regressor, explored per a request to
evaluate architectures other than LSTM for Challenge 1.

Both checkpoints are trained the identical way: same 3-client FedAvg setup
(config_regression.py / config_regression_gru.py), same data, same window
size, same learning rate, 3 rounds -- the only difference is the recurrent
cell (nn.LSTM vs nn.GRU). See models/gru_model.py's docstring for why GRU
specifically, and what a cell-type swap does and does not change.

DATA HANDLING NOTE: both checkpoints are scored here through the corrected
pipeline (degraded/null-island GPS rows forward-filled, GPS-feature
normalization stats recomputed from valid fixes only) -- see
gps_validator_eval_results.json's own numbers for why this matters: without
it, the model is numerically blind to real position values and this
comparison would be meaningless for either architecture. This script does
its own cleaning rather than changing GPSSensorValidator's default
behavior, so it doesn't alter what gps_validator_eval_results.json reports.
"""
import os
import sys
import time
import json

import numpy as np
import pandas as pd
import torch  # noqa: F401

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_THIS_DIR)
sys.path.insert(0, _THIS_DIR)

from gps_sensor_validator import GPSSensorValidator, GPS_FEATURES  # noqa: E402
from models.lstm_model import LSTMModel  # noqa: E402
from models.gru_model import GRUModel  # noqa: E402

DATA = os.path.join(_REPO_ROOT, "data")
TRAIN_GPS = os.path.join(DATA, "waypoint_injection", "mission_2_wp_23_attack_add_wp_5_alt_0005_gps.csv")
TRAIN_IMU = os.path.join(DATA, "waypoint_injection", "mission_2_wp_23_attack_add_wp_5_alt_0005_imu.csv")
WP7_GPS = os.path.join(DATA, "waypoint_injection", "mission_2_wp_23_attack_add_wp_7_alt_0001_gps.csv")
WP7_IMU = os.path.join(DATA, "waypoint_injection", "mission_2_wp_23_attack_add_wp_7_alt_0001_imu.csv")
VAL_DIR = os.path.join(DATA, "validate", "gps-imu")

_GEN_DIR = os.path.join(_THIS_DIR, "_gru_eval_tmp")
os.makedirs(_GEN_DIR, exist_ok=True)
TRAIN_CLEAN = os.path.join(_GEN_DIR, "train_gps_clean.csv")
WP7_CLEAN = os.path.join(_GEN_DIR, "wp7_gps_clean.csv")
CALIB_CLEAN = os.path.join(_GEN_DIR, "calib_gps_clean.csv")
CALIB_IMU = os.path.join(_GEN_DIR, "calib_imu.csv")
SPOOFED_CLEAN = os.path.join(_GEN_DIR, "wp7_spoofed_gradual.csv")
ABRUPT_CLEAN = os.path.join(_GEN_DIR, "wp7_spoofed_abrupt.csv")

CHECKPOINTS = {
    "LSTM (original)": (os.path.join(_THIS_DIR, "checkpoints", "gps_regression_server_round_3.pt"), LSTMModel),
    "GRU (new)":        (os.path.join(_THIS_DIR, "checkpoints", "gru_regression_server_round_3.pt"), GRUModel),
}


def clean_gps(path, out_path):
    """Forward-fill GPS_FEATURES through Status<3 (degraded/null-island) rows."""
    df = pd.read_csv(path)
    bad = df["Status"] < 3
    for feat in GPS_FEATURES:
        df.loc[bad, feat] = np.nan
    df[GPS_FEATURES] = df[GPS_FEATURES].ffill().bfill()
    df.to_csv(out_path, index=False)
    return int(bad.sum())


def build_calibration_file():
    gps_parts = [pd.read_csv(os.path.join(VAL_DIR, f"gps_client_{i:03d}.csv")) for i in range(3)]
    imu_parts = [pd.read_csv(os.path.join(VAL_DIR, f"imu_client_{i:03d}.csv")) for i in range(3)]
    raw_calib_gps = os.path.join(_GEN_DIR, "calib_gps_raw.csv")
    pd.concat(gps_parts).sort_values("TimeUS").to_csv(raw_calib_gps, index=False)
    pd.concat(imu_parts).sort_values("TimeUS").to_csv(CALIB_IMU, index=False)
    clean_gps(raw_calib_gps, CALIB_CLEAN)


def inject_gradual_drift(gps_file, out_path, start_frac=0.55, duration_frac=0.20, deg_per_row=0.0006 / 400):
    """SYNTHETIC TEST FIXTURE -- same honesty convention as
    jamming_detector.py's inject_synthetic_jamming: a slowly, steadily
    growing Lat/Lng offset, the same shape of attack as
    simulations/scripts/gps_injection.py's real spoofing script."""
    df = pd.read_csv(gps_file).copy()
    n = len(df)
    start = int(n * start_frac)
    end = min(n, start + int(n * duration_frac))
    for k, row_i in enumerate(range(start, end)):
        offset = deg_per_row * k
        df.loc[row_i, "Lat"] += offset
        df.loc[row_i, "Lng"] += offset
    df.to_csv(out_path, index=False)


def inject_abrupt_jump(gps_file, out_path, jump_row=1068, offset_deg=0.0018):
    """SYNTHETIC TEST FIXTURE -- an instant ~200m step, held constant after
    the jump, instead of a gradual ramp."""
    df = pd.read_csv(gps_file).copy()
    df.loc[jump_row:, "Lat"] += offset_deg
    df.loc[jump_row:, "Lng"] += offset_deg
    df.to_csv(out_path, index=False)


def fixed_normalization(validator, gps_file):
    """Recompute GPS-feature mean/std from Status>=3 rows only, instead of
    the contaminated full-column stats fit_normalization() would otherwise
    produce (degraded rows are Lat=Lng=...=0, ~4,000km from the real flight
    area, which inflates std by several orders of magnitude)."""
    df = pd.read_csv(gps_file)
    good = df[df["Status"] >= 3] if "Status" in df.columns else df
    means, stds = validator.feature_means.copy(), validator.feature_stds.copy()
    for i, feat in enumerate(GPS_FEATURES):
        means[i] = float(good[feat].mean())
        stds[i] = float(good[feat].std())
    return means, stds


def main():
    print("Preparing cleaned/injected data files...")
    n_bad_train = clean_gps(TRAIN_GPS, TRAIN_CLEAN)
    n_bad_wp7 = clean_gps(WP7_GPS, WP7_CLEAN)
    build_calibration_file()
    inject_gradual_drift(WP7_CLEAN, SPOOFED_CLEAN)
    inject_abrupt_jump(WP7_CLEAN, ABRUPT_CLEAN)
    print(f"  forward-filled degraded rows: train={n_bad_train} wp7={n_bad_wp7}")

    results = {}
    for name, (ckpt_path, model_cls) in CHECKPOINTS.items():
        print(f"\n{'=' * 70}\n{name}\n{'=' * 70}")
        v = GPSSensorValidator(checkpoint_path=ckpt_path, model_cls=model_cls)
        n_params = sum(p.numel() for p in v.model.parameters())
        size_kb = sum(p.numel() * p.element_size() for p in v.model.parameters()) / 1024

        v.fit_normalization(TRAIN_CLEAN, TRAIN_IMU)
        v.feature_means, v.feature_stds = fixed_normalization(v, TRAIN_CLEAN)
        threshold = v.calibrate(CALIB_CLEAN, CALIB_IMU, k=4.0)

        t0 = time.perf_counter()
        r_wp7 = v.score(WP7_CLEAN, WP7_IMU)
        elapsed = time.perf_counter() - t0

        r_wp5 = v.score(TRAIN_CLEAN, TRAIN_IMU)
        r_abrupt = v.score(ABRUPT_CLEAN, WP7_IMU)
        r_gradual = v.score(SPOOFED_CLEAN, WP7_IMU)

        abrupt_diff = np.array(r_abrupt.residuals) - np.array(r_wp7.residuals)
        jump_window = int(np.argmax(np.abs(abrupt_diff)))
        gradual_diff = np.array(r_gradual.residuals) - np.array(r_wp7.residuals)

        res = {
            "params": int(n_params),
            "size_kb": round(size_kb, 2),
            "threshold": round(threshold, 4),
            "inference_ms_per_window": round(1000 * elapsed / max(len(r_wp7.residuals), 1), 4),
            "wp5_in_family_flagged": f"{int(r_wp5.is_attack.sum())}/{len(r_wp5.is_attack)}",
            "wp7_unseen_flagged": f"{int(r_wp7.is_attack.sum())}/{len(r_wp7.is_attack)}",
            "abrupt_spoof_jump_window": jump_window,
            "abrupt_spoof_residual_clean": round(float(r_wp7.residuals[jump_window]), 3),
            "abrupt_spoof_residual_spoofed": round(float(r_abrupt.residuals[jump_window]), 3),
            "abrupt_spoof_detected": bool(r_abrupt.is_attack[jump_window]),
            "gradual_spoof_max_residual_delta": round(float(gradual_diff.max()), 4),
            "gradual_spoof_detected": bool(
                (np.array(r_gradual.is_attack) & ~np.array(r_wp7.is_attack)).any()
            ),
        }
        for k, val in res.items():
            print(f"  {k}: {val}")
        results[name] = res

    print(f"\n{'=' * 70}\nSUMMARY\n{'=' * 70}")
    print(json.dumps(results, indent=2))
    out_path = os.path.join(_THIS_DIR, "gru_vs_lstm_eval_results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
