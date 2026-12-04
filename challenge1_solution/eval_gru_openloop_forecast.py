"""
Test suggestion #3 from outside feedback: establish a baseline prediction at
the START of a window, then roll it forward AUTO-REGRESSIVELY (feeding the
model's own predictions back in as context, never looking at real incoming
GPS again) across a window of "sufficient length," and check whether the
gap between that frozen forecast and reality GROWS from the start of the
window to the end.

WHY THIS IS MECHANISTICALLY DIFFERENT FROM SUGGESTIONS #1 AND #2
---------------------------------------------------------------------
The standard GRU residual (and CUSUM-on-residual, and the window=100
retrain) all re-predict from the MOST RECENT real context at every step --
so a slow drift is baked into the model's own reference point continuously,
and it never notices. An open-loop forecast anchored ONCE, at the window's
start, cannot "absorb" a drift that happens after that anchor -- it has no
way to find out about it until the comparison at the end. This is a real,
structural difference, not a reparameterization of either prior test.

No retraining needed: the trained GRU's recurrent layer handles any context
length, and the model's output is already in the same 12-feature space as
its input (output_size == input_size), so auto-regressive rollout just
means feeding each prediction back in as the next "observed" sample.

CALIBRATION NOTE: pure open-loop rollout accumulates error even on
completely normal flight, the same way dead-reckoning's own IMU
integration drifts with no attack present (dead_reckoning.py's own
documented limitation). So what's calibrated here is not "is the
end-of-window error large" but "does the error GROW faster than normal
open-loop drift grows on clean flight" -- same principle as everywhere
else this round: compare against the worst normal case, not zero.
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

from gps_sensor_validator import GPSSensorValidator, GPS_FEATURES, IMU_FEATURES  # noqa: E402
from models.gru_model import GRUModel  # noqa: E402

DATA = os.path.join(_REPO_ROOT, "data")
TRAIN_GPS = os.path.join(DATA, "waypoint_injection", "mission_2_wp_23_attack_add_wp_5_alt_0005_gps.csv")
TRAIN_IMU = os.path.join(DATA, "waypoint_injection", "mission_2_wp_23_attack_add_wp_5_alt_0005_imu.csv")
WP7_GPS = os.path.join(DATA, "waypoint_injection", "mission_2_wp_23_attack_add_wp_7_alt_0001_gps.csv")
WP7_IMU = os.path.join(DATA, "waypoint_injection", "mission_2_wp_23_attack_add_wp_7_alt_0001_imu.csv")
VAL_DIR = os.path.join(DATA, "validate", "gps-imu")

_GEN_DIR = os.path.join(_THIS_DIR, "_gru_openloop_eval_tmp")
os.makedirs(_GEN_DIR, exist_ok=True)

START_ROW, END_ROW = 1068, 1456
CONTEXT_LEN = 50     # the model's own trained context length (unchanged)
HORIZON = 60          # auto-regressive rollout steps = "sufficient length" window
STRIDE = 25           # how far the sliding window advances each check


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


def get_normalized_matrix(gru, gps_file, imu_file):
    """Full merged, frozen-normalized (GPS+IMU) feature matrix for a file,
    in the same order/scale the model was trained on."""
    pre = gru._preprocessor(gps_file, imu_file)
    merged_df, _ = pre.merge_data()
    feature_cols = merged_df.attrs["feature_cols"]
    data = merged_df[feature_cols].values
    pre.feature_means, pre.feature_stds = gru.feature_means, gru.feature_stds
    data_norm = pre.normalize_data(data)
    return data_norm  # (n_rows, 12), already in GRU's own feature order


def openloop_growth_series(gru, data_norm, context_len=CONTEXT_LEN, horizon=HORIZON, stride=STRIDE):
    """For each sliding window start, freeze a context, roll the model
    forward `horizon` steps using ONLY its own predictions (never real data
    past the anchor), and return (early_error, late_error) at each start --
    the first few steps' error vs. the last few steps' error."""
    n = len(data_norm)
    starts = list(range(context_len, n - horizon, stride))
    early_errors, late_errors, growths = [], [], []
    with torch.no_grad():
        for s in starts:
            context = torch.tensor(data_norm[s - context_len:s], dtype=torch.float32).unsqueeze(0)  # (1, T, 12)
            rollout_errors = []
            cur_context = context.clone()
            for h in range(1, horizon + 1):
                pred = gru.model(cur_context)  # (1, 12)
                real = data_norm[s + h - 1]    # the real state at this horizon step
                err = float(((pred.squeeze(0).numpy() - real) ** 2).mean())
                rollout_errors.append(err)
                # auto-regressive: drop oldest context row, append the PREDICTION (not real data)
                cur_context = torch.cat([cur_context[:, 1:, :], pred.unsqueeze(1)], dim=1)
            early = float(np.mean(rollout_errors[:5]))     # first 5 steps of the rollout
            late = float(np.mean(rollout_errors[-5:]))      # last 5 steps of the rollout
            early_errors.append(early)
            late_errors.append(late)
            growths.append(late - early)
    return np.array(starts), np.array(early_errors), np.array(late_errors), np.array(growths)


def main():
    print(f"Open-loop forecast test: context={CONTEXT_LEN} horizon={HORIZON} stride={STRIDE}")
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

    gru = GPSSensorValidator(checkpoint_path=os.path.join(_THIS_DIR, "checkpoints", "gru_regression_server_round_3.pt"),
                              model_cls=GRUModel)
    gru.fit_normalization(train_clean, TRAIN_IMU)
    gru.feature_means, gru.feature_stds = fixed_normalization(gru, train_clean)

    # ---------- calibrate "normal" growth on the held-out calibration stream ----------
    calib_matrix = get_normalized_matrix(gru, calib_clean, calib_imu)
    _, _, _, calib_growth = openloop_growth_series(gru, calib_matrix)
    growth_median = float(np.median(calib_growth))
    growth_mad = float(np.median(np.abs(calib_growth - growth_median))) or 1e-6
    threshold = growth_median + 4.0 * 1.4826 * growth_mad
    print(f"Normal open-loop growth: median={growth_median:.4f} mad={growth_mad:.4f} -> threshold={threshold:.4f}")

    results = {"growth_median": round(growth_median, 4), "growth_mad": round(growth_mad, 4),
               "threshold": round(threshold, 4)}

    for name, gps_f, imu_f in [
        ("wp7_clean", wp7_clean, WP7_IMU),
        ("abrupt_200m", abrupt_raw, WP7_IMU),
        ("gradual_200m_74s", grad200_raw, WP7_IMU),
        ("gradual_65m_74s", grad65_raw, WP7_IMU),
    ]:
        matrix = get_normalized_matrix(gru, gps_f, imu_f)
        starts, early, late, growth = openloop_growth_series(gru, matrix)
        flagged = growth > threshold
        in_region = [i for i, s in enumerate(starts) if not (s + HORIZON <= START_ROW or s >= END_ROW)]
        flagged_in_region = [i for i in in_region if flagged[i]]
        print(f"\n[{name}] windows={len(starts)}  flagged={int(flagged.sum())}/{len(starts)}  "
              f"windows_overlapping_injection={len(in_region)}  flagged_in_region={len(flagged_in_region)}  "
              f"max_growth_in_region={max((growth[i] for i in in_region), default=0.0):.4f} (threshold={threshold:.4f})  "
              f"{'DETECTED' if flagged_in_region else 'MISSED'}")
        results[name] = {
            "num_windows": len(starts),
            "flagged_total": int(flagged.sum()),
            "windows_overlapping_injection": len(in_region),
            "flagged_in_region": len(flagged_in_region),
            "max_growth_in_region": round(float(max((growth[i] for i in in_region), default=0.0)), 4),
            "detected": len(flagged_in_region) > 0,
        }

    out_path = os.path.join(_THIS_DIR, "gru_openloop_forecast_eval_results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
