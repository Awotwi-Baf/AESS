"""
Evaluate the open-loop EKF-style innovation detector -- same four scenarios
as every other GPS-spoofing test this round, PLUS the position-controlled
comparison methodology learned from the open-loop GRU rollout test (compare
each attack scenario against clean AT THE SAME WINDOW START TIMES, not just
against an independently-calibrated threshold, since real flight dynamics
can otherwise masquerade as a detection).

Horizon = 20s, 4 checkpoints (5s/10s/15s/20s into each window) -- a
"sufficiently long" window per the suggestion, with PROGRESSIVE comparison
points through it, not just one at the end.
"""
import os
import sys
import json

import numpy as np
import pandas as pd

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_THIS_DIR)
sys.path.insert(0, _THIS_DIR)

from ekf_openloop_detector import openloop_ekf_window, estimate_accel_noise_std  # noqa: E402

DATA = os.path.join(_REPO_ROOT, "data")
TRAIN_GPS = os.path.join(DATA, "waypoint_injection", "mission_2_wp_23_attack_add_wp_5_alt_0005_gps.csv")
TRAIN_IMU = os.path.join(DATA, "waypoint_injection", "mission_2_wp_23_attack_add_wp_5_alt_0005_imu.csv")
WP7_GPS = os.path.join(DATA, "waypoint_injection", "mission_2_wp_23_attack_add_wp_7_alt_0001_gps.csv")
WP7_IMU = os.path.join(DATA, "waypoint_injection", "mission_2_wp_23_attack_add_wp_7_alt_0001_imu.csv")

_GEN_DIR = os.path.join(_THIS_DIR, "_ekf_openloop_eval_tmp")
os.makedirs(_GEN_DIR, exist_ok=True)

START_ROW, END_ROW = 1068, 1456
HORIZON_S = 20.0
NUM_CHECKPOINTS = 4
STRIDE_S = 10.0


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


def run_all_windows(gps_df, imu_df, start_times_us, accel_noise_std):
    """Returns array shape (num_windows, NUM_CHECKPOINTS) of mahalanobis_sq."""
    out = np.full((len(start_times_us), NUM_CHECKPOINTS), np.nan)
    for i, t0 in enumerate(start_times_us):
        try:
            r = openloop_ekf_window(gps_df, imu_df, t0, HORIZON_S, NUM_CHECKPOINTS, accel_noise_std)
        except (IndexError, KeyError):
            continue
        for cp in r.checkpoints:
            cp_i = int(round(cp.horizon_s / HORIZON_S * NUM_CHECKPOINTS)) - 1
            if 0 <= cp_i < NUM_CHECKPOINTS:
                out[i, cp_i] = cp.mahalanobis_sq
    return out


def main():
    print(f"Horizon={HORIZON_S}s  checkpoints={NUM_CHECKPOINTS}  stride={STRIDE_S}s")
    train_gps_df, train_imu_df = pd.read_csv(TRAIN_GPS), pd.read_csv(TRAIN_IMU)
    raw_accel_noise_std = estimate_accel_noise_std(train_imu_df)
    # The raw accelerometer-noise estimate (~0.01 m/s^2) makes the filter
    # wildly overconfident -- real dead-reckoning drift (dead_reckoning.py's
    # own validated numbers: 100s of meters by 20s, even on normal flight)
    # is dominated by the simplified mechanization's own stated limitation
    # (no roll/pitch coupling), not by sensor noise alone. Retuned
    # empirically, same discipline as every other threshold/slack in this
    # project: swept accel_noise_std until the calibration set's own
    # Mahalanobis^2 lands near its theoretical expectation (~2, for 2 DOF)
    # instead of in the hundreds. accel_std=6.0 gets median=1.64, mean=3.72,
    # max=10.13 on wp5 -- a properly-calibrated filter, not an assumed one.
    accel_noise_std = 6.0
    print(f"Raw physical accel noise estimate: {raw_accel_noise_std:.4f} m/s^2 (far too small -- filter overconfident)")
    print(f"Empirically retuned accel noise std used: {accel_noise_std} m/s^2")

    wp7_gps_df = pd.read_csv(WP7_GPS)
    t_min = wp7_gps_df[wp7_gps_df["Status"] >= 3]["TimeUS"].min()
    t_max = wp7_gps_df["TimeUS"].max() - int(HORIZON_S * 1e6)
    start_times = list(range(int(t_min), int(t_max), int(STRIDE_S * 1e6)))
    print(f"{len(start_times)} sliding window starts across wp7")

    abrupt_path = os.path.join(_GEN_DIR, "wp7_abrupt_200m.csv")
    grad200_path = os.path.join(_GEN_DIR, "wp7_grad200_74s.csv")
    grad65_path = os.path.join(_GEN_DIR, "wp7_grad65_74s.csv")
    inject_abrupt(WP7_GPS, abrupt_path, START_ROW, 0.0018)
    inject_gradual(WP7_GPS, grad200_path, START_ROW, END_ROW, 0.0018)
    inject_gradual(WP7_GPS, grad65_path, START_ROW, END_ROW, 0.00058)

    # ---------- calibrate threshold on wp5 (different mission, genuinely held out) ----------
    train_start_times_mask = train_gps_df[train_gps_df["Status"] >= 3]["TimeUS"]
    calib_starts = list(range(int(train_start_times_mask.min()),
                               int(train_gps_df["TimeUS"].max() - HORIZON_S * 1e6), int(STRIDE_S * 1e6)))
    calib_maha = run_all_windows(train_gps_df, train_imu_df, calib_starts, accel_noise_std)
    final_cp_calib = calib_maha[:, -1]
    final_cp_calib = final_cp_calib[~np.isnan(final_cp_calib)]
    threshold = float(np.max(final_cp_calib)) * 1.10
    print(f"Calibration (wp5): final-checkpoint Mahalanobis^2 median={np.median(final_cp_calib):.2f} "
          f"max={np.max(final_cp_calib):.2f} -> threshold={threshold:.2f}")

    # ---------- score all four scenarios at the SAME window positions ----------
    clean_maha = run_all_windows(wp7_gps_df, pd.read_csv(WP7_IMU), start_times, accel_noise_std)
    results = {"accel_noise_std": round(accel_noise_std, 4), "threshold": round(threshold, 2)}

    # map window start TimeUS -> approx row index, to find which windows overlap the injected rows
    gps_sorted = wp7_gps_df.sort_values("TimeUS").reset_index(drop=True)
    def time_to_row(t_us):
        return int(np.searchsorted(gps_sorted["TimeUS"].to_numpy(), t_us))
    in_region_idx = [i for i, t0 in enumerate(start_times)
                      if START_ROW - 50 <= time_to_row(t0) <= END_ROW]

    for name, path in [("abrupt_200m", abrupt_path), ("gradual_200m_74s", grad200_path),
                        ("gradual_65m_74s", grad65_path)]:
        attack_df = pd.read_csv(path)
        attack_maha = run_all_windows(attack_df, pd.read_csv(WP7_IMU), start_times, accel_noise_std)
        final_cp_attack = attack_maha[:, -1]
        final_cp_clean = clean_maha[:, -1]
        delta = final_cp_attack - final_cp_clean

        flagged_abs = final_cp_attack > threshold
        region_flagged_abs = [i for i in in_region_idx if i < len(flagged_abs) and flagged_abs[i]]
        region_delta = [delta[i] for i in in_region_idx if i < len(delta) and not np.isnan(delta[i])]

        print(f"\n[{name}] windows_in_region={len(in_region_idx)}  "
              f"flagged_abs_in_region={len(region_flagged_abs)}  "
              f"mean_delta_in_region={np.mean(region_delta) if region_delta else float('nan'):.2f}  "
              f"max_delta_in_region={np.max(region_delta) if region_delta else float('nan'):.2f}  "
              f"(threshold={threshold:.2f})")
        results[name] = {
            "windows_in_region": len(in_region_idx),
            "flagged_abs_in_region": len(region_flagged_abs),
            "mean_delta_vs_clean": round(float(np.mean(region_delta)), 2) if region_delta else None,
            "max_delta_vs_clean": round(float(np.max(region_delta)), 2) if region_delta else None,
            "detected": len(region_flagged_abs) > 0,
        }

    out_path = os.path.join(_THIS_DIR, "ekf_openloop_eval_results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
