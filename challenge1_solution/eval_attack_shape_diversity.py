"""
Attack-shape diversity sweep: every prior evaluation in this project tested
GRU, dead-reckoning CUSUM, and mission-plan deviation against exactly one
attack shape family -- a straight-line (constant-rate) Lat/Lng ramp, either
instant (abrupt) or linear (gradual). This script isolates two NEW variables
that were never tested, one at a time, against the same wp7 flight already
used everywhere else in this project (same calibration sources, same
conventions) so results are directly comparable to the existing numbers:

  VARIABLE 1 -- NON-LINEAR POSITION DRIFT (same total ~200m offset, same
  ~74s span as the existing "gradual_200m_over_74s" case that CUSUM was
  shown to miss -- only the SHAPE of the ramp changes):
    - random_walk: a biased random walk instead of a constant per-row step
      (real sensor/attacker noise is not perfectly smooth)
    - s_curve: a sigmoid ramp -- slow-fast-slow instead of constant rate,
      testing whether CUSUM's rate-sensitivity can be beaten by varying the
      LOCAL rate within an overall "slow" attack rather than the average rate

  VARIABLE 2 -- NON-POSITION SPOOFING (Alt, GCrs instead of Lat/Lng):
    - altitude_drift: gradual +50m Alt offset over the same ~74s span
    - heading_jump: abrupt +90deg GCrs step
    GRU's residual is defined over all 12 features (6 GPS + 6 IMU), so Alt
    and GCrs spoofing sits squarely inside what it predicts and should be
    visible to it. CUSUM and mission-plan deviation are BOTH position-only
    by construction (dead-reckoning tracks East/North from IMU; route
    deviation is a Lat/Lng-to-polyline distance) -- they are expected to be
    structurally blind to this, not as a new flaw but as a scope boundary
    this script confirms empirically rather than just asserting.
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_THIS_DIR)
sys.path.insert(0, _THIS_DIR)

from gps_sensor_validator import GPSSensorValidator, GPS_FEATURES  # noqa: E402
from models.gru_model import GRUModel  # noqa: E402
from dead_reckoning_cusum_detector import DeadReckoningCusumDetector  # noqa: E402
from mission_plan_deviation_detector import MissionPlanDeviationDetector  # noqa: E402

DATA = os.path.join(_REPO_ROOT, "data")
TRAIN_GPS = os.path.join(DATA, "waypoint_injection", "mission_2_wp_23_attack_add_wp_5_alt_0005_gps.csv")
TRAIN_IMU = os.path.join(DATA, "waypoint_injection", "mission_2_wp_23_attack_add_wp_5_alt_0005_imu.csv")
WP7_GPS = os.path.join(DATA, "waypoint_injection", "mission_2_wp_23_attack_add_wp_7_alt_0001_gps.csv")
WP7_IMU = os.path.join(DATA, "waypoint_injection", "mission_2_wp_23_attack_add_wp_7_alt_0001_imu.csv")
VAL_DIR = os.path.join(DATA, "validate", "gps-imu")
GRU_CKPT = os.path.join(_THIS_DIR, "checkpoints", "gru_regression_server_round_3.pt")

_GEN_DIR = os.path.join(_THIS_DIR, "_shape_diversity_eval_tmp")
os.makedirs(_GEN_DIR, exist_ok=True)

# Same span used by eval_dead_reckoning_cusum.py's "slow" 74s/200m case,
# so these results sit directly next to the already-published ones.
START_ROW, END_ROW = 1068, 1456
OFFSET_DEG_200M = 0.0018  # same empirical deg-per-200m conversion used throughout this project


def clean_gps(path, out_path):
    df = pd.read_csv(path)
    bad = df["Status"] < 3
    for feat in GPS_FEATURES:
        df.loc[bad, feat] = np.nan
    df[GPS_FEATURES] = df[GPS_FEATURES].ffill().bfill()
    df.to_csv(out_path, index=False)


def build_gru_calibration_file():
    gps_parts = [pd.read_csv(os.path.join(VAL_DIR, f"gps_client_{i:03d}.csv")) for i in range(3)]
    imu_parts = [pd.read_csv(os.path.join(VAL_DIR, f"imu_client_{i:03d}.csv")) for i in range(3)]
    raw = os.path.join(_GEN_DIR, "calib_gps_raw.csv")
    pd.concat(gps_parts).sort_values("TimeUS").to_csv(raw, index=False)
    pd.concat(imu_parts).sort_values("TimeUS").to_csv(os.path.join(_GEN_DIR, "calib_imu.csv"), index=False)
    clean_gps(raw, os.path.join(_GEN_DIR, "calib_gps_clean.csv"))


def fixed_normalization(validator, gps_file):
    df = pd.read_csv(gps_file)
    good = df[df["Status"] >= 3] if "Status" in df.columns else df
    means, stds = validator.feature_means.copy(), validator.feature_stds.copy()
    for i, feat in enumerate(GPS_FEATURES):
        means[i] = float(good[feat].mean())
        stds[i] = float(good[feat].std())
    return means, stds


def inject_random_walk_drift(gps_file, out_path, start_row=START_ROW, end_row=END_ROW,
                              total_offset_deg=OFFSET_DEG_200M, seed=42):
    """Biased random walk: same net displacement and span as the existing
    linear 74s/200m case, but reached via non-monotonic per-row steps
    instead of a constant rate -- isolates 'shape' as the only new variable."""
    rng = np.random.default_rng(seed)
    df = pd.read_csv(gps_file).copy()
    n_rows = end_row - start_row
    mean_step = total_offset_deg / n_rows
    offset = 0.0
    for row_i in range(start_row, min(end_row, len(df))):
        offset += rng.normal(loc=mean_step, scale=mean_step * 1.5)
        offset = max(offset, 0.0)
        df.loc[row_i, "Lat"] += offset
        df.loc[row_i, "Lng"] += offset
    final_offset = offset
    df.loc[end_row:, "Lat"] += total_offset_deg
    df.loc[end_row:, "Lng"] += total_offset_deg
    df.to_csv(out_path, index=False)
    return final_offset


def inject_s_curve_drift(gps_file, out_path, start_row=START_ROW, end_row=END_ROW,
                          total_offset_deg=OFFSET_DEG_200M, steepness=10.0):
    """Sigmoid ramp: same total offset and span as the linear case, but
    slow-fast-slow instead of constant rate -- tests whether varying the
    LOCAL rate inside an overall-slow attack changes what CUSUM sees,
    since CUSUM's mechanism is sensitive to per-step rate, not the average."""
    df = pd.read_csv(gps_file).copy()
    n_rows = end_row - start_row
    for k, row_i in enumerate(range(start_row, min(end_row, len(df)))):
        t = k / max(n_rows - 1, 1)
        sigmoid = 1.0 / (1.0 + np.exp(-steepness * (t - 0.5)))
        offset = total_offset_deg * sigmoid
        df.loc[row_i, "Lat"] += offset
        df.loc[row_i, "Lng"] += offset
    df.loc[end_row:, "Lat"] += total_offset_deg
    df.loc[end_row:, "Lng"] += total_offset_deg
    df.to_csv(out_path, index=False)


def inject_altitude_drift(gps_file, out_path, start_row=START_ROW, end_row=END_ROW, total_offset_m=50.0):
    """Non-position spoof: gradual Alt drift, same span as the position cases."""
    df = pd.read_csv(gps_file).copy()
    n_rows = end_row - start_row
    m_per_row = total_offset_m / n_rows
    for k, row_i in enumerate(range(start_row, min(end_row, len(df)))):
        df.loc[row_i, "Alt"] += m_per_row * k
    df.loc[end_row:, "Alt"] += total_offset_m
    df.to_csv(out_path, index=False)


def inject_heading_jump(gps_file, out_path, jump_row=START_ROW, offset_deg=90.0):
    """Non-position spoof: abrupt ground-course (heading) step."""
    df = pd.read_csv(gps_file).copy()
    df.loc[jump_row:, "GCrs"] = (df.loc[jump_row:, "GCrs"] + offset_deg) % 360.0
    df.to_csv(out_path, index=False)


def main():
    print("Preparing cleaned base + injected variant files...")
    train_clean = os.path.join(_GEN_DIR, "train_clean.csv")
    wp7_clean = os.path.join(_GEN_DIR, "wp7_clean.csv")
    clean_gps(TRAIN_GPS, train_clean)
    clean_gps(WP7_GPS, wp7_clean)
    build_gru_calibration_file()

    variants = {}
    rw_final = inject_random_walk_drift(wp7_clean, os.path.join(_GEN_DIR, "wp7_random_walk.csv"))
    variants["random_walk_200m_74s"] = os.path.join(_GEN_DIR, "wp7_random_walk.csv")
    inject_s_curve_drift(wp7_clean, os.path.join(_GEN_DIR, "wp7_s_curve.csv"))
    variants["s_curve_200m_74s"] = os.path.join(_GEN_DIR, "wp7_s_curve.csv")
    inject_altitude_drift(wp7_clean, os.path.join(_GEN_DIR, "wp7_alt_drift.csv"))
    variants["altitude_drift_50m_74s"] = os.path.join(_GEN_DIR, "wp7_alt_drift.csv")
    inject_heading_jump(wp7_clean, os.path.join(_GEN_DIR, "wp7_heading_jump.csv"))
    variants["heading_jump_90deg"] = os.path.join(_GEN_DIR, "wp7_heading_jump.csv")
    print(f"  random walk final net offset reached: {rw_final:.6f} deg (target {OFFSET_DEG_200M})")

    results = {}

    # ---------------- GRU ----------------
    print(f"\n{'=' * 70}\nGRU\n{'=' * 70}")
    v = GPSSensorValidator(checkpoint_path=GRU_CKPT, model_cls=GRUModel)
    v.fit_normalization(train_clean, TRAIN_IMU)
    v.feature_means, v.feature_stds = fixed_normalization(v, train_clean)
    threshold = v.calibrate(os.path.join(_GEN_DIR, "calib_gps_clean.csv"), os.path.join(_GEN_DIR, "calib_imu.csv"), k=4.0)
    r_clean = v.score(wp7_clean, WP7_IMU)
    gru_results = {"threshold": round(threshold, 4)}
    for name, path in variants.items():
        r = v.score(path, WP7_IMU)
        delta = np.array(r.residuals) - np.array(r_clean.residuals)
        new_flags = int((np.array(r.is_attack) & ~np.array(r_clean.is_attack)).sum())
        gru_results[name] = {
            "max_residual_delta": round(float(delta.max()), 4),
            "new_flagged_windows": new_flags,
            "detected": new_flags > 0,
        }
        print(f"  [{name}] max_residual_delta={delta.max():.4f}  new_flagged_windows={new_flags}")
    results["GRU"] = gru_results

    # ---------------- Dead-reckoning CUSUM ----------------
    # Position-controlled: compare each variant's flagged step INDICES against
    # the unmodified wp7 baseline's own flagged indices (same convention as
    # GRU above), not raw "any flags" -- wp7 contains a real attack later in
    # the flight, so a naive count could silently credit a pre-existing
    # baseline flag to the new injected variant instead of the injection itself.
    print(f"\n{'=' * 70}\nDead-Reckoning CUSUM\n{'=' * 70}")
    cusum = DeadReckoningCusumDetector()
    cusum_threshold = cusum.calibrate(TRAIN_GPS, TRAIN_IMU)
    cusum_base = cusum.score(wp7_clean, WP7_IMU)
    cusum_base_flagged = set(cusum_base.flagged_indices)
    cusum_results = {"threshold_m": round(cusum_threshold, 2), "baseline_flagged_steps": len(cusum_base_flagged)}
    for name, path in variants.items():
        r = cusum.score(path, WP7_IMU)
        new_flagged = set(r.flagged_indices) - cusum_base_flagged
        max_cusum = float(r.cusum.max()) if r.num_steps else 0.0
        cusum_results[name] = {
            "flagged_steps": f"{len(r.flagged_indices)}/{r.num_steps}",
            "new_flagged_steps": len(new_flagged),
            "max_cusum_m": round(max_cusum, 2),
            "detected": len(new_flagged) > 0,
        }
        print(f"  [{name}] flagged={len(r.flagged_indices)}/{r.num_steps}  new={len(new_flagged)}  max_cusum={max_cusum:.2f}m (threshold={cusum_threshold:.2f}m)")
    results["CUSUM"] = cusum_results

    # ---------------- Mission-plan deviation ----------------
    # Same position-controlled fix -- wp7's OWN unmodified GPS already
    # deviates from the planned route later in the flight (its real
    # command-injection attack), so raw "any flags" on altitude/heading-only
    # variants (which never touch Lat/Lng) would just re-count that
    # pre-existing deviation, not anything this script injected.
    print(f"\n{'=' * 70}\nMission-Plan Deviation\n{'=' * 70}")
    mp = MissionPlanDeviationDetector(k=8.0)
    mp_threshold = mp.calibrate(train_clean)
    mp_base = mp.score(wp7_clean)
    mp_base_flagged = set(mp_base.flagged_indices)
    mp_results = {"threshold_m": round(mp_threshold, 2), "baseline_flagged_points": len(mp_base_flagged)}
    for name, path in variants.items():
        r = mp.score(path)
        new_flagged = set(r.flagged_indices) - mp_base_flagged
        max_dev = float(r.deviation_m.max()) if r.num_points else 0.0
        mp_results[name] = {
            "flagged_points": f"{len(r.flagged_indices)}/{r.num_points}",
            "new_flagged_points": len(new_flagged),
            "max_deviation_m": round(max_dev, 2),
            "detected": len(new_flagged) > 0,
        }
        print(f"  [{name}] flagged={len(r.flagged_indices)}/{r.num_points}  new={len(new_flagged)}  max_deviation={max_dev:.2f}m (threshold={mp_threshold:.2f}m)")
    results["mission_plan_deviation"] = mp_results

    print(f"\n{'=' * 70}\nSUMMARY\n{'=' * 70}")
    print(json.dumps(results, indent=2))
    out_path = os.path.join(_THIS_DIR, "attack_shape_diversity_eval_results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
