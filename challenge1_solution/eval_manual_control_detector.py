"""
Evaluate ManualControlConsistencyDetector against SYNTHETIC manual-control
scenarios (see manual_control_simulator.py's docstring for why synthetic:
no SITL available in this environment, and the real dataset has zero
genuine manual-control flights to draw from -- every real mission is
AUTO-mode with RCIN pegged at constant neutral values).

Three attack scenarios, each targeting a different branch of the
detector's mismatch score:
  1. position_drift_during_motion: a gradual ~40m position drift injected
     WHILE the pilot is actively commanding a forward+right diagonal
     (t=21-31s of the clean timeline) -- tests the cosine-similarity branch
     (commanded direction vs. GPS-implied direction).
  2. freeze_during_motion: GPS position frozen (stale/repeated fix) for 8s
     WHILE the pilot is actively commanding backward motion (t=59-69s) --
     tests the "commanding clear motion, GPS shows none" branch; the
     honest analogue of a jamming/dropout event happening mid-maneuver.
  3. drift_during_hover: a gradual ~15m position drift injected during a
     genuine stick-neutral hover (t=39-51s) -- tests the "should not be
     moving, but is" branch, expected to be the detector's strongest case
     (no legitimate motion to explain away, same structural advantage
     mission-plan-deviation has over GRU/CUSUM).
"""
import json
import math
import os
import sys

import numpy as np
import pandas as pd

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _THIS_DIR)

from manual_control_simulator import simulate, default_clean_timeline, local_en_to_latlon, EARTH_RADIUS_M  # noqa: E402
from manual_control_consistency_detector import ManualControlConsistencyDetector, _latlon_to_local_en  # noqa: E402

_GEN_DIR = os.path.join(_THIS_DIR, "_manual_control_data")
os.makedirs(_GEN_DIR, exist_ok=True)


def _ref_latlon(gps_df):
    return gps_df["Lat"].iloc[0], gps_df["Lng"].iloc[0]


def inject_position_drift(gps_df, start_s, end_s, total_offset_m):
    df = gps_df.copy()
    ref_lat, ref_lon = _ref_latlon(df)
    t_s = df["TimeUS"] / 1e6
    mask = (t_s >= start_s) & (t_s <= end_s)
    n = int(mask.sum())
    for k, idx in enumerate(df.index[mask]):
        frac = k / max(n - 1, 1)
        offset = total_offset_m * frac
        e, n_ = _latlon_to_local_en(df.at[idx, "Lat"], df.at[idx, "Lng"], ref_lat, ref_lon)
        lat, lon = local_en_to_latlon(e + offset, n_ + offset, ref_lat, ref_lon)
        df.at[idx, "Lat"], df.at[idx, "Lng"] = lat, lon
    after_mask = t_s > end_s
    for idx in df.index[after_mask]:
        e, n_ = _latlon_to_local_en(df.at[idx, "Lat"], df.at[idx, "Lng"], ref_lat, ref_lon)
        lat, lon = local_en_to_latlon(e + total_offset_m, n_ + total_offset_m, ref_lat, ref_lon)
        df.at[idx, "Lat"], df.at[idx, "Lng"] = lat, lon
    return df


def inject_freeze(gps_df, start_s, end_s):
    df = gps_df.copy()
    t_s = df["TimeUS"] / 1e6
    mask = (t_s >= start_s) & (t_s <= end_s)
    first_idx = df.index[mask][0]
    frozen_lat, frozen_lon = df.at[first_idx, "Lat"], df.at[first_idx, "Lng"]
    for idx in df.index[mask]:
        df.at[idx, "Lat"], df.at[idx, "Lng"] = frozen_lat, frozen_lon
    return df


def main():
    print("Generating clean synthetic manual-control flight...")
    gps_clean, imu_clean, rc_clean = simulate(default_clean_timeline())
    gps_clean_path = os.path.join(_GEN_DIR, "eval_clean_gps.csv")
    imu_clean_path = os.path.join(_GEN_DIR, "eval_clean_imu.csv")
    rc_clean_path = os.path.join(_GEN_DIR, "eval_clean_rc.csv")
    gps_clean.to_csv(gps_clean_path, index=False)
    imu_clean.to_csv(imu_clean_path, index=False)
    rc_clean.to_csv(rc_clean_path, index=False)

    scenarios = {}
    gps_drift = inject_position_drift(gps_clean, 21.0, 31.0, 40.0)
    scenarios["position_drift_during_motion"] = gps_drift
    gps_freeze = inject_freeze(gps_clean, 59.0, 67.0)
    scenarios["freeze_during_motion"] = gps_freeze
    gps_hover_drift = inject_position_drift(gps_clean, 39.0, 51.0, 15.0)
    scenarios["drift_during_hover"] = gps_hover_drift

    det = ManualControlConsistencyDetector()
    threshold = det.calibrate(gps_clean_path, imu_clean_path, rc_clean_path)
    print(f"\nCalibrated on clean flight: median={det.calib_median:.3f}m  MAD={det.calib_mad:.3f}m  -> threshold={threshold:.3f}m")

    r_clean = det.score(gps_clean_path, imu_clean_path, rc_clean_path)
    base_flagged = set(r_clean.flagged_indices)
    print(f"[clean] flagged={len(base_flagged)}/{r_clean.num_steps}  max_score={r_clean.mismatch_score_m.max():.3f}m")

    results = {
        "threshold_m": round(threshold, 3),
        "calib_median_m": round(det.calib_median, 3),
        "calib_mad_m": round(det.calib_mad, 3),
        "clean": {
            "num_steps": r_clean.num_steps,
            "flagged_steps": len(base_flagged),
            "max_score_m": round(float(r_clean.mismatch_score_m.max()), 3),
        },
    }

    for name, gps_variant in scenarios.items():
        variant_path = os.path.join(_GEN_DIR, f"eval_{name}_gps.csv")
        gps_variant.to_csv(variant_path, index=False)
        r = det.score(variant_path, imu_clean_path, rc_clean_path)
        new_flagged = set(r.flagged_indices) - base_flagged
        max_score = float(r.mismatch_score_m.max()) if r.num_steps else 0.0
        print(f"[{name}] flagged={len(r.flagged_indices)}/{r.num_steps}  new={len(new_flagged)}  max_score={max_score:.3f}m (threshold={threshold:.3f}m)")
        results[name] = {
            "num_steps": r.num_steps,
            "flagged_steps": len(r.flagged_indices),
            "new_flagged_steps": len(new_flagged),
            "max_score_m": round(max_score, 3),
            "detected": len(new_flagged) > 0,
        }

    out_path = os.path.join(_THIS_DIR, "manual_control_detector_eval_results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved {out_path}")
    print("\nSUMMARY:")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
