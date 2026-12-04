"""
Evaluate GPSSensorValidator:
  - fit normalization on the training source (wp_5 mission, same as FL training)
  - calibrate detection threshold on the held-out validate split (unseen rows,
    same mission)
  - test A: full wp_5 flight (in-family) -- expect flagged windows
  - test B: full wp_7 flight (a DIFFERENT, unseen attack scenario/mission)
            -- generalization test
"""
import os
import sys
import json

import pandas as pd

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_THIS_DIR)
sys.path.insert(0, _THIS_DIR)

from gps_sensor_validator import GPSSensorValidator  # noqa: E402

DATA = os.path.join(_REPO_ROOT, "data")
CKPT = os.path.join(_THIS_DIR, "checkpoints", "gps_regression_server_round_3.pt")

TRAIN_GPS = os.path.join(DATA, "waypoint_injection", "mission_2_wp_23_attack_add_wp_5_alt_0005_gps.csv")
TRAIN_IMU = os.path.join(DATA, "waypoint_injection", "mission_2_wp_23_attack_add_wp_5_alt_0005_imu.csv")
WP7_GPS = os.path.join(DATA, "waypoint_injection", "mission_2_wp_23_attack_add_wp_7_alt_0001_gps.csv")
WP7_IMU = os.path.join(DATA, "waypoint_injection", "mission_2_wp_23_attack_add_wp_7_alt_0001_imu.csv")

VAL_DIR = os.path.join(DATA, "validate", "gps-imu")
CALIB_GPS = os.path.join(_THIS_DIR, "_calib_gps.csv")
CALIB_IMU = os.path.join(_THIS_DIR, "_calib_imu.csv")


def build_calibration_files():
    gps_parts = [pd.read_csv(os.path.join(VAL_DIR, f"gps_client_{i:03d}.csv")) for i in range(3)]
    imu_parts = [pd.read_csv(os.path.join(VAL_DIR, f"imu_client_{i:03d}.csv")) for i in range(3)]
    pd.concat(gps_parts).sort_values("TimeUS").to_csv(CALIB_GPS, index=False)
    pd.concat(imu_parts).sort_values("TimeUS").to_csv(CALIB_IMU, index=False)


def main():
    build_calibration_files()

    validator = GPSSensorValidator(checkpoint_path=CKPT)
    validator.fit_normalization(TRAIN_GPS, TRAIN_IMU)
    threshold = validator.calibrate(CALIB_GPS, CALIB_IMU, k=4.0)
    print(f"Model: {validator.model_size_bytes()/1024:.1f} KB, "
          f"checkpoint round {validator.checkpoint_round}")
    print(f"Calibration: median={validator.calib_median:.4f} MAD={validator.calib_mad:.4f} "
          f"-> threshold={threshold:.4f}")

    results = {}
    for name, gps_f, imu_f in [
        ("wp5_in_family", TRAIN_GPS, TRAIN_IMU),
        ("wp7_unseen_scenario", WP7_GPS, WP7_IMU),
    ]:
        r = validator.score(gps_f, imu_f)
        n = len(r.residuals)
        n_flag = int(r.is_attack.sum())
        print(f"\n[{name}] windows={n} flagged={n_flag} ({100*r.flagged_fraction:.1f}%) "
              f"inference={r.inference_ms_per_window:.3f} ms/window "
              f"residual mean={r.residuals.mean():.3f} max={r.residuals.max():.3f}")
        flagged_idx = [i for i, f in enumerate(r.is_attack) if f]
        print(f"  flagged window indices: {flagged_idx}")
        results[name] = {
            "num_windows": n,
            "num_flagged": n_flag,
            "flagged_fraction": r.flagged_fraction,
            "flagged_indices": flagged_idx,
            "inference_ms_per_window": r.inference_ms_per_window,
            "residual_mean": float(r.residuals.mean()),
            "residual_max": float(r.residuals.max()),
        }

    with open(os.path.join(_THIS_DIR, "gps_validator_eval_results.json"), "w") as f:
        json.dump({
            "checkpoint_round": validator.checkpoint_round,
            "model_size_kb": validator.model_size_bytes() / 1024,
            "threshold": threshold,
            "calib_median": validator.calib_median,
            "calib_mad": validator.calib_mad,
            "results": results,
        }, f, indent=2)
    print("\nSaved gps_validator_eval_results.json")


if __name__ == "__main__":
    main()
