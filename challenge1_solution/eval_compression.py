"""
Measure compression ratio AND functional impact: does a compressed/reconstructed
model still flag the same attack windows as the original float32 model?
"""
import os
import sys
import json

import torch

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_THIS_DIR)
_FL_TS_DIR = os.path.join(_REPO_ROOT, "fl-time-series")
sys.path.insert(0, _THIS_DIR)
sys.path.insert(0, _FL_TS_DIR)

from weight_compression import compare_compression, fp16_compress, fp16_decompress  # noqa: E402
from gps_sensor_validator import GPSSensorValidator  # noqa: E402

CKPT = os.path.join(_THIS_DIR, "checkpoints", "gps_regression_server_round_3.pt")
DATA = os.path.join(_REPO_ROOT, "data", "waypoint_injection")
TRAIN_GPS = os.path.join(DATA, "mission_2_wp_23_attack_add_wp_5_alt_0005_gps.csv")
TRAIN_IMU = os.path.join(DATA, "mission_2_wp_23_attack_add_wp_5_alt_0005_imu.csv")
WP7_GPS = os.path.join(DATA, "mission_2_wp_23_attack_add_wp_7_alt_0001_gps.csv")
WP7_IMU = os.path.join(DATA, "mission_2_wp_23_attack_add_wp_7_alt_0001_imu.csv")
CALIB_GPS = os.path.join(_THIS_DIR, "_calib_gps.csv")
CALIB_IMU = os.path.join(_THIS_DIR, "_calib_imu.csv")


def main():
    ckpt = torch.load(CKPT, map_location="cpu", weights_only=False)
    state_dict = ckpt["model_state_dict"]

    comp = compare_compression(state_dict, topk_fraction=0.1)
    print("Compression results (GPS/IMU regression LSTM, 55,724 params):")
    for k, v in comp.items():
        print(f"  {k}: {v}")

    # Functional check: does the fp16-compressed model produce the same
    # attack-window flags as the original?
    fp16_payload, _ = fp16_compress(state_dict)
    fp16_state = fp16_decompress(fp16_payload)

    def make_validator(sd):
        v = GPSSensorValidator(checkpoint_path=CKPT)  # loads original first
        v.model.load_state_dict(sd)  # then overwrite with (possibly reconstructed) weights
        v.model.eval()
        return v

    orig = make_validator(state_dict)
    orig.fit_normalization(TRAIN_GPS, TRAIN_IMU)
    orig.calibrate(CALIB_GPS, CALIB_IMU, k=4.0)
    r_orig = orig.score(WP7_GPS, WP7_IMU)

    comp_v = make_validator(fp16_state)
    comp_v.feature_means, comp_v.feature_stds = orig.feature_means, orig.feature_stds
    comp_v.threshold = orig.threshold
    r_comp = comp_v.score(WP7_GPS, WP7_IMU)

    orig_flags = set(i for i, f in enumerate(r_orig.is_attack) if f)
    comp_flags = set(i for i, f in enumerate(r_comp.is_attack) if f)
    print(f"\nOriginal (fp32) flagged windows on wp7 (unseen): {sorted(orig_flags)}")
    print(f"fp16-compressed model flagged windows on wp7 (unseen): {sorted(comp_flags)}")
    print(f"Identical detections: {orig_flags == comp_flags}")

    result = {
        "compression": comp,
        "orig_flagged_windows": sorted(orig_flags),
        "fp16_flagged_windows": sorted(comp_flags),
        "detections_identical": orig_flags == comp_flags,
    }
    with open(os.path.join(_THIS_DIR, "compression_eval_results.json"), "w") as f:
        json.dump(result, f, indent=2)
    print("\nSaved compression_eval_results.json")


if __name__ == "__main__":
    main()
