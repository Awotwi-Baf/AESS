"""
Sweep k for NetworkBurstValidator's threshold -- k=6.0 was never independently
tuned (flagged honestly in this project's own calibration audit). Same method
used to find k=8.0 for mission-plan-deviation and slack_k=0.5 for CUSUM:
calibrate on wp5, score every held-out real mission, find the smallest k that
still clears false alarms everywhere, and see what recall it buys back.
"""
import json
import os
import sys

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_THIS_DIR)
sys.path.insert(0, _THIS_DIR)

from network_detector import NetworkBurstValidator  # noqa: E402

DATA = os.path.join(_REPO_ROOT, "data", "network_packets")
TRAIN_FILE = os.path.join(DATA, "mission_2_wp_23_attack_add_wp_5_alt_0005_labeled.csv")

TEST_FILES = {
    "wp5_in_sample": TRAIN_FILE,
    "wp7_unseen": os.path.join(DATA, "mission_2_wp_23_attack_add_wp_7_alt_0001_labeled.csv"),
    "wp_20_unseen": os.path.join(DATA, "mission_2_wp_23_attack_add_wp_20_alt_0058_labeled.csv"),
}

K_VALUES = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 7.0, 8.0]


def main():
    results = {}
    for k in K_VALUES:
        det = NetworkBurstValidator(window_size=50, overlap=25, k=k)
        threshold = det.calibrate(TRAIN_FILE)
        row = {"threshold": round(threshold, 2)}
        for name, f in TEST_FILES.items():
            r = det.score(f)
            m = r.metrics()
            row[name] = {
                "precision": round(m["precision"], 3),
                "recall": round(m["recall"], 3),
                "f1": round(m["f1"], 3),
                "false_alarm_rate": round(m["false_alarm_rate"], 5),
                "fp": m["fp"],
            }
        results[f"k={k}"] = row
        print(f"k={k:<4} threshold={threshold:6.2f}  "
              f"wp5: P={row['wp5_in_sample']['precision']:.3f} R={row['wp5_in_sample']['recall']:.3f} F1={row['wp5_in_sample']['f1']:.3f} FP={row['wp5_in_sample']['fp']}  |  "
              f"wp7: P={row['wp7_unseen']['precision']:.3f} R={row['wp7_unseen']['recall']:.3f} F1={row['wp7_unseen']['f1']:.3f} FP={row['wp7_unseen']['fp']}  |  "
              f"wp_20: P={row['wp_20_unseen']['precision']:.3f} R={row['wp_20_unseen']['recall']:.3f} F1={row['wp_20_unseen']['f1']:.3f} FP={row['wp_20_unseen']['fp']}")

    out_path = os.path.join(_THIS_DIR, "network_k_sweep_results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
