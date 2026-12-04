import os
import sys
import json

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_THIS_DIR)
sys.path.insert(0, _THIS_DIR)

from network_detector import NetworkBurstValidator  # noqa: E402

DATA = os.path.join(_REPO_ROOT, "data", "network_packets")
TRAIN_FILE = os.path.join(DATA, "mission_2_wp_23_attack_add_wp_5_alt_0005_labeled.csv")
UNSEEN_FILE = os.path.join(DATA, "mission_2_wp_23_attack_add_wp_7_alt_0001_labeled.csv")


def main():
    detector = NetworkBurstValidator(window_size=50, overlap=25, k=3.0)
    threshold = detector.calibrate(TRAIN_FILE)
    print(f"Calibrated on wp5 normal traffic: median={detector.calib_median} "
          f"mad={detector.calib_mad} -> threshold={threshold:.1f}")
    print(f"Federated update size per client: {detector.update_size_bytes()} bytes "
          f"(vs {53569*4} bytes for the LSTM classifier's weights)")

    results = {}
    for name, f in [("wp5_in_sample", TRAIN_FILE), ("wp7_unseen_scenario", UNSEEN_FILE)]:
        r = detector.score(f)
        m = r.metrics()
        print(f"\n[{name}] windows={len(r.max_repeat_count)} "
              f"scoring={r.scoring_ms_per_window:.4f} ms/window")
        print(f"  {m}")
        results[name] = {"num_windows": int(len(r.max_repeat_count)), **m}

    with open(os.path.join(_THIS_DIR, "network_detector_eval_results.json"), "w") as f:
        json.dump({
            "threshold": threshold,
            "calib_median": detector.calib_median,
            "calib_mad": detector.calib_mad,
            "update_size_bytes": detector.update_size_bytes(),
            "results": results,
        }, f, indent=2)
    print("\nSaved network_detector_eval_results.json")


if __name__ == "__main__":
    main()
