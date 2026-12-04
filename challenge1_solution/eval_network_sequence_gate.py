"""
Evaluates the sequence-alternation gate (network_sequence_gate.py) stacked
on top of the burst detector (network_detector.py, k=3.0) on all three
labeled missions. The gate's threshold is calibrated on wp5 only, then
applied unchanged to the held-out wp7 and wp_20 missions.
"""
import json
import os
import sys

import numpy as np

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _THIS_DIR)

from network_detector import NetworkBurstValidator  # noqa: E402
from network_sequence_gate import SequenceAlternationGate  # noqa: E402

DATA = os.path.join(os.path.dirname(_THIS_DIR), "data", "network_packets")
MISSIONS = {
    "wp5_in_sample": os.path.join(DATA, "mission_2_wp_23_attack_add_wp_5_alt_0005_labeled.csv"),
    "wp7_unseen": os.path.join(DATA, "mission_2_wp_23_attack_add_wp_7_alt_0001_labeled.csv"),
    "wp_20_unseen": os.path.join(DATA, "mission_2_wp_23_attack_add_wp_20_alt_0058_labeled.csv"),
}
TRAIN_PACKETS = MISSIONS["wp5_in_sample"]


def metrics_from(is_pred, is_true):
    tp = int(np.sum(is_pred & is_true))
    fp = int(np.sum(is_pred & ~is_true))
    fn = int(np.sum(~is_pred & is_true))
    tn = int(np.sum(~is_pred & ~is_true))
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    far = fp / (fp + tn) if (fp + tn) else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": precision, "recall": recall, "f1": f1, "false_alarm_rate": far}


def main():
    burst = NetworkBurstValidator(window_size=50, overlap=25, k=3.0)
    burst.calibrate(TRAIN_PACKETS)

    gate = SequenceAlternationGate(window_size=50, overlap=25)
    gate_threshold = gate.calibrate(TRAIN_PACKETS, burst)

    print("=" * 72)
    print("SEQUENCE-ALTERNATION GATE -- stacked on the burst detector (k=3.0)")
    print(f"gate threshold (calibrated on wp5's own flagged windows, unsupervised): {gate_threshold:.3f}")
    print("=" * 72)

    results = {"gate_threshold": gate_threshold, "missions": {}}
    for name, path in MISSIONS.items():
        burst_result = burst.score(path)
        before = metrics_from(burst_result.is_attack_pred, burst_result.is_attack_true)
        gated_pred = gate.apply(path, burst_result)
        after = metrics_from(gated_pred, burst_result.is_attack_true)

        print(f"\n[{name}]")
        print(f"  before gate: precision={before['precision']:.3f} recall={before['recall']:.3f} "
              f"f1={before['f1']:.3f} fp={before['fp']} fn={before['fn']}")
        print(f"  after  gate: precision={after['precision']:.3f} recall={after['recall']:.3f} "
              f"f1={after['f1']:.3f} fp={after['fp']} fn={after['fn']}")

        results["missions"][name] = {"before": before, "after": after}

    out_path = os.path.join(_THIS_DIR, "network_sequence_gate_eval_results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
