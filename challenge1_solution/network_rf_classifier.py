"""
Random Forest classifier for the network packet attack signature -- built
after the calibrated burst statistic (network_detector.py) was shown to
have a real structural limit: wp_20's real attack bursts the same
MISSION_REQUEST/MISSION_ITEM_INT message types as wp7's genuine, one-time
mission upload (traced in this session), so a single "max MsgID repeat
count" number can't separate them. This adds the two signals that burst
count alone can't see: inter-arrival timing within the burst, and whether
the traffic is a real request/response handshake (alternating direction)
or one side flooding the same message repeatedly.

BALANCING: class_weight='balanced' during training, not synthetic
oversampling (SMOTE) or discarding normal data. With only ~7-50 real attack
windows per mission, SMOTE would interpolate within a near-empty feature
space and manufacture a false sense of balance; class weighting changes
what misclassifying the minority class costs during training without
fabricating or discarding real rows.

VALIDATION: leave-one-mission-out, not a random row split. Adjacent
overlapping windows from the same burst would leak across train/test under
a random shuffle and inflate the score -- same discipline as every other
detector in this project (calibrate on one real mission, test on another
genuinely unseen one).
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_THIS_DIR)
DATA = os.path.join(_REPO_ROOT, "data", "network_packets")

MISSIONS = {
    "wp5": os.path.join(DATA, "mission_2_wp_23_attack_add_wp_5_alt_0005_labeled.csv"),
    "wp7": os.path.join(DATA, "mission_2_wp_23_attack_add_wp_7_alt_0001_labeled.csv"),
    "wp_20": os.path.join(DATA, "mission_2_wp_23_attack_add_wp_20_alt_0058_labeled.csv"),
}

WINDOW_SIZE = 50
OVERLAP = 25
FEATURE_NAMES = [
    "msgid_max_repeat", "msgid_nunique",
    "interarrival_mean_ms", "interarrival_std_ms",
    "length_mean", "length_std",
    "src_port_switch_rate",
]


def extract_windows(path: str):
    df = pd.read_csv(path).sort_values("Timestamp").reset_index(drop=True)
    df["Timestamp"] = pd.to_datetime(df["Timestamp"])
    stride = WINDOW_SIZE - OVERLAP
    n = len(df)
    starts = list(range(0, max(n - WINDOW_SIZE, 0), stride))

    feats, labels = [], []
    for s in starts:
        w = df.iloc[s:s + WINDOW_SIZE]
        msgid_counts = w["MsgID"].value_counts()
        t = w["Timestamp"].to_numpy()
        gaps_ms = np.diff(t).astype("timedelta64[us]").astype(float) / 1000.0
        src_ports = w["SrcPort"].to_numpy()
        switches = np.sum(src_ports[1:] != src_ports[:-1])

        feats.append({
            "msgid_max_repeat": float(msgid_counts.max()),
            "msgid_nunique": float(w["MsgID"].nunique()),
            "interarrival_mean_ms": float(np.mean(gaps_ms)) if len(gaps_ms) else 0.0,
            "interarrival_std_ms": float(np.std(gaps_ms)) if len(gaps_ms) else 0.0,
            "length_mean": float(w["Length"].mean()),
            "length_std": float(w["Length"].std() or 0.0),
            "src_port_switch_rate": float(switches) / max(len(w) - 1, 1),
        })
        labels.append(int(w["Label"].any()))

    X = pd.DataFrame(feats, columns=FEATURE_NAMES)
    y = np.array(labels)
    return X, y


def main():
    per_mission = {name: extract_windows(path) for name, path in MISSIONS.items()}
    for name, (X, y) in per_mission.items():
        print(f"{name}: {len(y)} windows, {int(y.sum())} attack windows")

    print(f"\n{'=' * 70}\nLeave-one-mission-out, RandomForestClassifier(class_weight='balanced')\n{'=' * 70}")

    names = list(per_mission.keys())
    all_importances = []
    for test_name in names:
        train_names = [n for n in names if n != test_name]
        X_train = pd.concat([per_mission[n][0] for n in train_names], ignore_index=True)
        y_train = np.concatenate([per_mission[n][1] for n in train_names])
        X_test, y_test = per_mission[test_name]

        clf = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42)
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)

        precision, recall, f1, _ = precision_recall_fscore_support(
            y_test, y_pred, average="binary", zero_division=0)
        cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)

        print(f"\n[test={test_name}, train={'+'.join(train_names)}]")
        print(f"  train: {len(y_train)} windows ({int(y_train.sum())} attack)")
        print(f"  test:  {len(y_test)} windows ({int(y_test.sum())} attack)")
        print(f"  precision={precision:.3f} recall={recall:.3f} f1={f1:.3f}  tp={tp} fp={fp} fn={fn} tn={tn}")
        all_importances.append(clf.feature_importances_)

    print(f"\n{'=' * 70}\nFeature importances (mean across the 3 folds)\n{'=' * 70}")
    mean_imp = np.mean(all_importances, axis=0)
    for name, imp in sorted(zip(FEATURE_NAMES, mean_imp), key=lambda x: -x[1]):
        print(f"  {name:<24} {imp:.3f}")


if __name__ == "__main__":
    main()
