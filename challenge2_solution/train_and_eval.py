"""
Loads the paired clean/adversarial payload images, splits by PAIR (so a
frame's clean and adversarial versions always land in the same split -- no
train/test leakage of the same scene), trains both the lightweight
feature+logistic-regression detector and the TinyCNN baseline, and reports
honest held-out metrics for each.
"""
import glob
import json
import os
import time

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix, roc_auc_score

import torch
import torch.nn as nn

from feature_extractor import load_canonical_rgb, extract_features, FEATURE_NAMES, CANONICAL_SIZE
from cnn_baseline import TinyCNN

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_THIS_DIR)
CLEAN_DIR = os.path.join(_REPO_ROOT, "data", "payload", "images", "clean")
NOISE_DIR = os.path.join(_REPO_ROOT, "data", "payload", "images", "noise")

SEED = 42
TEST_FRACTION = 0.3


def gather_pairs():
    clean_files = sorted(glob.glob(os.path.join(CLEAN_DIR, "*.jpg")))
    pairs = []
    for cf in clean_files:
        base = os.path.basename(cf)
        nf = os.path.join(NOISE_DIR, base + "_adv.png")
        if os.path.exists(nf):
            pairs.append((cf, nf))
    return pairs


def split_pairs(pairs, seed=SEED, test_fraction=TEST_FRACTION):
    rng = np.random.RandomState(seed)
    idx = rng.permutation(len(pairs))
    n_test = int(len(pairs) * test_fraction)
    test_idx = set(idx[:n_test].tolist())
    train_pairs, test_pairs = [], []
    for i, p in enumerate(pairs):
        (test_pairs if i in test_idx else train_pairs).append(p)
    return train_pairs, test_pairs


def load_split_arrays(pairs):
    """Returns rgb array (N,H,W,3) float32 and label array (N,) -- 0=clean, 1=adversarial."""
    rgbs, labels = [], []
    for cf, nf in pairs:
        rgbs.append(load_canonical_rgb(cf)); labels.append(0)
        rgbs.append(load_canonical_rgb(nf)); labels.append(1)
    return np.stack(rgbs), np.array(labels, dtype=np.int64)


def features_for(rgbs):
    return np.stack([extract_features(im) for im in rgbs])


def eval_predictions(y_true, y_pred, y_score=None):
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    out = {
        "precision": float(p), "recall": float(r), "f1": float(f1),
        "accuracy": float((y_true == y_pred).mean()),
        "false_alarm_rate": float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0,
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
    }
    if y_score is not None:
        try:
            out["roc_auc"] = float(roc_auc_score(y_true, y_score))
        except ValueError:
            out["roc_auc"] = None
    return out


def train_lightweight(train_rgb, train_y, test_rgb, test_y):
    Xtr, Xte = features_for(train_rgb), features_for(test_rgb)
    scaler = StandardScaler().fit(Xtr)
    Xtr_s, Xte_s = scaler.transform(Xtr), scaler.transform(Xte)

    clf = LogisticRegression(max_iter=1000).fit(Xtr_s, train_y)

    t0 = time.perf_counter()
    for _ in range(200):
        clf.predict_proba(Xte_s[:1])
    per_inference_ms = 1000 * (time.perf_counter() - t0) / 200

    score = clf.predict_proba(Xte_s)[:, 1]
    pred = (score >= 0.5).astype(int)
    metrics = eval_predictions(test_y, pred, score)
    metrics["inference_ms_per_frame_classifier_only"] = per_inference_ms

    return clf, scaler, metrics, Xtr, Xte


def train_cnn(train_rgb, train_y, test_rgb, test_y, epochs=15):
    device = torch.device("cpu")
    model = TinyCNN().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    crit = nn.BCEWithLogitsLoss()

    Xtr = torch.tensor(train_rgb.transpose(0, 3, 1, 2), dtype=torch.float32)
    ytr = torch.tensor(train_y, dtype=torch.float32)
    Xte = torch.tensor(test_rgb.transpose(0, 3, 1, 2), dtype=torch.float32)
    yte = torch.tensor(test_y, dtype=torch.float32)

    model.train()
    n = Xtr.shape[0]
    batch_size = 16
    for epoch in range(epochs):
        perm = torch.randperm(n)
        total_loss = 0.0
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            opt.zero_grad()
            out = model(Xtr[idx])
            loss = crit(out, ytr[idx])
            loss.backward()
            opt.step()
            total_loss += loss.item() * len(idx)
        if epoch == epochs - 1:
            print(f"  CNN final train loss: {total_loss / n:.4f}")

    model.eval()
    with torch.no_grad():
        logits = model(Xte)
        score = torch.sigmoid(logits).numpy()
        pred = (score >= 0.5).astype(int)

        t0 = time.perf_counter()
        for i in range(200):
            _ = model(Xte[i % Xte.shape[0]: i % Xte.shape[0] + 1])
        per_inference_ms = 1000 * (time.perf_counter() - t0) / 200

    metrics = eval_predictions(test_y, pred, score)
    metrics["inference_ms_per_frame_classifier_only"] = per_inference_ms
    return model, metrics


def main():
    print("Gathering clean/adversarial pairs...")
    pairs = gather_pairs()
    print(f"Found {len(pairs)} paired frames.")
    train_pairs, test_pairs = split_pairs(pairs)
    print(f"Split: {len(train_pairs)} train pairs / {len(test_pairs)} test pairs "
          f"({len(train_pairs)*2} / {len(test_pairs)*2} images).")

    print("Loading + resizing images...")
    train_rgb, train_y = load_split_arrays(train_pairs)
    test_rgb, test_y = load_split_arrays(test_pairs)

    print("\n=== Lightweight feature + logistic regression detector ===")
    clf, scaler, lw_metrics, Xtr_feat, Xte_feat = train_lightweight(train_rgb, train_y, test_rgb, test_y)
    print(json.dumps(lw_metrics, indent=2))

    print("\n=== TinyCNN baseline (raw pixels) ===")
    cnn_model, cnn_metrics = train_cnn(train_rgb, train_y, test_rgb, test_y)
    print(json.dumps(cnn_metrics, indent=2))

    # --- save artifacts ---
    ckpt_dir = os.path.join(_THIS_DIR, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    np.savez(os.path.join(ckpt_dir, "lightweight_detector.npz"),
              coef=clf.coef_, intercept=clf.intercept_,
              scaler_mean=scaler.mean_, scaler_scale=scaler.scale_,
              feature_names=np.array(FEATURE_NAMES))
    torch.save(cnn_model.state_dict(), os.path.join(ckpt_dir, "tiny_cnn.pt"))

    results = {
        "num_pairs_total": len(pairs),
        "num_train_pairs": len(train_pairs),
        "num_test_pairs": len(test_pairs),
        "canonical_size": list(CANONICAL_SIZE),
        "feature_names": FEATURE_NAMES,
        "lightweight_detector": lw_metrics,
        "cnn_baseline": cnn_metrics,
    }
    with open(os.path.join(_THIS_DIR, "detector_training_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved results to {os.path.join(_THIS_DIR, 'detector_training_results.json')}")
    print(f"Saved checkpoints to {ckpt_dir}")


if __name__ == "__main__":
    main()
