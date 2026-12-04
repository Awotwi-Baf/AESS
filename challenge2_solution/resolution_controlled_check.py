"""
Robustness check: the main dataset has a confound where every adversarial
image is a uniform 640x640 while clean images come from several source
resolutions. Resizing everything to a common CANONICAL_SIZE prevents the
classifier from directly reading resolution, but it does NOT fully remove a
second-order cue -- different source resolutions get different amounts of
downsampling blur when resized to the same target size, and that blur
amount could itself be predictive.

This script isolates the 960x540 subset (171 of 502 pairs) -- the source
resolution whose downsampling factor to 128x128 (7.5x) is closest to the
adversarial images' fixed 640x640 -> 128x128 factor (5x) -- and retrains
from scratch on ONLY that resolution, so both classes are downsampled by
a similar amount. If the detector still clearly beats chance here, the
confound is not the primary source of its accuracy.
"""
import glob
import json
import os
import sys

import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_THIS_DIR)
sys.path.insert(0, _THIS_DIR)

from feature_extractor import load_canonical_rgb, extract_features  # noqa: E402
from train_and_eval import gather_pairs, split_pairs, eval_predictions  # noqa: E402

TARGET_RES = (960, 540)


def main():
    all_pairs = gather_pairs()
    filtered = [(cf, nf) for cf, nf in all_pairs if Image.open(cf).size == TARGET_RES]
    print(f"Resolution-controlled subset: {len(filtered)} pairs (source resolution {TARGET_RES} only)")

    train_pairs, test_pairs = split_pairs(filtered, seed=42, test_fraction=0.3)
    print(f"Split: {len(train_pairs)} train / {len(test_pairs)} test pairs")

    def load_arrays(pairs):
        rgbs, labels = [], []
        for cf, nf in pairs:
            rgbs.append(load_canonical_rgb(cf)); labels.append(0)
            rgbs.append(load_canonical_rgb(nf)); labels.append(1)
        return np.stack(rgbs), np.array(labels)

    train_rgb, train_y = load_arrays(train_pairs)
    test_rgb, test_y = load_arrays(test_pairs)

    Xtr = np.stack([extract_features(im) for im in train_rgb])
    Xte = np.stack([extract_features(im) for im in test_rgb])

    scaler = StandardScaler().fit(Xtr)
    clf = LogisticRegression(max_iter=1000).fit(scaler.transform(Xtr), train_y)

    score = clf.predict_proba(scaler.transform(Xte))[:, 1]
    pred = (score >= 0.5).astype(int)
    metrics = eval_predictions(test_y, pred, score)

    print("\nResolution-controlled result (960x540 source images only, both classes "
          "downsampled by a similar factor):")
    print(json.dumps(metrics, indent=2))

    with open(os.path.join(_THIS_DIR, "resolution_controlled_results.json"), "w") as f:
        json.dump({"target_resolution": list(TARGET_RES), "num_pairs": len(filtered),
                    "num_train_pairs": len(train_pairs), "num_test_pairs": len(test_pairs),
                    "metrics": metrics}, f, indent=2)


if __name__ == "__main__":
    main()
