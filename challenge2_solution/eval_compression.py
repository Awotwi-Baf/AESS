"""
Compresses the TinyCNN baseline's weights (fp16 + top-k sparsification,
reusing the mechanism already built and verified for Challenge 1) and checks
whether compression changes its predictions on the held-out test split --
not just whether it shrinks the file.
"""
import json
import os
import sys

import numpy as np
import torch

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_THIS_DIR)
sys.path.insert(0, _THIS_DIR)
sys.path.insert(0, os.path.join(_REPO_ROOT, "challenge1_solution"))

from cnn_baseline import TinyCNN  # noqa: E402
from train_and_eval import gather_pairs, split_pairs, load_split_arrays  # noqa: E402
from weight_compression import compare_compression, fp16_compress, fp16_decompress  # noqa: E402  (from challenge1_solution)

CKPT = os.path.join(_THIS_DIR, "checkpoints", "tiny_cnn.pt")


def main():
    state_dict = torch.load(CKPT, map_location="cpu", weights_only=False)
    comp = compare_compression(state_dict, topk_fraction=0.1)

    pairs = gather_pairs()
    _, test_pairs = split_pairs(pairs)
    test_rgb, test_y = load_split_arrays(test_pairs)
    X = torch.tensor(test_rgb.transpose(0, 3, 1, 2), dtype=torch.float32)

    orig_model = TinyCNN(); orig_model.load_state_dict(state_dict); orig_model.eval()
    with torch.no_grad():
        orig_pred = (torch.sigmoid(orig_model(X)) >= 0.5).numpy().astype(int)

    fp16_payload, _ = fp16_compress(state_dict)
    fp16_state = fp16_decompress(fp16_payload)
    fp16_model = TinyCNN(); fp16_model.load_state_dict(fp16_state); fp16_model.eval()
    with torch.no_grad():
        fp16_pred = (torch.sigmoid(fp16_model(X)) >= 0.5).numpy().astype(int)

    identical = bool(np.array_equal(orig_pred, fp16_pred))
    agree_frac = float((orig_pred == fp16_pred).mean())

    out = {
        "compression": comp,
        "num_test_frames": int(len(test_y)),
        "fp16_predictions_identical_to_original": identical,
        "fp16_prediction_agreement_fraction": agree_frac,
    }
    with open(os.path.join(_THIS_DIR, "compression_eval_results.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
