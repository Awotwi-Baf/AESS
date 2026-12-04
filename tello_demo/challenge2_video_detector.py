# -*- coding: utf-8 -*-
"""
Tello adaptation of challenge2_solution -- and the one piece of this demo
that is GENUINE, UNMODIFIED CODE REUSE rather than a rewrite.

Challenge 2's detector (feature_extractor.py + the trained logistic-
regression weights in checkpoints/lightweight_detector.npz) operates on
video frames, not flight telemetry. It has no dependency on GPS, MAVLink,
or anything else that doesn't exist on the Tello -- a camera is a camera.
This module imports the ORIGINAL feature_extractor.py directly from
challenge2_solution/ (no copy, no reimplementation) and loads the actual
trained weights, then applies both to frames pulled from the Tello's live
video stream instead of the static VisDrone clean/adversarial image pairs
the model was trained on.

This is exactly the point made when the platform question first came up:
Challenge 2 transfers to Tello with essentially no adaptation, because it
was never tied to a GPS-equipped autopilot in the first place.
"""
import os
import sys

import numpy as np

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_CH2_DIR = os.path.abspath(os.path.join(_THIS_DIR, '..', 'challenge2_solution'))
if _CH2_DIR not in sys.path:
    sys.path.insert(0, _CH2_DIR)

from feature_extractor import CANONICAL_SIZE, extract_features, FEATURE_NAMES  # noqa: E402

_CKPT_PATH = os.path.join(_CH2_DIR, 'checkpoints', 'lightweight_detector.npz')


class TelloFrameDetector:
    """Loads the actual trained Challenge 2 weights and classifies frames
    from the Tello's own video feed as clean or adversarially perturbed."""

    def __init__(self, checkpoint_path=_CKPT_PATH):
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(
                f"Challenge 2 checkpoint not found at {checkpoint_path}. "
                "Run challenge2_solution/train_and_eval.py first to produce it."
            )
        ckpt = np.load(checkpoint_path, allow_pickle=True)
        self.coef = ckpt['coef']              # shape (1, n_features)
        self.intercept = ckpt['intercept']    # shape (1,)
        self.scaler_mean = ckpt['scaler_mean']
        self.scaler_scale = ckpt['scaler_scale']
        self.feature_names = list(ckpt['feature_names'])

    def _preprocess(self, frame_rgb_uint8: np.ndarray) -> np.ndarray:
        """frame_rgb_uint8: (H, W, 3) uint8 RGB frame straight off the
        Tello video stream (any source resolution -- djitellopy frames are
        960x720). Resized to the model's canonical size exactly like the
        original training pipeline resizes every image regardless of
        source resolution, so no resolution-based shortcut is introduced."""
        import cv2
        resized = cv2.resize(frame_rgb_uint8, CANONICAL_SIZE, interpolation=cv2.INTER_LINEAR)
        return resized.astype(np.float32) / 255.0

    def classify_frame(self, frame_rgb_uint8: np.ndarray):
        """Returns (is_adversarial: bool, probability: float, features: dict)."""
        rgb = self._preprocess(frame_rgb_uint8)
        feats = extract_features(rgb)  # the ACTUAL Challenge 2 feature code

        x_scaled = (feats - self.scaler_mean) / self.scaler_scale
        logit = float(np.dot(self.coef[0], x_scaled) + self.intercept[0])
        prob = 1.0 / (1.0 + np.exp(-logit))
        is_adversarial = prob >= 0.5

        return is_adversarial, prob, dict(zip(self.feature_names, feats.tolist()))
