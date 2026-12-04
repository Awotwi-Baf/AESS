"""
Cheap, hand-engineered features for on-device adversarial-frame detection.

Design intent (Challenge 2, focus area "on-device feature engineering for
reduced flight-time computational load"): instead of running a CNN over raw
pixels, compute a handful of scalar statistics from ONE cheap high-pass
filter pass. Adversarial perturbations (small, dense, per-pixel noise
crafted to fool a downstream classifier/detector) systematically raise
high-frequency energy and local noise level relative to a clean frame, even
when the perturbation is visually near-imperceptible to a human.

IMPORTANT data-leakage note: in the raw dataset, every adversarial image is
exactly 640x640 while clean images come in several source resolutions
(1920x1080, 1920x1078, 1360x765, 960x540). A classifier that saw raw pixel
dimensions could trivially "detect" the attack by resolution alone, which
would be a shortcut, not a real detector. To prevent that, every image
(both classes) is resized to the SAME canonical size with the SAME method
before any feature is computed, and no size/aspect-ratio feature is ever
extracted.
"""
import cv2
import numpy as np
from PIL import Image

CANONICAL_SIZE = (128, 128)  # (width, height), applied to every image regardless of class

FEATURE_NAMES = [
    "laplacian_energy",      # mean |Laplacian| over grayscale -- overall high-freq energy
    "noise_sigma_mad",       # robust noise-level estimate (Immerkaer 1996: MAD of Laplacian)
    "residual_variance",     # variance of (gray - gaussian_blur(gray))
    "laplacian_energy_r",
    "laplacian_energy_g",
    "laplacian_energy_b",
    "edge_density",          # fraction of pixels with |Laplacian| above a fixed percentile
    "intensity_std",         # global contrast (reference / normalizing feature)
]

_LAPLACIAN_KERNEL = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float32)


def load_canonical_rgb(path: str) -> np.ndarray:
    """Load an image and resize to CANONICAL_SIZE regardless of source resolution/format."""
    im = Image.open(path).convert("RGB").resize(CANONICAL_SIZE, Image.BILINEAR)
    return np.asarray(im, dtype=np.float32) / 255.0


def extract_features(rgb: np.ndarray) -> np.ndarray:
    """rgb: (H, W, 3) float32 in [0, 1], already resized to CANONICAL_SIZE."""
    gray = rgb.mean(axis=2, keepdims=True).astype(np.float32)

    # Stack gray+R+G+B into one 4-channel image and run the Laplacian ONCE --
    # this is how an on-device implementation would batch the channels too,
    # rather than paying four separate function-call overheads for the same
    # arithmetic. cv2.filter2D applies a 2D kernel independently per channel.
    stacked = np.concatenate([gray, rgb.astype(np.float32)], axis=2)  # (H, W, 4): gray,R,G,B
    lap_stacked = cv2.filter2D(stacked, cv2.CV_32F, _LAPLACIAN_KERNEL, borderType=cv2.BORDER_REFLECT)
    lap_abs_stacked = np.abs(lap_stacked)

    lap_abs = lap_abs_stacked[:, :, 0]
    laplacian_energy = float(lap_abs.mean())
    # Immerkaer (1996) fast noise-variance estimator: robust to real image edges
    # because it uses the median (MAD), not the mean, of the high-pass response.
    noise_sigma_mad = float(np.median(lap_abs) / 0.6745)

    gray2d = gray[:, :, 0]
    blurred = cv2.GaussianBlur(gray2d, ksize=(0, 0), sigmaX=1.0)
    residual = gray2d - blurred
    residual_variance = float(residual.var())

    lap_r = float(lap_abs_stacked[:, :, 1].mean())
    lap_g = float(lap_abs_stacked[:, :, 2].mean())
    lap_b = float(lap_abs_stacked[:, :, 3].mean())

    # A fixed multiple of the robust noise estimate stands in for a percentile
    # threshold here -- np.percentile requires an O(n log n) sort, which is
    # both slower in practice and not reflected in the MAC-based cost model
    # used for the resource benchmark below; this is O(n) like everything else.
    edge_density = float((lap_abs > 4.0 * noise_sigma_mad).mean())
    intensity_std = float(gray2d.std())

    return np.array([
        laplacian_energy, noise_sigma_mad, residual_variance,
        lap_r, lap_g, lap_b, edge_density, intensity_std,
    ], dtype=np.float32)


def extract_features_from_path(path: str) -> np.ndarray:
    return extract_features(load_canonical_rgb(path))


# ---------------------------------------------------------------- FLOP accounting
def feature_extraction_flops(h: int = CANONICAL_SIZE[1], w: int = CANONICAL_SIZE[0]) -> int:
    """
    Rough MAC count for the feature pipeline, used for the resource benchmark.
    Laplacian: 9 taps (only 5 nonzero) per pixel, applied 4x (gray + 3 channels).
    Gaussian blur (sigma=1, ~5x5 effective kernel via scipy's truncated Gaussian): ~25 taps, 1x.
    """
    laplacian_taps = 5  # nonzero entries in the 3x3 stencil
    n_pixels = h * w
    laplacian_macs = 4 * n_pixels * laplacian_taps  # gray + R + G + B
    gaussian_macs = n_pixels * 25
    return laplacian_macs + gaussian_macs
