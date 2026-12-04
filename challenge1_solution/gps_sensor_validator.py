"""
GNSS/IMU sensor-validation anomaly detector for Challenge 1.

Wraps an FL-trained regression model (fl-time-series, config_regression) as
a lightweight next-state predictor. At inference time, the model's
prediction error (residual) on the real GPS/IMU stream is used as an
unsupervised anomaly score: large residual => the observed trajectory
deviates from learned normal flight dynamics => candidate GNSS spoofing /
sensor-inconsistency event.

This directly implements the RFP's "Attack detection (spoofing/jamming) via
signal and/or sensor validation" focus area, without needing attack labels
for the GPS/IMU stream (which the raw flight logs don't have).

Normalization statistics are fit ONCE on the training source (the same file
used to train the FL model) and reused for calibration and every subsequent
scoring call, so residuals are comparable across calls -- mirroring how a
real deployment would freeze normalization stats at training time.

MODEL ARCHITECTURE: defaults to LSTMModel (the original), but accepts any
model_cls following the same interface (input_size/hidden_size/num_layers/
output_size/dropout constructor, forward() returning (batch, output_size)) --
see models/gru_model.py for a lighter drop-in alternative explored per a
request to evaluate architectures other than LSTM. Swapping model_cls does
NOT change what the residual is blind to (see that file's docstring); it
only changes size/speed.
"""
import os
import sys
from dataclasses import dataclass, field
from typing import List, Optional, Type

import numpy as np
import torch

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_THIS_DIR)
_FL_TS_DIR = os.path.join(_REPO_ROOT, "fl-time-series")
for _p in (_FL_TS_DIR, _REPO_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from data_preprocessing_time_series import DataPreprocessorTimeSeries  # noqa: E402
from models.lstm_model import LSTMModel  # noqa: E402
from models.gru_model import GRUModel  # noqa: E402

GPS_FEATURES = ["Lat", "Lng", "Alt", "Spd", "GCrs", "VZ"]
IMU_FEATURES = ["GyrX", "GyrY", "GyrZ", "AccX", "AccY", "AccZ"]


@dataclass
class ScoreResult:
    timestamps: np.ndarray
    residuals: np.ndarray
    is_attack: np.ndarray
    inference_ms_per_window: float
    flagged_fraction: float = field(init=False)

    def __post_init__(self):
        self.flagged_fraction = float(self.is_attack.mean()) if len(self.is_attack) else 0.0


class GPSSensorValidator:
    """Lightweight, real-time GNSS/IMU sensor-validation anomaly detector."""

    def __init__(
        self,
        checkpoint_path: str,
        window_size: int = 50,
        overlap: int = 25,
        gps_features: Optional[List[str]] = None,
        imu_features: Optional[List[str]] = None,
        device: str = "cpu",
        model_cls: Type[torch.nn.Module] = LSTMModel,
    ):
        self.window_size = window_size
        self.overlap = overlap
        self.gps_features = gps_features or GPS_FEATURES
        self.imu_features = imu_features or IMU_FEATURES
        self.device = torch.device(device)

        ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        num_features = len(self.gps_features) + len(self.imu_features)
        self.model = model_cls(
            input_size=num_features, hidden_size=64, num_layers=2,
            output_size=num_features, dropout=0.2,
        )
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.to(self.device)
        self.model.eval()
        self.checkpoint_round = ckpt.get("round")

        # Frozen normalization stats (set by fit_normalization / calibrate)
        self.feature_means: Optional[np.ndarray] = None
        self.feature_stds: Optional[np.ndarray] = None

        # Calibrated detection threshold (set by calibrate)
        self.threshold: Optional[float] = None
        self.calib_median: Optional[float] = None
        self.calib_mad: Optional[float] = None

    def model_size_bytes(self) -> int:
        return sum(p.numel() * p.element_size() for p in self.model.parameters())

    def _preprocessor(self, gps_file: str, imu_file: str) -> DataPreprocessorTimeSeries:
        return DataPreprocessorTimeSeries(
            gps_file=gps_file,
            imu_file=imu_file,
            gps_features=self.gps_features,
            imu_features=self.imu_features,
            timestamp_col="TimeUS",
            sampling_strategy="downsample",
            use_labels=False,
        )

    def fit_normalization(self, gps_file: str, imu_file: str) -> None:
        """Freeze z-score normalization stats from a reference (training) file."""
        pre = self._preprocessor(gps_file, imu_file)
        merged_df, _ = pre.merge_data()
        data = merged_df[merged_df.attrs["feature_cols"]].values
        pre.normalize_data(data)  # computes + stores feature_means/stds on pre
        self.feature_means, self.feature_stds = pre.get_normalization_params()

    def _windows(self, gps_file: str, imu_file: str):
        if self.feature_means is None:
            raise RuntimeError("Call fit_normalization(...) before scoring.")
        pre = self._preprocessor(gps_file, imu_file)
        merged_df, labels = pre.merge_data()
        feature_cols = merged_df.attrs["feature_cols"]
        data = merged_df[feature_cols].values
        timestamps = merged_df["TimeUS"].values

        # Reuse frozen normalization stats instead of re-fitting on this file
        pre.feature_means, pre.feature_stds = self.feature_means, self.feature_stds
        data_norm = pre.normalize_data(data)

        X, y = pre.create_sliding_windows(data_norm, self.window_size, self.overlap, labels)
        stride = self.window_size - self.overlap
        end_ts = []
        for i in range(len(X)):
            end_idx = min(i * stride + self.window_size, len(timestamps) - 1)
            end_ts.append(timestamps[end_idx])
        return X, y, np.array(end_ts)

    def _residuals(self, gps_file: str, imu_file: str):
        X, y, ts = self._windows(gps_file, imu_file)
        import time
        with torch.no_grad():
            X_t = torch.tensor(X, dtype=torch.float32, device=self.device)
            y_t = torch.tensor(y, dtype=torch.float32, device=self.device)
            t0 = time.perf_counter()
            preds = self.model(X_t)
            elapsed = time.perf_counter() - t0
            residual = ((preds - y_t) ** 2).mean(dim=1).cpu().numpy()
        ms_per_window = 1000.0 * elapsed / max(len(X), 1)
        return residual, ts, ms_per_window

    def calibrate(self, gps_file: str, imu_file: str, k: float = 4.0) -> float:
        """
        Set the detection threshold from a held-out calibration stream using a
        robust statistic (median + k * MAD). Robust to the calibration stream
        itself containing a small number of attack windows.
        """
        residual, _, _ = self._residuals(gps_file, imu_file)
        median = float(np.median(residual))
        mad = float(np.median(np.abs(residual - median))) or 1e-6
        self.calib_median, self.calib_mad = median, mad
        self.threshold = median + k * 1.4826 * mad  # 1.4826*MAD ~= std for normal data
        return self.threshold

    def score(self, gps_file: str, imu_file: str) -> ScoreResult:
        if self.threshold is None:
            raise RuntimeError("Call calibrate(...) before score(...).")
        residual, ts, ms_per_window = self._residuals(gps_file, imu_file)
        is_attack = residual > self.threshold
        return ScoreResult(
            timestamps=ts, residuals=residual, is_attack=is_attack,
            inference_ms_per_window=ms_per_window,
        )
