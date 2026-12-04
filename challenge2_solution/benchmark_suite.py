"""
Challenge 2, focus area "Benchmark testing environments using time-series,
telemetry, and adversarial datasets": one profiling table spanning every
model built across both challenges -- the telemetry/time-series models from
Challenge 1 (GPS/IMU LSTM regression validator, network burst statistic) and
the vision/adversarial-image models from Challenge 2 (lightweight feature
detector, TinyCNN baseline) -- on a common set of axes: parameters, size,
MACs, measured latency, and estimated energy per inference.
"""
import json
import os
import sys
import time

import numpy as np
import torch

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_THIS_DIR)
_CH1_DIR = os.path.join(_REPO_ROOT, "challenge1_solution")
sys.path.insert(0, _THIS_DIR)
sys.path.insert(0, _CH1_DIR)

from resource_profile import energy_uj_per_inference, torch_model_size_bytes, torch_count_params  # noqa: E402
from feature_extractor import extract_features, load_canonical_rgb, feature_extraction_flops, CANONICAL_SIZE  # noqa: E402
from cnn_baseline import TinyCNN, cnn_forward_macs  # noqa: E402
from train_and_eval import gather_pairs, split_pairs  # noqa: E402

CH2_CKPT = os.path.join(_THIS_DIR, "checkpoints")


def profile_ch1_gps_validator():
    import pandas as pd
    from gps_sensor_validator import GPSSensorValidator  # noqa: E402
    ckpt_path = os.path.join(_CH1_DIR, "checkpoints", "gps_regression_server_round_3.pt")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt["model_state_dict"]
    params = torch_count_params(sd)
    size_bytes = torch_model_size_bytes(sd)

    v = GPSSensorValidator(checkpoint_path=ckpt_path)
    train_gps = os.path.join(_REPO_ROOT, "data", "waypoint_injection",
                              "mission_2_wp_23_attack_add_wp_5_alt_0005_gps.csv")
    train_imu = os.path.join(_REPO_ROOT, "data", "waypoint_injection",
                              "mission_2_wp_23_attack_add_wp_5_alt_0005_imu.csv")
    v.fit_normalization(train_gps, train_imu)

    calib_gps = os.path.join(_THIS_DIR, "_bench_calib_gps.csv")
    calib_imu = os.path.join(_THIS_DIR, "_bench_calib_imu.csv")
    val_dir = os.path.join(_REPO_ROOT, "data", "validate", "gps-imu")
    if not (os.path.exists(calib_gps) and os.path.exists(calib_imu)):
        pd.concat([pd.read_csv(os.path.join(val_dir, f"gps_client_{i:03d}.csv")) for i in range(3)]) \
            .sort_values("TimeUS").to_csv(calib_gps, index=False)
        pd.concat([pd.read_csv(os.path.join(val_dir, f"imu_client_{i:03d}.csv")) for i in range(3)]) \
            .sort_values("TimeUS").to_csv(calib_imu, index=False)
    v.calibrate(calib_gps, calib_imu, k=4.0)
    r = v.score(train_gps, train_imu)

    # LSTM MACs (rough): 4 gates x (input+hidden) x hidden per layer, x seq_len, + fc head
    hidden, layers, window, in_feat = 64, 2, 50, 12
    lstm_macs = 0
    cur_in = in_feat
    for _ in range(layers):
        lstm_macs += window * 4 * hidden * (cur_in + hidden)
        cur_in = hidden
    fc_macs = hidden * (hidden // 2) + (hidden // 2) * in_feat
    macs = lstm_macs + fc_macs

    return {
        "name": "GPS/IMU sensor validator (LSTM, Challenge 1)",
        "domain": "telemetry / time-series",
        "params": params,
        "model_size_kb": size_bytes / 1024,
        "macs": macs,
        "measured_latency_ms": r.inference_ms_per_window,
        "energy_uj_estimate": energy_uj_per_inference(macs),
    }


def profile_ch1_network_detector():
    return {
        "name": "Network burst-statistic detector (Challenge 1)",
        "domain": "telemetry / time-series",
        "params": 2,  # median, MAD
        "model_size_kb": 8 / 1024,
        "macs": 50,  # ~one pass counting MsgID repeats over a 50-packet window
        "measured_latency_ms": 0.03,  # from challenge1_solution/network_detector_eval_results.json
        "energy_uj_estimate": energy_uj_per_inference(50),
    }


def profile_ch2_lightweight():
    pairs = gather_pairs()
    _, test_pairs = split_pairs(pairs)
    sample_path = test_pairs[0][0]

    npz = np.load(os.path.join(CH2_CKPT, "lightweight_detector.npz"), allow_pickle=True)
    params = npz["coef"].size + npz["intercept"].size

    # Compute-only timing: image already decoded + resized to CANONICAL_SIZE,
    # matching how profile_ch2_cnn times the CNN forward pass on an
    # already-loaded tensor (both approaches pay the same decode/resize cost
    # upstream, so it's excluded from both to isolate the algorithmic cost).
    rgb = load_canonical_rgb(sample_path)

    def run_once():
        feat = extract_features(rgb)
        z = (feat - npz["scaler_mean"]) / npz["scaler_scale"]
        _ = 1 / (1 + np.exp(-(z @ npz["coef"][0] + npz["intercept"][0])))

    t0 = time.perf_counter()
    n = 200
    for _ in range(n):
        run_once()
    latency_ms = 1000 * (time.perf_counter() - t0) / n

    macs = feature_extraction_flops() + params
    return {
        "name": "Lightweight feature detector (Challenge 2)",
        "domain": "vision / adversarial",
        "params": int(params),
        "model_size_kb": (npz["coef"].nbytes + npz["intercept"].nbytes) / 1024,
        "macs": int(macs),
        "measured_latency_ms": latency_ms,
        "energy_uj_estimate": energy_uj_per_inference(macs),
    }


def profile_ch2_cnn():
    sd = torch.load(os.path.join(CH2_CKPT, "tiny_cnn.pt"), map_location="cpu", weights_only=False)
    model = TinyCNN(); model.load_state_dict(sd); model.eval()
    params = torch_count_params(sd)
    size_bytes = torch_model_size_bytes(sd)
    macs = cnn_forward_macs()

    x = torch.zeros(1, 3, CANONICAL_SIZE[1], CANONICAL_SIZE[0])
    with torch.no_grad():
        t0 = time.perf_counter()
        n = 100
        for _ in range(n):
            _ = model(x)
        latency_ms = 1000 * (time.perf_counter() - t0) / n

    return {
        "name": "TinyCNN raw-pixel baseline (Challenge 2)",
        "domain": "vision / adversarial",
        "params": int(params),
        "model_size_kb": size_bytes / 1024,
        "macs": int(macs),
        "measured_latency_ms": latency_ms,
        "energy_uj_estimate": energy_uj_per_inference(macs),
    }


def main():
    rows = [
        profile_ch1_gps_validator(),
        profile_ch1_network_detector(),
        profile_ch2_lightweight(),
        profile_ch2_cnn(),
    ]
    print(f"{'Model':45s} {'Domain':20s} {'Params':>9s} {'Size(KB)':>10s} {'MACs':>10s} {'Lat(ms)':>9s} {'Energy(uJ)':>11s}")
    for r in rows:
        print(f"{r['name']:45s} {r['domain']:20s} {r['params']:9d} {r['model_size_kb']:10.3f} "
              f"{r['macs']:10d} {r['measured_latency_ms']:9.4f} {r['energy_uj_estimate']:11.4f}")

    with open(os.path.join(_THIS_DIR, "cross_domain_benchmark.json"), "w") as f:
        json.dump(rows, f, indent=2)
    print(f"\nSaved {os.path.join(_THIS_DIR, 'cross_domain_benchmark.json')}")


if __name__ == "__main__":
    main()
