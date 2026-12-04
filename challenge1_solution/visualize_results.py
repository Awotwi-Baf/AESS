"""
Visual evaluations for the Challenge 1 solution: confusion matrices, GPS
residual timelines, precision/recall/F1 bars, compression comparison, the
fusion alert timeline, and real-time headroom -- all computed fresh from the
detectors (not just re-plotting cached JSON numbers) and saved as PNGs.
"""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_THIS_DIR)
_FL_TS_DIR = os.path.join(_REPO_ROOT, "fl-time-series")
sys.path.insert(0, _THIS_DIR)
sys.path.insert(0, _FL_TS_DIR)

from gps_sensor_validator import GPSSensorValidator  # noqa: E402
from network_detector import NetworkBurstValidator  # noqa: E402
from weight_compression import compare_compression  # noqa: E402
from fusion import ThreatFusionEngine, ThreatLevel  # noqa: E402
import torch  # noqa: E402

OUT_DIR = os.path.join(_THIS_DIR, "evaluation_plots")
os.makedirs(OUT_DIR, exist_ok=True)

DATA = os.path.join(_REPO_ROOT, "data")
CKPT = os.path.join(_THIS_DIR, "checkpoints", "gps_regression_server_round_3.pt")
TRAIN_GPS = os.path.join(DATA, "waypoint_injection", "mission_2_wp_23_attack_add_wp_5_alt_0005_gps.csv")
TRAIN_IMU = os.path.join(DATA, "waypoint_injection", "mission_2_wp_23_attack_add_wp_5_alt_0005_imu.csv")
WP7_GPS = os.path.join(DATA, "waypoint_injection", "mission_2_wp_23_attack_add_wp_7_alt_0001_gps.csv")
WP7_IMU = os.path.join(DATA, "waypoint_injection", "mission_2_wp_23_attack_add_wp_7_alt_0001_imu.csv")
CALIB_GPS = os.path.join(_THIS_DIR, "_calib_gps.csv")
CALIB_IMU = os.path.join(_THIS_DIR, "_calib_imu.csv")
TRAIN_PACKETS = os.path.join(DATA, "network_packets", "mission_2_wp_23_attack_add_wp_5_alt_0005_labeled.csv")
WP7_PACKETS = os.path.join(DATA, "network_packets", "mission_2_wp_23_attack_add_wp_7_alt_0001_labeled.csv")
VAL_DIR = os.path.join(DATA, "validate", "gps-imu")

COLOR_NORMAL = "#3b6ea5"
COLOR_ATTACK = "#c0392b"
COLOR_GRID = "#888888"


def build_calibration_files():
    if os.path.exists(CALIB_GPS) and os.path.exists(CALIB_IMU):
        return
    gps_parts = [pd.read_csv(os.path.join(VAL_DIR, f"gps_client_{i:03d}.csv")) for i in range(3)]
    imu_parts = [pd.read_csv(os.path.join(VAL_DIR, f"imu_client_{i:03d}.csv")) for i in range(3)]
    pd.concat(gps_parts).sort_values("TimeUS").to_csv(CALIB_GPS, index=False)
    pd.concat(imu_parts).sort_values("TimeUS").to_csv(CALIB_IMU, index=False)


# ---------------------------------------------------------------- confusion matrix
def plot_confusion_matrices(net_result_wp5, net_result_wp7):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, res, title in [
        (axes[0], net_result_wp5, "Network detector -- wp5 (in-sample)"),
        (axes[1], net_result_wp7, "Network detector -- wp7 (UNSEEN)"),
    ]:
        m = res.metrics()
        cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
        im = ax.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                color = "white" if cm[i, j] > cm.max() / 2 else "black"
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", color=color, fontsize=13)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["pred normal", "pred attack"])
        ax.set_yticks([0, 1]); ax.set_yticklabels(["true normal", "true attack"])
        ax.set_title(f"{title}\nP={m['precision']:.2f} R={m['recall']:.2f} "
                      f"F1={m['f1']:.2f} FAR={m['false_alarm_rate']*100:.2f}%", fontsize=9)
    fig.tight_layout()
    path = os.path.join(OUT_DIR, "network_detector_confusion_matrices.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved {path}")


def plot_prf_bars(net_result_wp5, net_result_wp7):
    m5, m7 = net_result_wp5.metrics(), net_result_wp7.metrics()
    metrics = ["precision", "recall", "f1"]
    x = np.arange(len(metrics))
    width = 0.35
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(x - width/2, [m5[k] for k in metrics], width, label="wp5 (in-sample)", color=COLOR_NORMAL)
    ax.bar(x + width/2, [m7[k] for k in metrics], width, label="wp7 (unseen)", color=COLOR_ATTACK)
    ax.set_xticks(x); ax.set_xticklabels(["Precision", "Recall", "F1"])
    ax.set_ylim(0, 1)
    ax.set_title("Network detector: precision / recall / F1")
    ax.legend()
    for i, k in enumerate(metrics):
        ax.text(i - width/2, m5[k] + 0.02, f"{m5[k]:.2f}", ha="center", fontsize=8)
        ax.text(i + width/2, m7[k] + 0.02, f"{m7[k]:.2f}", ha="center", fontsize=8)
    fig.tight_layout()
    path = os.path.join(OUT_DIR, "network_detector_prf_bars.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved {path}")


# ---------------------------------------------------------------- GPS residual timelines
def plot_gps_residuals(gps_v, name, gps_file, imu_file):
    r = gps_v.score(gps_file, imu_file)
    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.plot(r.residuals, linewidth=1, color=COLOR_NORMAL, label="prediction residual (MSE)")
    ax.axhline(gps_v.threshold, color=COLOR_ATTACK, linestyle="--", linewidth=1,
               label=f"threshold = {gps_v.threshold:.2f}")
    flagged = np.where(r.is_attack)[0]
    if len(flagged):
        ax.scatter(flagged, r.residuals[flagged], color=COLOR_ATTACK, s=20, zorder=5, label="flagged window")
    ax.set_xlabel("window index (time →)")
    ax.set_ylabel("mean squared prediction error")
    ax.set_title(f"GPS/IMU sensor-validation residual -- {name}")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    path = os.path.join(OUT_DIR, f"gps_residual_{name}.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved {path}")
    return r


# ---------------------------------------------------------------- compression
def plot_compression(comp):
    labels = ["raw (fp32)", "fp16", "top-10% sparse"]
    sizes = [comp["raw_bytes"], comp["fp16_bytes"], comp["topk10_bytes"]]
    colors = [COLOR_GRID, COLOR_NORMAL, "#e0a458"]
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(labels, [s / 1024 for s in sizes], color=colors)
    for b, s in zip(bars, sizes):
        ax.text(b.get_x() + b.get_width()/2, b.get_height() + 2, f"{s/1024:.1f} KB",
                 ha="center", fontsize=9)
    ax.set_ylabel("update size (KB)")
    ax.set_title("FL update size: raw vs compressed\n(fp16 verified to produce IDENTICAL detections)")
    fig.tight_layout()
    path = os.path.join(OUT_DIR, "compression_sizes.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved {path}")


# ---------------------------------------------------------------- fusion timeline
def plot_fusion_timeline(gps_bins, net_bins, num_bins):
    engine = ThreatFusionEngine()
    levels = []
    for b in range(num_bins):
        r = engine.evaluate(gps_flag=gps_bins[b], network_flag=net_bins[b])
        levels.append(r.threat_level)

    color_map = {ThreatLevel.NORMAL: "#3b6ea5", ThreatLevel.SUSPECTED: "#e0a458",
                 ThreatLevel.CONFIRMED: "#c0392b"}
    fig, ax = plt.subplots(figsize=(10, 2.2))
    for b, lvl in enumerate(levels):
        ax.bar(b, 1, color=color_map[lvl], width=0.9)
    ax.set_xlim(-0.5, num_bins - 0.5)
    ax.set_yticks([])
    ax.set_xlabel("mission-progress bin (0 = start, {} = end)".format(num_bins - 1))
    ax.set_title("Fusion alert timeline -- held-out mission wp7 (never trained/calibrated on)")
    from matplotlib.patches import Patch
    handles = [Patch(color=color_map[k], label=k.value) for k in [ThreatLevel.NORMAL, ThreatLevel.SUSPECTED, ThreatLevel.CONFIRMED]]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.55), ncol=3, fontsize=9)
    fig.subplots_adjust(bottom=0.4, top=0.85)
    path = os.path.join(OUT_DIR, "fusion_timeline.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved {path}")


# ---------------------------------------------------------------- real-time headroom
def plot_headroom(gps_ms, net_ms, gps_window_s, net_window_s):
    labels = ["GPS/IMU validator", "Network validator"]
    headroom = [1000 * gps_window_s / gps_ms, 1000 * net_window_s / net_ms]
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(labels, headroom, color=[COLOR_NORMAL, COLOR_ATTACK])
    ax.set_yscale("log")
    ax.set_ylim(1, max(headroom) * 10)
    ax.set_ylabel("real-time headroom (x, log scale)")
    ax.set_title("Inference time vs. real window duration")
    for b, h in zip(bars, headroom):
        ax.text(b.get_x() + b.get_width()/2, h * 1.4, f"{h:,.0f}x", ha="center", fontsize=9)
    fig.tight_layout()
    path = os.path.join(OUT_DIR, "realtime_headroom.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved {path}")


def to_bins(flags, num_bins):
    n = len(flags)
    bins = [False] * num_bins
    for i, f in enumerate(flags):
        if f:
            b = min(int((i / n) * num_bins), num_bins - 1)
            bins[b] = True
    return bins


def main():
    build_calibration_files()

    # --- GPS validator ---
    gps_v = GPSSensorValidator(checkpoint_path=CKPT)
    gps_v.fit_normalization(TRAIN_GPS, TRAIN_IMU)
    gps_v.calibrate(CALIB_GPS, CALIB_IMU, k=4.0)
    plot_gps_residuals(gps_v, "wp5_in_family", TRAIN_GPS, TRAIN_IMU)
    r_gps_wp7 = plot_gps_residuals(gps_v, "wp7_unseen", WP7_GPS, WP7_IMU)

    # --- Network validator ---
    net_v = NetworkBurstValidator(window_size=50, overlap=25, k=3.0)
    net_v.calibrate(TRAIN_PACKETS)
    r_net_wp5 = net_v.score(TRAIN_PACKETS)
    r_net_wp7 = net_v.score(WP7_PACKETS)
    plot_confusion_matrices(r_net_wp5, r_net_wp7)
    plot_prf_bars(r_net_wp5, r_net_wp7)

    # --- Compression ---
    ckpt = torch.load(CKPT, map_location="cpu", weights_only=False)
    comp = compare_compression(ckpt["model_state_dict"], topk_fraction=0.1)
    plot_compression(comp)

    # --- Fusion timeline (wp7, held out) ---
    NUM_BINS = 20
    gps_bins = to_bins(r_gps_wp7.is_attack, NUM_BINS)
    net_bins = to_bins(r_net_wp7.is_attack_pred, NUM_BINS)
    plot_fusion_timeline(gps_bins, net_bins, NUM_BINS)

    # --- Real-time headroom ---
    gps_window_s = 50 / (1943 / 370.0)
    net_window_s = 50 / (52728 / 437.2)
    plot_headroom(r_gps_wp7.inference_ms_per_window, r_net_wp7.scoring_ms_per_window,
                  gps_window_s, net_window_s)

    print(f"\nAll plots saved to {OUT_DIR}")


if __name__ == "__main__":
    main()
