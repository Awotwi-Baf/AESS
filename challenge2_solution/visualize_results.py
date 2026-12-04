"""
Visual evaluations for the Challenge 2 solution: confusion matrices,
precision/recall/F1/AUC comparison, feature-separability histograms (why the
lightweight detector works), a resource (params/size/MACs) comparison, the
cross-domain benchmark table as a chart, and compression size.
"""
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _THIS_DIR)

from feature_extractor import extract_features, load_canonical_rgb, FEATURE_NAMES  # noqa: E402
from train_and_eval import gather_pairs, split_pairs, load_split_arrays  # noqa: E402

OUT_DIR = os.path.join(_THIS_DIR, "evaluation_plots")
os.makedirs(OUT_DIR, exist_ok=True)

COLOR_CLEAN = "#3b6ea5"
COLOR_ADV = "#c0392b"
COLOR_LW = "#3b6ea5"
COLOR_CNN = "#e0a458"


def plot_confusion_matrices(lw, cnn):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, m, title in [(axes[0], lw, "Lightweight feature detector"),
                          (axes[1], cnn, "TinyCNN raw-pixel baseline")]:
        cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
        ax.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                color = "white" if cm[i, j] > cm.max() / 2 else "black"
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", color=color, fontsize=13)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["pred clean", "pred adversarial"])
        ax.set_yticks([0, 1]); ax.set_yticklabels(["true clean", "true adversarial"])
        ax.set_title(f"{title}\nAcc={m['accuracy']:.2f} F1={m['f1']:.2f} "
                      f"AUC={m.get('roc_auc', float('nan')):.2f}", fontsize=9)
    fig.tight_layout()
    path = os.path.join(OUT_DIR, "confusion_matrices.png")
    fig.savefig(path, dpi=150); plt.close(fig)
    print(f"Saved {path}")


def plot_prf_bars(lw, cnn):
    metrics = ["precision", "recall", "f1", "roc_auc"]
    labels = ["Precision", "Recall", "F1", "ROC AUC"]
    x = np.arange(len(metrics))
    width = 0.35
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(x - width/2, [lw[k] for k in metrics], width, label="Lightweight (8 features)", color=COLOR_LW)
    ax.bar(x + width/2, [cnn[k] for k in metrics], width, label="TinyCNN (raw pixels)", color=COLOR_CNN)
    ax.axhline(0.5, color="#888888", linestyle=":", linewidth=1, label="chance level")
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylim(0, 1)
    ax.set_title("Adversarial-frame detection: lightweight features vs. raw-pixel CNN\n"
                 "(held-out test split, 300 frames, ~700 training images)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    path = os.path.join(OUT_DIR, "prf_comparison.png")
    fig.savefig(path, dpi=150); plt.close(fig)
    print(f"Saved {path}")


def plot_feature_separability(train_rgb, train_y):
    feats = np.stack([extract_features(im) for im in train_rgb])
    clean_feats = feats[train_y == 0]
    adv_feats = feats[train_y == 1]

    show = ["laplacian_energy", "noise_sigma_mad", "residual_variance", "edge_density"]
    fig, axes = plt.subplots(1, len(show), figsize=(4 * len(show), 3.2))
    for ax, name in zip(axes, show):
        idx = FEATURE_NAMES.index(name)
        ax.hist(clean_feats[:, idx], bins=25, alpha=0.6, color=COLOR_CLEAN, label="clean", density=True)
        ax.hist(adv_feats[:, idx], bins=25, alpha=0.6, color=COLOR_ADV, label="adversarial", density=True)
        ax.set_title(name, fontsize=9)
        ax.set_yticks([])
    axes[0].legend(fontsize=8)
    fig.suptitle("Why it works: per-feature distributions, clean vs. adversarially-perturbed frames "
                 "(training split)", fontsize=10)
    fig.tight_layout()
    path = os.path.join(OUT_DIR, "feature_separability.png")
    fig.savefig(path, dpi=150); plt.close(fig)
    print(f"Saved {path}")


def plot_resource_comparison(cross_domain):
    ch2 = [r for r in cross_domain if r["domain"] == "vision / adversarial"]
    labels = [r["name"].replace(" (Challenge 2)", "") for r in ch2]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    metrics = [("params", "Parameters", axes[0]), ("model_size_kb", "Model size (KB)", axes[1]),
               ("macs", "MACs / inference", axes[2])]
    colors = [COLOR_LW, COLOR_CNN]
    for key, title, ax in metrics:
        vals = [r[key] for r in ch2]
        bars = ax.bar(labels, vals, color=colors)
        ax.set_yscale("log")
        ax.set_title(title, fontsize=10)
        ax.tick_params(axis="x", labelrotation=15, labelsize=8)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width()/2, v * 1.3, f"{v:,.2f}" if v < 10 else f"{v:,.0f}",
                     ha="center", fontsize=8)
    fig.suptitle("Resource footprint: lightweight features vs. raw-pixel CNN (log scale)", fontsize=11)
    fig.tight_layout()
    path = os.path.join(OUT_DIR, "resource_comparison.png")
    fig.savefig(path, dpi=150); plt.close(fig)
    print(f"Saved {path}")


def plot_cross_domain_benchmark(cross_domain):
    labels = [r["name"] for r in cross_domain]
    short_labels = ["GPS/IMU\nLSTM (Ch.1)", "Network\nburst stat (Ch.1)", "Lightweight\nfeatures (Ch.2)", "TinyCNN\n(Ch.2)"]
    size_kb = [r["model_size_kb"] for r in cross_domain]
    energy = [r["energy_uj_estimate"] for r in cross_domain]
    domain_colors = ["#3b6ea5" if r["domain"].startswith("telemetry") else "#c0392b" for r in cross_domain]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    b1 = axes[0].bar(short_labels, size_kb, color=domain_colors)
    axes[0].set_yscale("log")
    axes[0].set_ylabel("model size (KB, log scale)")
    axes[0].set_title("Model size across every model built")
    for b, v in zip(b1, size_kb):
        axes[0].text(b.get_x() + b.get_width()/2, v * 1.3, f"{v:.3f}", ha="center", fontsize=8)

    b2 = axes[1].bar(short_labels, energy, color=domain_colors)
    axes[1].set_yscale("log")
    axes[1].set_ylabel("estimated energy / inference (uJ, log scale)")
    axes[1].set_title("Estimated energy per inference (fp32 MAC proxy)")
    for b, v in zip(b2, energy):
        axes[1].text(b.get_x() + b.get_width()/2, v * 1.3, f"{v:.4f}", ha="center", fontsize=8)

    from matplotlib.patches import Patch
    handles = [Patch(color="#3b6ea5", label="telemetry / time-series (Challenge 1)"),
               Patch(color="#c0392b", label="vision / adversarial (Challenge 2)")]
    fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=8, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Cross-domain lightweight-AI benchmark suite", fontsize=11)
    fig.tight_layout(rect=[0, 0.05, 1, 1])
    path = os.path.join(OUT_DIR, "cross_domain_benchmark.png")
    fig.savefig(path, dpi=150); plt.close(fig)
    print(f"Saved {path}")


def plot_compression(comp):
    labels = ["raw (fp32)", "fp16", "top-10% sparse"]
    sizes = [comp["raw_bytes"], comp["fp16_bytes"], comp["topk10_bytes"]]
    colors = ["#888888", COLOR_LW, COLOR_CNN]
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(labels, sizes, color=colors)
    for b, s in zip(bars, sizes):
        ax.text(b.get_x() + b.get_width()/2, b.get_height() + 100, f"{s} B", ha="center", fontsize=9)
    ax.set_ylabel("update size (bytes)")
    ax.set_title("TinyCNN update size: raw vs compressed\n"
                 "(fp16 verified: 100% identical predictions on held-out set)")
    fig.tight_layout()
    path = os.path.join(OUT_DIR, "compression_sizes.png")
    fig.savefig(path, dpi=150); plt.close(fig)
    print(f"Saved {path}")


def plot_confound_check(full_metrics, controlled):
    m = controlled["metrics"]
    labels = ["Accuracy", "ROC AUC", "F1"]
    full_vals = [full_metrics["accuracy"], full_metrics["roc_auc"], full_metrics["f1"]]
    ctrl_vals = [m["accuracy"], m["roc_auc"], m["f1"]]
    x = np.arange(len(labels))
    width = 0.35
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.bar(x - width/2, full_vals, width, label="Full dataset (resolution confound present)", color="#e0a458")
    ax.bar(x + width/2, ctrl_vals, width,
           label=f"Resolution-controlled (960x540 only, n={controlled['num_pairs']} pairs)", color=COLOR_LW)
    ax.axhline(0.5, color="#888888", linestyle=":", linewidth=1, label="chance level")
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylim(0, 1)
    ax.set_title("Confound check: does the detector work once resize-blur is controlled for?\n"
                 "(both classes downsampled by a similar factor in the controlled subset)", fontsize=10)
    ax.legend(fontsize=7.5, loc="lower right")
    fig.tight_layout()
    path = os.path.join(OUT_DIR, "confound_check.png")
    fig.savefig(path, dpi=150); plt.close(fig)
    print(f"Saved {path}")


def main():
    pairs = gather_pairs()
    train_pairs, test_pairs = split_pairs(pairs)
    train_rgb, train_y = load_split_arrays(train_pairs)

    with open(os.path.join(_THIS_DIR, "detector_training_results.json")) as f:
        results = json.load(f)
    lw, cnn = results["lightweight_detector"], results["cnn_baseline"]

    with open(os.path.join(_THIS_DIR, "cross_domain_benchmark.json")) as f:
        cross_domain = json.load(f)

    with open(os.path.join(_THIS_DIR, "compression_eval_results.json")) as f:
        comp_results = json.load(f)

    with open(os.path.join(_THIS_DIR, "resolution_controlled_results.json")) as f:
        controlled = json.load(f)

    plot_confusion_matrices(lw, cnn)
    plot_prf_bars(lw, cnn)
    plot_feature_separability(train_rgb, train_y)
    plot_resource_comparison(cross_domain)
    plot_cross_domain_benchmark(cross_domain)
    plot_compression(comp_results["compression"])
    plot_confound_check(lw, controlled)

    print(f"\nAll plots saved to {OUT_DIR}")


if __name__ == "__main__":
    main()
