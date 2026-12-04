"""
End-to-end Challenge 1 solution demo.

Scenario: mission_2_wp_23_attack_add_wp_7_alt_0001 -- a waypoint-injection
attack with BOTH a GPS/IMU log and a labeled MAVLink packet capture. This
exact mission was NEVER used to train or calibrate either detector (training
and calibration both used the wp_5 mission only), so this is a genuine
held-out, end-to-end validation of the whole pipeline.

Pipeline:
  1. GPSSensorValidator  -- sensor-layer validation (GNSS/IMU residual)
  2. NetworkBurstValidator -- network-layer validation (MAVLink MsgID burst)
  3. ThreatFusionEngine   -- cross-layer fusion -> alert + mitigation action
  4. Compression check    -- fp16 update size vs functional impact
  5. Graceful-degradation check -- rerun fusion with the network stream
     withheld, to show the system still produces a valid (lower-confidence)
     verdict instead of failing.

Both detectors' streams are aligned on FRACTION-OF-MISSION (window index /
total windows for that stream) into fixed time bins, since the GPS log
(TimeUS, boot-relative) and packet capture (wall-clock Timestamp) don't share
a common absolute clock in this dataset export. In a real deployment both
streams would carry a shared onboard clock and this step would just be a
timestamp join.
"""
import os
import sys
import json
import time

import pandas as pd

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_THIS_DIR)
_FL_TS_DIR = os.path.join(_REPO_ROOT, "fl-time-series")
sys.path.insert(0, _THIS_DIR)
sys.path.insert(0, _FL_TS_DIR)

from gps_sensor_validator import GPSSensorValidator  # noqa: E402
from network_detector import NetworkBurstValidator  # noqa: E402
from network_sequence_gate import SequenceAlternationGate  # noqa: E402
from fusion import ThreatFusionEngine, ThreatLevel  # noqa: E402

DATA = os.path.join(_REPO_ROOT, "data")
CKPT = os.path.join(_THIS_DIR, "checkpoints", "gps_regression_server_round_3.pt")

TRAIN_GPS = os.path.join(DATA, "waypoint_injection", "mission_2_wp_23_attack_add_wp_5_alt_0005_gps.csv")
TRAIN_IMU = os.path.join(DATA, "waypoint_injection", "mission_2_wp_23_attack_add_wp_5_alt_0005_imu.csv")
CALIB_GPS = os.path.join(_THIS_DIR, "_calib_gps.csv")
CALIB_IMU = os.path.join(_THIS_DIR, "_calib_imu.csv")
TRAIN_PACKETS = os.path.join(DATA, "network_packets", "mission_2_wp_23_attack_add_wp_5_alt_0005_labeled.csv")

# Held-out end-to-end test mission (never used for training/calibration)
TEST_GPS = os.path.join(DATA, "waypoint_injection", "mission_2_wp_23_attack_add_wp_7_alt_0001_gps.csv")
TEST_IMU = os.path.join(DATA, "waypoint_injection", "mission_2_wp_23_attack_add_wp_7_alt_0001_imu.csv")
TEST_PACKETS = os.path.join(DATA, "network_packets", "mission_2_wp_23_attack_add_wp_7_alt_0001_labeled.csv")

VAL_DIR = os.path.join(DATA, "validate", "gps-imu")
NUM_BINS = 20


def build_calibration_files():
    """Concatenate the held-out validate/gps-imu client shards (same mission
    as training, unseen rows) into one calibration stream, if not already built."""
    if os.path.exists(CALIB_GPS) and os.path.exists(CALIB_IMU):
        return
    gps_parts = [pd.read_csv(os.path.join(VAL_DIR, f"gps_client_{i:03d}.csv")) for i in range(3)]
    imu_parts = [pd.read_csv(os.path.join(VAL_DIR, f"imu_client_{i:03d}.csv")) for i in range(3)]
    pd.concat(gps_parts).sort_values("TimeUS").to_csv(CALIB_GPS, index=False)
    pd.concat(imu_parts).sort_values("TimeUS").to_csv(CALIB_IMU, index=False)


def to_bins(flags, num_bins=NUM_BINS):
    """Map a boolean array indexed by window position to `num_bins` fraction-of-mission bins."""
    n = len(flags)
    bins = [False] * num_bins
    for i, f in enumerate(flags):
        if f:
            b = min(int((i / n) * num_bins), num_bins - 1)
            bins[b] = True
    return bins


def main():
    print("=" * 72)
    print("CHALLENGE 1 SOLUTION -- end-to-end demo on HELD-OUT mission wp_7_alt_0001")
    print("(never seen during training or calibration)")
    print("=" * 72)

    build_calibration_files()

    # --- Sensor-layer detector ---
    gps_v = GPSSensorValidator(checkpoint_path=CKPT)
    gps_v.fit_normalization(TRAIN_GPS, TRAIN_IMU)
    gps_v.calibrate(CALIB_GPS, CALIB_IMU, k=4.0)
    gps_result = gps_v.score(TEST_GPS, TEST_IMU)
    gps_bins = to_bins(gps_result.is_attack)
    print(f"\n[GPS/IMU sensor validator] model={gps_v.model_size_bytes()/1024:.1f} KB  "
          f"windows={len(gps_result.is_attack)}  flagged={int(gps_result.is_attack.sum())}  "
          f"inference={gps_result.inference_ms_per_window:.3f} ms/window")

    # --- Network-layer detector ---
    net_v = NetworkBurstValidator(window_size=50, overlap=25, k=3.0)
    net_v.calibrate(TRAIN_PACKETS)
    net_result = net_v.score(TEST_PACKETS)
    print(f"[Network burst validator]  update={net_v.update_size_bytes()} bytes  "
          f"windows={len(net_result.is_attack_pred)}  flagged={int(net_result.is_attack_pred.sum())}  "
          f"scoring={net_result.scoring_ms_per_window:.4f} ms/window")

    # Second signal: veto any flagged window that's actually a legitimate
    # request/response handshake (e.g. mission upload) rather than a
    # one-sided flood -- see network_sequence_gate.py. Only ever removes a
    # flag, never adds one, so recall can't change, only precision.
    gate = SequenceAlternationGate(window_size=50, overlap=25)
    gate_threshold = gate.calibrate(TRAIN_PACKETS, net_v)
    gated_pred = gate.apply(TEST_PACKETS, net_result)
    net_result.is_attack_pred = gated_pred
    net_bins = to_bins(net_result.is_attack_pred)
    net_metrics = net_result.metrics()
    print(f"[Sequence-alternation gate] threshold={gate_threshold:.3f}  "
          f"flagged after gate={int(gated_pred.sum())}")
    print(f"  ground-truth check (labels available for this test mission): {net_metrics}")

    # --- Fusion across the mission timeline ---
    engine = ThreatFusionEngine()
    print(f"\n[Fusion timeline] {NUM_BINS} bins across the mission (both modalities available):")
    timeline = []
    for b in range(NUM_BINS):
        r = engine.evaluate(gps_flag=gps_bins[b], network_flag=net_bins[b])
        timeline.append(r)
        marker = {"normal": ".", "suspected": "S", "confirmed": "X", "unknown": "?"}[r.threat_level.value]
        print(f"  bin {b:2d}: {marker}  {r.threat_level.value:9s}  sources={r.sources}")

    confirmed = sum(1 for r in timeline if r.threat_level == ThreatLevel.CONFIRMED)
    suspected = sum(1 for r in timeline if r.threat_level == ThreatLevel.SUSPECTED)
    print(f"\n  -> {confirmed} confirmed (cross-validated) alert bin(s), "
          f"{suspected} single-modality suspected bin(s), out of {NUM_BINS}")
    for r in timeline:
        if r.threat_level in (ThreatLevel.CONFIRMED, ThreatLevel.SUSPECTED):
            print(f"     action: {r.mitigation_action}")
            break  # print one representative action per severity below

    # --- Graceful degradation: network stream unavailable ---
    print("\n[Graceful degradation] simulating network-capture outage "
          "(GPS-only operation):")
    degraded_timeline = [engine.evaluate(gps_flag=g, network_flag=None) for g in gps_bins]
    degraded_alerts = sum(1 for r in degraded_timeline if r.threat_level == ThreatLevel.SUSPECTED)
    print(f"  system still produces verdicts using GPS alone: "
          f"{degraded_alerts} suspected bin(s), all marked degraded={degraded_timeline[0].degraded}")

    # --- Real-time budget check ---
    gps_window_s = 50 / (1943 / 370.0)   # samples-per-window / sample-rate, from wp7 mission timing
    net_window_s = 50 / (52728 / 437.2)
    print("\n[Real-time budget]")
    print(f"  GPS window spans ~{gps_window_s:.2f}s of flight; "
          f"detector computes it in {gps_result.inference_ms_per_window:.3f} ms "
          f"-> {1000*gps_window_s/max(gps_result.inference_ms_per_window,1e-6):,.0f}x real-time headroom")
    print(f"  Packet window spans ~{net_window_s:.3f}s of capture; "
          f"detector computes it in {net_result.scoring_ms_per_window:.4f} ms "
          f"-> {1000*net_window_s/max(net_result.scoring_ms_per_window,1e-6):,.0f}x real-time headroom")

    summary = {
        "gps_detector": {
            "model_size_kb": gps_v.model_size_bytes() / 1024,
            "windows": int(len(gps_result.is_attack)),
            "flagged": int(gps_result.is_attack.sum()),
            "inference_ms_per_window": gps_result.inference_ms_per_window,
        },
        "network_detector": {
            "update_size_bytes": net_v.update_size_bytes(),
            "windows": int(len(net_result.is_attack_pred)),
            "flagged": int(net_result.is_attack_pred.sum()),
            "scoring_ms_per_window": net_result.scoring_ms_per_window,
            "ground_truth_metrics": net_metrics,
        },
        "fusion_timeline": [
            {"bin": b, "level": r.threat_level.value, "sources": r.sources, "degraded": r.degraded}
            for b, r in enumerate(timeline)
        ],
        "confirmed_bins": confirmed,
        "suspected_bins": suspected,
        "graceful_degradation_suspected_bins_gps_only": degraded_alerts,
        "real_time_headroom_gps_x": 1000 * gps_window_s / max(gps_result.inference_ms_per_window, 1e-6),
        "real_time_headroom_network_x": 1000 * net_window_s / max(net_result.scoring_ms_per_window, 1e-6),
    }
    with open(os.path.join(_THIS_DIR, "realtime_demo_results.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("\nSaved realtime_demo_results.json")


if __name__ == "__main__":
    main()
