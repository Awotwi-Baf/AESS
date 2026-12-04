"""
Ties the mitigation/recovery state machine to both concrete mitigation
mechanisms and measures each on the held-out wp7 mission:

  1. State machine dynamics -- drive MitigationController across the mission
     timeline using all three detectors (GPS sensor validator, network burst
     validator, jamming detector w/ synthetic injection since no real
     jamming event exists in this dataset), report transitions, recovery
     latency, and whether it flaps.
  2. Message quarantine guard -- measured against REAL labels: how much of
     the actual MsgID-253 flood gets quarantined, and how much legitimate
     traffic is left untouched.
  3. Dead-reckoning bridge -- measured on the synthetic jamming block
     specifically: does a 2s IMU bridge actually beat freezing position for
     THIS event (not just the generic normal-window sweep already run).
"""
import json
import os
import sys

import pandas as pd

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_THIS_DIR)
_FL_TS_DIR = os.path.join(_REPO_ROOT, "fl-time-series")
sys.path.insert(0, _THIS_DIR)
sys.path.insert(0, _FL_TS_DIR)

from gps_sensor_validator import GPSSensorValidator  # noqa: E402
from network_detector import NetworkBurstValidator  # noqa: E402
from jamming_detector import JammingDetector, inject_synthetic_jamming  # noqa: E402
from mitigation_controller import MitigationController, State  # noqa: E402
from message_quarantine_guard import apply_quarantine  # noqa: E402
from dead_reckoning import dead_reckon_window  # noqa: E402

DATA = os.path.join(_REPO_ROOT, "data")
CKPT = os.path.join(_THIS_DIR, "checkpoints", "gps_regression_server_round_3.pt")
TRAIN_GPS = os.path.join(DATA, "waypoint_injection", "mission_2_wp_23_attack_add_wp_5_alt_0005_gps.csv")
TRAIN_IMU = os.path.join(DATA, "waypoint_injection", "mission_2_wp_23_attack_add_wp_5_alt_0005_imu.csv")
CALIB_GPS = os.path.join(_THIS_DIR, "_calib_gps.csv")
CALIB_IMU = os.path.join(_THIS_DIR, "_calib_imu.csv")
TRAIN_PACKETS = os.path.join(DATA, "network_packets", "mission_2_wp_23_attack_add_wp_5_alt_0005_labeled.csv")
TEST_GPS = os.path.join(DATA, "waypoint_injection", "mission_2_wp_23_attack_add_wp_7_alt_0001_gps.csv")
TEST_IMU = os.path.join(DATA, "waypoint_injection", "mission_2_wp_23_attack_add_wp_7_alt_0001_imu.csv")
TEST_PACKETS = os.path.join(DATA, "network_packets", "mission_2_wp_23_attack_add_wp_7_alt_0001_labeled.csv")
NUM_BINS = 40


def to_bin_indices(n_windows, num_bins, flagged):
    """window index -> bin index, and which window indices flagged in each bin."""
    per_bin_flagged = {b: [] for b in range(num_bins)}
    for i, f in enumerate(flagged):
        b = min(int((i / n_windows) * num_bins), num_bins - 1)
        if f:
            per_bin_flagged[b].append(i)
    return per_bin_flagged


def main():
    # ---------------- calibrate + score all three detectors on wp7 ----------------
    gps_v = GPSSensorValidator(checkpoint_path=CKPT)
    gps_v.fit_normalization(TRAIN_GPS, TRAIN_IMU)
    gps_v.calibrate(CALIB_GPS, CALIB_IMU, k=4.0)
    gps_result = gps_v.score(TEST_GPS, TEST_IMU)

    net_v = NetworkBurstValidator(window_size=50, overlap=25, k=3.0)
    net_v.calibrate(TRAIN_PACKETS)
    net_result = net_v.score(TEST_PACKETS)

    jam_det = JammingDetector(margin_rows=3)
    jam_det.calibrate(TRAIN_GPS)
    df_synth, jam_start_row, jam_end_row = inject_synthetic_jamming(TEST_GPS, start_frac=0.55, duration_frac=0.06)
    from jamming_detector import _degraded_mask, _windowed_degraded_fraction
    jam_fracs = _windowed_degraded_fraction(_degraded_mask(df_synth), jam_det.window_size, jam_det.overlap)
    jam_flagged = jam_fracs > jam_det.threshold

    gps_bins = to_bin_indices(len(gps_result.is_attack), NUM_BINS, gps_result.is_attack)
    net_bins = to_bin_indices(len(net_result.is_attack_pred), NUM_BINS, net_result.is_attack_pred)
    jam_bins = to_bin_indices(len(jam_flagged), NUM_BINS, jam_flagged)

    # ---------------- 1. drive the state machine ----------------
    ctrl = MitigationController(recovery_hysteresis=3)
    print("=" * 72)
    print("MITIGATION / RECOVERY STATE MACHINE -- held-out wp7, 40 mission bins")
    print("(includes a SYNTHETIC jamming injection -- no real jamming event exists in this dataset)")
    print("=" * 72)
    for b in range(NUM_BINS):
        # priority: jamming (clearest signal-denial evidence) > network (labeled, precise) > gps sensor (softer signal)
        if jam_bins[b]:
            alarm = "jamming"
        elif net_bins[b]:
            alarm = "network"
        elif gps_bins[b]:
            alarm = "gps_sensor"
        else:
            alarm = None
        state = ctrl.step(b, alarm)
        marker = {"normal": ".", "mitigating": "M", "recovering": "r"}[state.value]
        print(f"  bin {b:2d}: {marker}  {state.value:11s}  alarm={alarm}")

    recovery_latencies = ctrl.recovery_latencies()
    flaps = ctrl.flap_count()
    print(f"\n  transitions: {len(ctrl.transitions)}")
    for t in ctrl.transitions:
        print(f"    bin {t.bin_idx:2d}: {t.from_state.value} -> {t.to_state.value}  (alarm={t.reason})")
    print(f"  recovery latencies (bins spent in RECOVERING before NORMAL): {recovery_latencies}")
    print(f"  flap count (re-alarmed while still recovering): {flaps}")

    # ---------------- 2. message quarantine guard, measured against real labels ----------------
    packet_df = pd.read_csv(TEST_PACKETS).sort_values("Timestamp").reset_index(drop=True)
    normal_rate = max(1, round(net_v.calib_median))
    flagged_window_indices = [i for i, f in enumerate(net_result.is_attack_pred) if f]
    guard_result = apply_quarantine(
        packet_df, net_v.window_size, net_v.overlap,
        flagged_windows=flagged_window_indices,
        normal_rate=normal_rate,
    )
    print("\n" + "=" * 72)
    print("MESSAGE QUARANTINE GUARD -- scored against REAL labels on wp7")
    print("=" * 72)
    print(f"  total packets: {guard_result.total_packets}")
    print(f"  quarantined: {guard_result.quarantined_packets} "
          f"(of which {guard_result.quarantined_true_attack} were real attack packets, "
          f"{guard_result.quarantined_false_positive} were legitimate)")
    print(f"  real attack packets that still got through: {guard_result.passed_true_attack}")
    print(f"  normal traffic left completely untouched: {guard_result.normal_traffic_untouched}")

    # ---------------- 3. dead-reckoning bridge on the actual synthetic jam block ----------------
    gps_full = pd.read_csv(TEST_GPS)
    imu_full = pd.read_csv(TEST_IMU)
    jam_start_time = int(gps_full.iloc[jam_start_row]["TimeUS"])
    bridge_end_time = jam_start_time + 2_000_000  # validated 2s horizon
    full_end_time = int(gps_full.iloc[min(jam_end_row, len(gps_full) - 1)]["TimeUS"])

    dr_2s = dead_reckon_window(gps_full, imu_full, jam_start_time, bridge_end_time)
    dr_full = dead_reckon_window(gps_full, imu_full, jam_start_time, full_end_time)

    print("\n" + "=" * 72)
    print("DEAD-RECKONING BRIDGE -- measured on the actual synthetic jam block")
    print("=" * 72)
    print(f"  2s bridge (recommended horizon):  DR error={dr_2s.position_error_m:.1f}m  "
          f"freeze error={dr_2s.freeze_baseline_error_m:.1f}m  "
          f"-> {'DR wins' if dr_2s.position_error_m < dr_2s.freeze_baseline_error_m else 'freeze wins'}")
    print(f"  full {dr_full.duration_s:.0f}s block (NOT recommended): DR error={dr_full.position_error_m:.1f}m  "
          f"freeze error={dr_full.freeze_baseline_error_m:.1f}m  "
          f"-> {'DR wins' if dr_full.position_error_m < dr_full.freeze_baseline_error_m else 'freeze wins'}")

    out = {
        "state_machine": {
            "num_bins": NUM_BINS,
            "num_transitions": len(ctrl.transitions),
            "transitions": [{"bin": t.bin_idx, "from": t.from_state.value, "to": t.to_state.value, "alarm": t.reason}
                             for t in ctrl.transitions],
            "recovery_latencies_bins": recovery_latencies,
            "flap_count": flaps,
        },
        "message_quarantine_guard": {
            "total_packets": guard_result.total_packets,
            "quarantined_packets": guard_result.quarantined_packets,
            "quarantined_true_attack": guard_result.quarantined_true_attack,
            "quarantined_false_positive": guard_result.quarantined_false_positive,
            "passed_true_attack": guard_result.passed_true_attack,
            "normal_traffic_untouched": guard_result.normal_traffic_untouched,
            "attack_quarantine_rate": guard_result.quarantined_true_attack /
                                       max(1, guard_result.quarantined_true_attack + guard_result.passed_true_attack),
        },
        "dead_reckoning_bridge": {
            "note": "measured on the synthetic jam block -- no real jamming event exists in this dataset",
            "2s_bridge": {"error_m": dr_2s.position_error_m, "freeze_baseline_m": dr_2s.freeze_baseline_error_m},
            "full_block": {"duration_s": dr_full.duration_s, "error_m": dr_full.position_error_m,
                            "freeze_baseline_m": dr_full.freeze_baseline_error_m},
        },
    }
    with open(os.path.join(_THIS_DIR, "mitigation_eval_results.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {os.path.join(_THIS_DIR, 'mitigation_eval_results.json')}")


if __name__ == "__main__":
    main()
