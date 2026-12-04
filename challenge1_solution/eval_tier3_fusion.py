"""
End-to-end Tier-3 fusion, now with the full tier tree feeding it:

  Tier 1 (GPS/IMU)  -- GRU + CUSUM + mission-plan -> SpoofingLevel
  Tier 1 (Network)  -- burst detector + sequence-alternation gate -> network_flag
  Tier 2            -- Tier 1 (GPS/IMU) + jamming -> gps_flag (gps_verdict_bridge.py)
  Tier 3            -- gps_flag + network_flag -> final ThreatLevel (fusion.py)

"Tier 1 (Network)" is the pair built in network_sequence_gate.py: the burst
detector flags a window, the gate vetoes it if that window's traffic is a
legitimate two-party handshake rather than a one-sided flood. It plays the
same structural role on the network side that GRU+CUSUM+mission-plan plays
on the GPS/IMU side -- fusing more than one signal within ONE modality
before that modality's verdict is handed up to Tier 3.

Every sub-verdict fed in below is a REAL value pulled from an actual
detector run this session -- not fabricated -- with its exact provenance
noted. The seven scenarios aren't one simultaneous real attack (no mission
in this dataset has correlated spoofing+jamming+network attacks at once);
each scenario is a labeled composition of real, independently-sourced
sub-verdicts, chosen to exercise every branch of the fusion engine's actual
logic.
"""
import json
import os
import sys

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_THIS_DIR)
sys.path.insert(0, _THIS_DIR)

from spoofing_fusion import SpoofingFusionEngine, SpoofingLevel  # noqa: E402
from gps_verdict_bridge import to_gps_flag  # noqa: E402
from fusion import ThreatFusionEngine  # noqa: E402
from jamming_detector import JammingDetector  # noqa: E402
from network_detector import NetworkBurstValidator  # noqa: E402
from network_sequence_gate import SequenceAlternationGate  # noqa: E402

DATA = os.path.join(_REPO_ROOT, "data")
WP5_GPS = os.path.join(DATA, "waypoint_injection", "mission_2_wp_23_attack_add_wp_5_alt_0005_gps.csv")
JAM_MISSION_GPS = os.path.join(DATA, "gps_spoofing", "mission_2_wp_23_jamming_gps1_dropout_60s_gps.csv")
NET_TRAIN = os.path.join(DATA, "network_packets", "mission_2_wp_23_attack_add_wp_5_alt_0005_labeled.csv")
NET_UNSEEN = os.path.join(DATA, "network_packets", "mission_2_wp_23_attack_add_wp_7_alt_0001_labeled.csv")

spoof_engine = SpoofingFusionEngine()


def real_spoofing_level(gru, cusum, mp, note):
    r = spoof_engine.evaluate(gru, cusum, mp)
    print(f"  spoofing sub-verdict [{note}]: gru={gru} cusum={cusum} mission_plan={mp} -> {r.level.value}")
    return r.level


def main():
    print("=" * 70)
    print("Sourcing real sub-verdicts")
    print("=" * 70)

    # --- Spoofing (Tier 1), real per-bin flags from spoofing_fusion_eval_results.json ---
    normal_level = real_spoofing_level(False, False, False, "clean bin 0, gradual_65m_slow run")
    suspected_level = real_spoofing_level(False, False, True, "bin 7, gradual_65m_slow run -- mission-plan alone")
    confirmed_level = real_spoofing_level(True, False, True, "bin 13, gradual_65m_slow run -- GRU+mission-plan")

    # --- Jamming: real detector, real mission, real within/outside-jam windows ---
    jam_det = JammingDetector()
    jam_det.calibrate(WP5_GPS)
    jam_result = jam_det.score(JAM_MISSION_GPS)
    jam_true_idx = jam_result.flagged_indices[0]
    jam_false_idx = next(i for i in range(jam_result.num_windows) if i not in jam_result.flagged_indices)
    print(f"  jamming sub-verdict [real, dropout_60s mission, window {jam_true_idx}]: flagged=True "
          f"(degraded_fraction={jam_result.degraded_fraction[jam_true_idx]:.3f})")
    print(f"  jamming sub-verdict [real, dropout_60s mission, window {jam_false_idx}]: flagged=False "
          f"(degraded_fraction={jam_result.degraded_fraction[jam_false_idx]:.3f})")

    # --- Network Tier 1: burst detector + sequence-alternation gate, stacked ---
    net_det = NetworkBurstValidator(window_size=50, overlap=25, k=3.0)
    net_det.calibrate(NET_TRAIN)
    net_result = net_det.score(NET_UNSEEN)

    net_gate = SequenceAlternationGate(window_size=50, overlap=25)
    gate_threshold = net_gate.calibrate(NET_TRAIN, net_det)
    gated_pred = net_gate.apply(NET_UNSEEN, net_result)

    tp_idx = next(i for i in range(len(gated_pred))
                  if gated_pred[i] and net_result.is_attack_true[i])
    tn_idx = next(i for i in range(len(gated_pred))
                  if not gated_pred[i] and not net_result.is_attack_true[i])
    print(f"  Network Tier 1 [gate threshold={gate_threshold:.3f}]")
    print(f"  network sub-verdict [real, wp7 unseen, window {tp_idx}]: flagged=True "
          f"(max_repeat_count={net_result.max_repeat_count[tp_idx]}, survives gate)")
    print(f"  network sub-verdict [real, wp7 unseen, window {tn_idx}]: flagged=False "
          f"(max_repeat_count={net_result.max_repeat_count[tn_idx]})")

    print(f"\n{'=' * 70}\nTier-3 fusion: feeding real sub-verdicts through ThreatFusionEngine\n{'=' * 70}")

    engine = ThreatFusionEngine()
    scenarios = {
        "all_clear": (to_gps_flag(normal_level, False), False,
                      "clean spoofing bin + outside-jam window + network TN"),
        "spoofing_suspected_only": (to_gps_flag(suspected_level, None), False,
                                    "mission-plan-only SUSPECTED bin, jamming unavailable"),
        "spoofing_confirmed_only": (to_gps_flag(confirmed_level, None), False,
                                    "GRU+mission-plan CONFIRMED bin, jamming unavailable"),
        "jamming_only": (to_gps_flag(normal_level, True), False,
                         "real within-jam window, spoofing side clean"),
        "network_only": (to_gps_flag(normal_level, False), True,
                         "real Network Tier 1 TP window (survives the gate), GPS side clean"),
        "corroborated_both": (to_gps_flag(None, True), True,
                              "real within-jam window AND real Network Tier 1 TP window"),
        "degraded_unknown": (to_gps_flag(None, None), None,
                            "neither GPS sub-system nor network available"),
    }

    results = {}
    for name, (gps_flag, network_flag, provenance) in scenarios.items():
        r = engine.evaluate(gps_flag, network_flag)
        print(f"\n[{name}]  gps_flag={gps_flag}  network_flag={network_flag}")
        print(f"  provenance: {provenance}")
        print(f"  -> level={r.threat_level.value}  degraded={r.degraded}  alarmed={r.sources}")
        print(f"  mitigation: {r.mitigation_action}")
        results[name] = {
            "gps_flag": gps_flag, "network_flag": network_flag, "provenance": provenance,
            "threat_level": r.threat_level.value, "degraded": r.degraded,
            "alarmed_sources": r.sources, "mitigation_action": r.mitigation_action,
        }

    out_path = os.path.join(_THIS_DIR, "tier3_fusion_eval_results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
