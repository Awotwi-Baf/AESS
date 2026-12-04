"""
Evaluate DeadReckoningCusumDetector: does a physics-based (non-neural-net)
mechanism catch the gradual-drift GPS spoof that the LSTM/GRU sensor
validator was proven blind to (see eval_gru_vs_lstm.py and the session's
earlier GPS-only/IMU-only channel-breakdown audit)?

Same synthetic injection fixtures as the LSTM/GRU comparison, same honesty
convention as jamming_detector.py's inject_synthetic_jamming -- clearly
labeled, not real captured attacks.

  - test A: clean wp7 (held-out, unseen mission) -- expect NO false alarms
  - test B: wp7 + abrupt GPS jump (instant ~200m step)
  - test C: wp7 + gradual GPS drift (same ~200m total offset as test B,
            ramped smoothly over ~74s -- the same duration the LSTM/GRU
            gradual-drift test used, for a fair comparison. NOTE: the
            earlier LSTM/GRU test actually used a smaller ~65m gradual
            offset over that duration, not ~200m -- an inconsistency
            found while building this script; this one is corrected)
  - test D: wp7 + the SAME ~200m offset, ramped over only ~19s (4x the
            rate of test C) -- isolates whether detectability here is
            governed by drift MAGNITUDE or drift RATE

RESULT, STATED PLAINLY (see the docstring of dead_reckoning_cusum_detector.py
for the mechanism): at the one slack_k setting with zero false alarms on
held-out clean data, the 74s/200m drift (test C) is NOT detected -- its
cumulative CUSUM (15-28m depending on slack_k) stays below threshold
(50-100m). The SAME total offset ramped 4x faster (test D, ~19s) IS
detected cleanly. So this mechanism closes part of the LSTM/GRU's blind
spot (it catches drifts the sequence models structurally cannot, at a rate
fast enough to clear the dead-reckoning mechanization's own noise floor)
but does not close all of it -- a sufficiently patient, slow attacker can
still evade this specific mechanization too. That's a real, useful
boundary to know, not a full fix.
"""
import os
import sys
import json

import numpy as np
import pandas as pd

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_THIS_DIR)
sys.path.insert(0, _THIS_DIR)

from dead_reckoning_cusum_detector import DeadReckoningCusumDetector  # noqa: E402

DATA = os.path.join(_REPO_ROOT, "data")
TRAIN_GPS = os.path.join(DATA, "waypoint_injection", "mission_2_wp_23_attack_add_wp_5_alt_0005_gps.csv")
TRAIN_IMU = os.path.join(DATA, "waypoint_injection", "mission_2_wp_23_attack_add_wp_5_alt_0005_imu.csv")
WP7_GPS = os.path.join(DATA, "waypoint_injection", "mission_2_wp_23_attack_add_wp_7_alt_0001_gps.csv")
WP7_IMU = os.path.join(DATA, "waypoint_injection", "mission_2_wp_23_attack_add_wp_7_alt_0001_imu.csv")

_GEN_DIR = os.path.join(_THIS_DIR, "_cusum_eval_tmp")
os.makedirs(_GEN_DIR, exist_ok=True)
ABRUPT_PATH = os.path.join(_GEN_DIR, "wp7_abrupt_200m.csv")
GRADUAL_PATH = os.path.join(_GEN_DIR, "wp7_gradual_200m_74s.csv")
FAST_DRIFT_PATH = os.path.join(_GEN_DIR, "wp7_gradual_200m_19s.csv")

# Same magnitude for both this time (~200m), fixing the earlier mismatch:
# a 0.0018deg offset applied either instantly (abrupt) or ramped linearly
# over the same row range (gradual).
OFFSET_DEG = 0.0018
START_ROW, END_ROW = 1068, 1456
FAST_END_ROW = 1168  # same start, 1/4 the duration -> 4x the drift rate


def inject_abrupt_jump(gps_file, out_path, jump_row=START_ROW, offset_deg=OFFSET_DEG):
    df = pd.read_csv(gps_file).copy()
    df.loc[jump_row:, "Lat"] += offset_deg
    df.loc[jump_row:, "Lng"] += offset_deg
    df.to_csv(out_path, index=False)


def inject_gradual_drift(gps_file, out_path, start_row=START_ROW, end_row=END_ROW, total_offset_deg=OFFSET_DEG):
    df = pd.read_csv(gps_file).copy()
    n_rows = end_row - start_row
    deg_per_row = total_offset_deg / n_rows
    for k, row_i in enumerate(range(start_row, min(end_row, len(df)))):
        offset = deg_per_row * k
        df.loc[row_i, "Lat"] += offset
        df.loc[row_i, "Lng"] += offset
    # hold the full offset constant after the ramp completes, same as the
    # abrupt case does from its jump point on -- so both tests compare a
    # fully-realized ~200m displacement, just reached differently
    df.loc[end_row:, "Lat"] += total_offset_deg
    df.loc[end_row:, "Lng"] += total_offset_deg
    df.to_csv(out_path, index=False)


def main():
    print("Building spoof-injection fixtures (matched ~200m magnitude)...")
    inject_abrupt_jump(WP7_GPS, ABRUPT_PATH)
    inject_gradual_drift(WP7_GPS, GRADUAL_PATH, start_row=START_ROW, end_row=END_ROW)
    inject_gradual_drift(WP7_GPS, FAST_DRIFT_PATH, start_row=START_ROW, end_row=FAST_END_ROW)

    all_results = {}
    # slack_k sweep: 0.25/0.5 are the two settings with zero false alarms on
    # held-out clean data (see dead_reckoning_cusum_detector.py); 1.0 and 2.0
    # are included to show WHY they're rejected (1.0 false-alarms on clean
    # data; 2.0 degenerates the threshold back to 0 the way an earlier,
    # buggy version of this detector always did).
    for slack_k in (0.25, 0.5, 1.0, 2.0):
        print(f"\n{'#'*70}\nslack_k = {slack_k}\n{'#'*70}")
        det = DeadReckoningCusumDetector(step_s=2.0, slack_k=slack_k)
        threshold = det.calibrate(TRAIN_GPS, TRAIN_IMU)
        print(f"Calibrated on wp5 (training mission): median={det.calib_median:.2f}m "
              f"MAD={det.calib_mad:.2f}m -> CUSUM threshold={threshold:.2f}m")

        results = {"step_s": 2.0, "slack_k": slack_k, "threshold_m": round(threshold, 2),
                   "calib_median_m": round(det.calib_median, 2), "calib_mad_m": round(det.calib_mad, 2)}

        for name, gps_f in [
            ("wp7_clean_unseen", WP7_GPS),
            ("wp7_abrupt_200m_spoof", ABRUPT_PATH),
            ("wp7_gradual_200m_over_74s_spoof", GRADUAL_PATH),
            ("wp7_gradual_200m_over_19s_spoof", FAST_DRIFT_PATH),
        ]:
            r = det.score(gps_f, WP7_IMU)
            n_flagged = int(r.is_flagged.sum())
            max_cusum = float(r.cusum.max()) if r.num_steps else 0.0
            first_flag_s = float(r.step_times_s[r.flagged_indices[0]]) if r.flagged_indices else None
            print(f"  [{name}] steps={r.num_steps}  flagged_steps={n_flagged}  "
                  f"max_cusum={max_cusum:.2f}m (threshold={threshold:.2f}m)  "
                  f"first_flagged_at_t={first_flag_s}s")
            results[name] = {
                "num_steps": r.num_steps,
                "flagged_steps": n_flagged,
                "max_cusum_m": round(max_cusum, 2),
                "first_flagged_at_s": first_flag_s,
                "detected": n_flagged > 0,
            }
        all_results[f"slack_k={slack_k}"] = results

    out_path = os.path.join(_THIS_DIR, "dead_reckoning_cusum_eval_results.json")
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved {out_path}")
    print("\nSUMMARY:")
    print(json.dumps(all_results, indent=2))


if __name__ == "__main__":
    main()
