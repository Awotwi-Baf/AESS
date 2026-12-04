"""
Evaluate ManualControlConsistencyDetector against a REAL ArduPilot SITL
manual-control flight -- not the synthetic fallback. SITL was built and run
in this session (see fly_manual_control_sitl.py), flying the identical
scripted RC-stick timeline as manual_control_simulator.py's
default_clean_timeline(), in real ALT_HOLD mode via RC_CHANNELS_OVERRIDE.

PHASE-BOUNDARY NOTE: the real flight's dataflash log starts recording
before ALT_HOLD/the scripted sequence begins (takeoff in GUIDED happens
first). T0 below is the real, directly-observed TimeUS of the first
genuinely-neutral RC sample after ALT_HOLD engaged (found by inspecting
the extracted RC CSV's own transitions) -- confirmed, by checking every
subsequent transition's spacing, to track the scripted phase durations
to within ~0.1-0.2s of real time (SITL ran at speedup=1).

Same three attack scenarios as the synthetic eval, injected onto this
REAL clean GPS trace at the equivalent real-elapsed-time windows.
"""
import json
import os
import sys

import pandas as pd

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _THIS_DIR)

from manual_control_consistency_detector import ManualControlConsistencyDetector  # noqa: E402
from eval_manual_control_detector import inject_position_drift, inject_freeze  # noqa: E402

_GEN_DIR = os.path.join(_THIS_DIR, "_manual_control_data")

T0_S = 110.256713  # observed start of the scripted stick sequence, this log

SCENARIOS = {
    "position_drift_during_motion": ("drift", T0_S + 21.0, T0_S + 31.0, 40.0),
    "freeze_during_motion": ("freeze", T0_S + 59.0, T0_S + 67.0, None),
    "drift_during_hover": ("drift", T0_S + 39.0, T0_S + 51.0, 15.0),
}


def main():
    gps_path = os.path.join(_GEN_DIR, "sitl_real_gps.csv")
    imu_path = os.path.join(_GEN_DIR, "sitl_real_imu.csv")
    rc_path = os.path.join(_GEN_DIR, "sitl_real_rc.csv")

    gps_clean = pd.read_csv(gps_path)

    det = ManualControlConsistencyDetector()
    threshold = det.calibrate(gps_path, imu_path, rc_path)
    print(f"Calibrated on REAL clean SITL flight: median={det.calib_median:.3f}m  "
          f"MAD={det.calib_mad:.3f}m  max={det.calib_max:.3f}m  -> threshold={threshold:.3f}m")

    r_clean = det.score(gps_path, imu_path, rc_path)
    base_flagged = set(r_clean.flagged_indices)
    print(f"[clean] flagged={len(base_flagged)}/{r_clean.num_steps}  max_score={r_clean.mismatch_score_m.max():.3f}m")

    results = {
        "threshold_m": round(threshold, 3),
        "calib_median_m": round(det.calib_median, 3),
        "calib_mad_m": round(det.calib_mad, 3),
        "source": "real ArduPilot SITL flight (fly_manual_control_sitl.py)",
        "clean": {
            "num_steps": r_clean.num_steps,
            "flagged_steps": len(base_flagged),
            "max_score_m": round(float(r_clean.mismatch_score_m.max()), 3),
        },
    }

    for name, (kind, start_s, end_s, mag) in SCENARIOS.items():
        if kind == "drift":
            gps_variant = inject_position_drift(gps_clean, start_s, end_s, mag)
        else:
            gps_variant = inject_freeze(gps_clean, start_s, end_s)
        variant_path = os.path.join(_GEN_DIR, f"real_eval_{name}_gps.csv")
        gps_variant.to_csv(variant_path, index=False)

        r = det.score(variant_path, imu_path, rc_path)
        new_flagged = set(r.flagged_indices) - base_flagged
        flagged_times = sorted(r.step_times_s[i] for i in new_flagged)
        max_score = float(r.mismatch_score_m.max()) if r.num_steps else 0.0
        print(f"[{name}] injected=({start_s - T0_S:.0f},{end_s - T0_S:.0f})s-of-script  "
              f"new={len(new_flagged)}  new_flag_script_times={[round(t - T0_S, 1) for t in flagged_times]}  "
              f"max_score={max_score:.3f}m (threshold={threshold:.3f}m)")
        results[name] = {
            "num_steps": r.num_steps,
            "new_flagged_steps": len(new_flagged),
            "max_score_m": round(max_score, 3),
            "detected": len(new_flagged) > 0,
        }

    out_path = os.path.join(_THIS_DIR, "manual_control_detector_real_eval_results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved {out_path}")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
