"""
Evaluate MissionPlanDeviationDetector.

METHODOLOGY NOTE (found the hard way while building this -- documented
honestly, same convention as every other detector in this project):

1. wp5/wp7 are NOT valid "clean" baselines for this detector. They each
   contain a real waypoint-injection attack -- the aircraft genuinely
   diverges from the planned mission_2_wp_23 route partway through, by
   design of that attack. A route-deviation detector *should* react to
   that. See the "bonus_wp7_real_attack_unmodified" case below: this
   detector catches the real attack in this dataset that GRU/CUSUM
   structurally cannot (GPS stays truthful during command injection, so
   neither of those ever sees anything wrong).

2. The jamming missions (data/gps_spoofing/*_jamming_gps1_dropout_*) looked
   like a better "no route tampering" baseline, but AREN'T clean either --
   during the actual jamming/GPS-denied window, the aircraft genuinely
   drifts off the planned route (no position reference to navigate by),
   which is a real effect, not a bug, and it swamped calibration with huge
   "normal" deviation values.

3. What's actually clean: the PRE-JAM portion of each jamming mission --
   before jamming starts, GPS is available and commands were never
   tampered with, so the aircraft is genuinely plan-following. Each
   mission's own *_attack_onset.json gives the exact jam-start time, used
   here to isolate that portion (~126 rows / ~25s per file at this
   dataset's ~5Hz GPS rate). Six of the seven jamming missions' pre-jam
   portions are pooled for calibration; the seventh is held out for the
   false-alarm and synthetic-spoof tests below.

CAVEAT this leaves, stated plainly: the test window is short (~25s per
mission), so "gradual over 74s" from the wp7-based tests becomes "gradual
over the whole ~25s clean window" here -- a compressed-timescale version of
the same relative rates, not literally comparable durations.
"""
import os
import sys
import glob
import json

import numpy as np
import pandas as pd

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_THIS_DIR)
sys.path.insert(0, _THIS_DIR)

from mission_plan_deviation_detector import MissionPlanDeviationDetector  # noqa: E402

DATA = os.path.join(_REPO_ROOT, "data")
WP7_GPS = os.path.join(DATA, "waypoint_injection", "mission_2_wp_23_attack_add_wp_7_alt_0001_gps.csv")

_GEN_DIR = os.path.join(_THIS_DIR, "_missionplan_eval_tmp")
os.makedirs(_GEN_DIR, exist_ok=True)

HELD_OUT = "mission_2_wp_23_jamming_gps1_dropout_60s"  # excluded from calibration pool


def pre_jam_only(gps_path: str, onset_path: str) -> pd.DataFrame:
    df = pd.read_csv(gps_path)
    df["Timestamp"] = pd.to_datetime(df["Timestamp"])
    t0 = df["Timestamp"].iloc[0]
    elapsed_s = (df["Timestamp"] - t0).dt.total_seconds()
    onset = json.load(open(onset_path))
    return df[elapsed_s < onset["jam_start_elapsed_s"]].drop(columns=["Timestamp"])


def build_calibration_pool() -> str:
    """Pool pre-jam (clean) rows from every jamming mission EXCEPT the held-out one."""
    frames = []
    for gps_path in sorted(glob.glob(os.path.join(DATA, "gps_spoofing", "mission_2_wp_23_jamming_gps1_dropout_*_gps.csv"))):
        name = os.path.basename(gps_path).replace("_gps.csv", "")
        if name == HELD_OUT:
            continue
        onset_path = os.path.join(DATA, "gps_spoofing", f"{name}_attack_onset.json")
        if not os.path.exists(onset_path):
            continue
        frames.append(pre_jam_only(gps_path, onset_path))
    pooled = pd.concat(frames, ignore_index=True)
    out_path = os.path.join(_GEN_DIR, "calib_pooled_prejam.csv")
    pooled.to_csv(out_path, index=False)
    return out_path, len(frames)


def inject_abrupt(gps_file, out_path, jump_frac, offset_deg):
    df = pd.read_csv(gps_file).copy()
    jump_row = int(len(df) * jump_frac)
    df.loc[jump_row:, "Lat"] += offset_deg
    df.loc[jump_row:, "Lng"] += offset_deg
    df.to_csv(out_path, index=False)


def inject_gradual(gps_file, out_path, start_frac, end_frac, total_offset_deg):
    df = pd.read_csv(gps_file).copy()
    n = len(df)
    start_row, end_row = int(n * start_frac), int(n * end_frac)
    n_rows = max(1, end_row - start_row)
    deg_per_row = total_offset_deg / n_rows
    for k, row_i in enumerate(range(start_row, min(end_row, n))):
        df.loc[row_i, "Lat"] += deg_per_row * k
        df.loc[row_i, "Lng"] += deg_per_row * k
    df.loc[end_row:, "Lat"] += total_offset_deg
    df.loc[end_row:, "Lng"] += total_offset_deg
    df.to_csv(out_path, index=False)


def main():
    calib_path, n_pooled = build_calibration_pool()
    print(f"Calibration pool: {n_pooled} jamming missions' pre-jam (clean) portions pooled")

    held_out_gps = os.path.join(DATA, "gps_spoofing", f"{HELD_OUT}_gps.csv")
    held_out_onset = os.path.join(DATA, "gps_spoofing", f"{HELD_OUT}_attack_onset.json")
    test_clean = pre_jam_only(held_out_gps, held_out_onset)
    test_clean_path = os.path.join(_GEN_DIR, "test_clean_prejam.csv")
    test_clean.to_csv(test_clean_path, index=False)
    print(f"Held-out test mission ({HELD_OUT}): {len(test_clean)} pre-jam rows")

    abrupt_path = os.path.join(_GEN_DIR, "test_abrupt_200m.csv")
    grad_slow_path = os.path.join(_GEN_DIR, "test_grad200_slow.csv")
    grad_fast_path = os.path.join(_GEN_DIR, "test_grad200_fast.csv")
    grad_small_path = os.path.join(_GEN_DIR, "test_grad65_slow.csv")
    inject_abrupt(test_clean_path, abrupt_path, 0.55, 0.0018)
    inject_gradual(test_clean_path, grad_slow_path, 0.55, 0.95, 0.0018)
    inject_gradual(test_clean_path, grad_fast_path, 0.55, 0.65, 0.0018)
    inject_gradual(test_clean_path, grad_small_path, 0.55, 0.95, 0.00058)

    det = MissionPlanDeviationDetector(k=8.0)
    threshold = det.calibrate(calib_path)
    print(f"\nCalibrated: median={det.calib_median:.2f}m  MAD={det.calib_mad:.2f}m  -> threshold={threshold:.2f}m")

    results = {"k": 8.0, "threshold_m": round(threshold, 2),
               "calib_median_m": round(det.calib_median, 2), "calib_mad_m": round(det.calib_mad, 2),
               "calib_missions_pooled": n_pooled}

    for name, gps_f in [
        ("held_out_clean", test_clean_path),
        ("abrupt_200m", abrupt_path),
        ("gradual_200m_slow_40pct_span", grad_slow_path),
        ("gradual_200m_fast_10pct_span", grad_fast_path),
        ("gradual_65m_slow_40pct_span", grad_small_path),
    ]:
        r = det.score(gps_f)
        n_flagged = int(r.is_flagged.sum())
        max_dev = float(r.deviation_m.max()) if r.num_points else 0.0
        print(f"\n[{name}] points={r.num_points}  flagged={n_flagged}  "
              f"max_deviation={max_dev:.2f}m (threshold={threshold:.2f}m)")
        results[name] = {
            "num_points": r.num_points,
            "flagged_points": n_flagged,
            "max_deviation_m": round(max_dev, 2),
            "detected": n_flagged > 0,
        }

    # Bonus: the real waypoint-injection attack in wp7, unmodified
    r_wp7_real = det.score(WP7_GPS)
    n_flagged_wp7 = int(r_wp7_real.is_flagged.sum())
    print(f"\n[BONUS: wp7_real_attack_unmodified] points={r_wp7_real.num_points}  "
          f"flagged={n_flagged_wp7}  max_deviation={r_wp7_real.deviation_m.max():.2f}m")
    results["bonus_wp7_real_attack_unmodified"] = {
        "num_points": r_wp7_real.num_points,
        "flagged_points": n_flagged_wp7,
        "max_deviation_m": round(float(r_wp7_real.deviation_m.max()), 2),
        "detected": n_flagged_wp7 > 0,
        "note": "wp7's own real command-injection attack, no synthetic GPS spoof applied",
    }

    out_path = os.path.join(_THIS_DIR, "mission_plan_deviation_eval_results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved {out_path}")
    print("\nSUMMARY:")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
