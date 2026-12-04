"""
End-to-end test of Tier-1 spoofing fusion: GRU + CUSUM + mission-plan
deviation, run on the SAME four scenarios, combined per-bin through
SpoofingFusionEngine.

METHODOLOGY NOTE, found the hard way while building this (first version of
this script used wp7 as the "clean" base and it was wrong): wp7 is clean
for GRU/CUSUM (its own real attack is command injection -- GPS stays
truthful, so neither sees anything wrong) but NOT clean for mission-plan
deviation, which correctly reacts to wp7's own real route deviation (see
eval_mission_plan_deviation.py's "bonus_wp7_real_attack_unmodified" case).
Using wp7 as "clean" here made mission-plan look broken when it was
actually just right about a different, real thing.

Fix: reuse the exact split already validated in
eval_mission_plan_deviation.py -- 6 jamming missions' pre-jam portions
pooled for calibration, the 7th (dropout_60s) held out. That held-out
segment (~126 rows, ~25s, genuinely attack-free for ALL THREE detectors)
is the shared scoring base here, with the same synthetic injections from
eval_mission_plan_deviation.py layered on top at matching proportional
fractions (the segment is short, so absolute row numbers from the wp7-based
tests don't transfer -- fractions do).
"""
import os
import sys
import json
import glob

import numpy as np
import pandas as pd
import torch  # noqa: F401

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_THIS_DIR)
_FL_TS_DIR = os.path.join(_REPO_ROOT, "fl-time-series")
sys.path.insert(0, _THIS_DIR)
sys.path.insert(0, _FL_TS_DIR)

from gps_sensor_validator import GPSSensorValidator, GPS_FEATURES  # noqa: E402
from models.gru_model import GRUModel  # noqa: E402
from dead_reckoning_cusum_detector import DeadReckoningCusumDetector  # noqa: E402
from mission_plan_deviation_detector import MissionPlanDeviationDetector  # noqa: E402
from spoofing_fusion import SpoofingFusionEngine, SpoofingLevel  # noqa: E402

DATA = os.path.join(_REPO_ROOT, "data")
TRAIN_GPS = os.path.join(DATA, "waypoint_injection", "mission_2_wp_23_attack_add_wp_5_alt_0005_gps.csv")
TRAIN_IMU = os.path.join(DATA, "waypoint_injection", "mission_2_wp_23_attack_add_wp_5_alt_0005_imu.csv")
VAL_DIR = os.path.join(DATA, "validate", "gps-imu")

HELD_OUT = "mission_2_wp_23_jamming_gps1_dropout_60s"
HELD_OUT_GPS = os.path.join(DATA, "gps_spoofing", f"{HELD_OUT}_gps.csv")
HELD_OUT_IMU = os.path.join(DATA, "gps_spoofing", f"{HELD_OUT}_imu.csv")
HELD_OUT_ONSET = os.path.join(DATA, "gps_spoofing", f"{HELD_OUT}_attack_onset.json")

_GEN_DIR = os.path.join(_THIS_DIR, "_fusion_eval_tmp")
os.makedirs(_GEN_DIR, exist_ok=True)

NUM_BINS = 20
# proportional fractions within the short clean segment (same style as
# eval_mission_plan_deviation.py's wp7-based tests, scaled to fit)
INJ_START_FRAC, INJ_END_SLOW_FRAC, INJ_END_FAST_FRAC = 0.30, 0.90, 0.50


def pre_jam_only(gps_path, onset_path):
    df = pd.read_csv(gps_path)
    df["Timestamp"] = pd.to_datetime(df["Timestamp"])
    elapsed_s = (df["Timestamp"] - df["Timestamp"].iloc[0]).dt.total_seconds()
    onset = json.load(open(onset_path))
    return df[elapsed_s < onset["jam_start_elapsed_s"]].drop(columns=["Timestamp"]).reset_index(drop=True)


def clean_gps(df_or_path, out_path):
    df = pd.read_csv(df_or_path) if isinstance(df_or_path, str) else df_or_path.copy()
    bad = df["Status"] < 3
    for feat in GPS_FEATURES:
        df.loc[bad, feat] = np.nan
    df[GPS_FEATURES] = df[GPS_FEATURES].ffill().bfill()
    df.to_csv(out_path, index=False)


def inject_abrupt(df, out_path, jump_frac, offset_deg):
    df = df.copy()
    jump_row = int(len(df) * jump_frac)
    df.loc[jump_row:, "Lat"] += offset_deg
    df.loc[jump_row:, "Lng"] += offset_deg
    df.to_csv(out_path, index=False)


def inject_gradual(df, out_path, start_frac, end_frac, total_offset_deg):
    df = df.copy()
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


def to_bins(flags, n_total, num_bins=NUM_BINS):
    bins = [False] * num_bins
    for i, f in enumerate(flags):
        if f:
            b = min(int((i / n_total) * num_bins), num_bins - 1)
            bins[b] = True
    return bins


def fixed_normalization(validator, gps_file):
    df = pd.read_csv(gps_file)
    good = df[df["Status"] >= 3]
    means, stds = validator.feature_means.copy(), validator.feature_stds.copy()
    for i, feat in enumerate(GPS_FEATURES):
        means[i] = float(good[feat].mean())
        stds[i] = float(good[feat].std())
    return means, stds


def build_gru_calibration_file():
    gps_parts = [pd.read_csv(os.path.join(VAL_DIR, f"gps_client_{i:03d}.csv")) for i in range(3)]
    imu_parts = [pd.read_csv(os.path.join(VAL_DIR, f"imu_client_{i:03d}.csv")) for i in range(3)]
    raw = os.path.join(_GEN_DIR, "calib_gps_raw.csv")
    pd.concat(gps_parts).sort_values("TimeUS").to_csv(raw, index=False)
    pd.concat(imu_parts).sort_values("TimeUS").to_csv(os.path.join(_GEN_DIR, "calib_imu.csv"), index=False)
    clean_gps(raw, os.path.join(_GEN_DIR, "calib_gps_clean.csv"))


def build_missionplan_calibration_pool():
    frames = []
    for gps_path in sorted(glob.glob(os.path.join(DATA, "gps_spoofing", "mission_2_wp_23_jamming_gps1_dropout_*_gps.csv"))):
        name = os.path.basename(gps_path).replace("_gps.csv", "")
        if name == HELD_OUT:
            continue
        onset_path = os.path.join(DATA, "gps_spoofing", f"{name}_attack_onset.json")
        if not os.path.exists(onset_path):
            continue
        frames.append(pre_jam_only(gps_path, onset_path))
    out_path = os.path.join(_GEN_DIR, "missionplan_calib_pool.csv")
    pd.concat(frames, ignore_index=True).to_csv(out_path, index=False)
    return out_path


def main():
    print(f"Shared clean base: {HELD_OUT} pre-jam portion (held out from mission-plan's own calibration pool)")
    clean_df = pre_jam_only(HELD_OUT_GPS, HELD_OUT_ONSET)
    print(f"  {len(clean_df)} rows (~{len(clean_df)/5:.0f}s at this dataset's ~5Hz GPS rate)")

    scenarios_raw, scenarios_clean = {}, {}
    clean_df.to_csv(os.path.join(_GEN_DIR, "clean_raw.csv"), index=False)
    scenarios_raw["clean"] = os.path.join(_GEN_DIR, "clean_raw.csv")
    inject_abrupt(clean_df, os.path.join(_GEN_DIR, "abrupt_raw.csv"), INJ_START_FRAC, 0.0018)
    scenarios_raw["abrupt_200m"] = os.path.join(_GEN_DIR, "abrupt_raw.csv")
    inject_gradual(clean_df, os.path.join(_GEN_DIR, "grad200_slow_raw.csv"), INJ_START_FRAC, INJ_END_SLOW_FRAC, 0.0018)
    scenarios_raw["gradual_200m_slow"] = os.path.join(_GEN_DIR, "grad200_slow_raw.csv")
    inject_gradual(clean_df, os.path.join(_GEN_DIR, "grad65_slow_raw.csv"), INJ_START_FRAC, INJ_END_SLOW_FRAC, 0.00058)
    scenarios_raw["gradual_65m_slow"] = os.path.join(_GEN_DIR, "grad65_slow_raw.csv")

    for name, raw_path in scenarios_raw.items():
        clean_path = os.path.join(_GEN_DIR, f"{name}_clean.csv")
        clean_gps(raw_path, clean_path)
        scenarios_clean[name] = clean_path
    clean_gps(TRAIN_GPS, os.path.join(_GEN_DIR, "train_gps_clean.csv"))
    build_gru_calibration_file()

    print("Calibrating GRU (on wp5, as in every other eval this round)...")
    gru = GPSSensorValidator(checkpoint_path=os.path.join(_THIS_DIR, "checkpoints", "gru_regression_server_round_3.pt"),
                              model_cls=GRUModel)
    gru.fit_normalization(os.path.join(_GEN_DIR, "train_gps_clean.csv"), TRAIN_IMU)
    gru.feature_means, gru.feature_stds = fixed_normalization(gru, os.path.join(_GEN_DIR, "train_gps_clean.csv"))
    gru.calibrate(os.path.join(_GEN_DIR, "calib_gps_clean.csv"), os.path.join(_GEN_DIR, "calib_imu.csv"), k=4.0)

    print("Calibrating CUSUM (on wp5)...")
    cusum = DeadReckoningCusumDetector(step_s=2.0, slack_k=0.5)
    cusum.calibrate(TRAIN_GPS, TRAIN_IMU)

    print("Calibrating mission-plan deviation (6 pooled jamming missions, dropout_60s held out)...")
    calib_pool = build_missionplan_calibration_pool()
    missionplan = MissionPlanDeviationDetector(k=8.0)
    missionplan.calibrate(calib_pool)

    engine = SpoofingFusionEngine()
    results = {}
    n = len(clean_df)
    injected_bins = set(range(int(n * INJ_START_FRAC / n * NUM_BINS), int(n * INJ_END_SLOW_FRAC / n * NUM_BINS) + 1))

    for name in scenarios_raw:
        gru_r = gru.score(scenarios_clean[name], HELD_OUT_IMU)
        cusum_r = cusum.score(scenarios_raw[name], HELD_OUT_IMU)
        mp_r = missionplan.score(scenarios_raw[name])

        gru_bins = to_bins(gru_r.is_attack, max(len(gru_r.is_attack), 1))
        cusum_bins = to_bins(cusum_r.is_flagged, max(cusum_r.num_steps, 1))
        mp_bins = to_bins(mp_r.is_flagged, max(mp_r.num_points, 1))

        timeline = [engine.evaluate(gru_bins[b], cusum_bins[b], mp_bins[b]) for b in range(NUM_BINS)]
        levels = [t.level.value for t in timeline]
        confirmed = sum(1 for t in timeline if t.level == SpoofingLevel.CONFIRMED)
        suspected = sum(1 for t in timeline if t.level == SpoofingLevel.SUSPECTED)

        print(f"\n[{name}] (GRU windows={len(gru_r.is_attack)} CUSUM steps={cusum_r.num_steps} mission-plan pts={mp_r.num_points})")
        print(f"  GRU bins:          {''.join('X' if b else '.' for b in gru_bins)}")
        print(f"  CUSUM bins:        {''.join('X' if b else '.' for b in cusum_bins)}")
        print(f"  Mission-plan bins: {''.join('X' if b else '.' for b in mp_bins)}")
        print(f"  Fused verdict:     {''.join({'normal':'.','suspected':'s','confirmed':'C','unknown':'?'}[l] for l in levels)}")
        print(f"  {confirmed} CONFIRMED bin(s), {suspected} SUSPECTED bin(s), out of {NUM_BINS}")
        if name != "clean":
            hit = any(timeline[b].level in (SpoofingLevel.SUSPECTED, SpoofingLevel.CONFIRMED) for b in injected_bins if b < NUM_BINS)
            hit_confirmed = any(timeline[b].level == SpoofingLevel.CONFIRMED for b in injected_bins if b < NUM_BINS)
            print(f"  Injected region (bins {sorted(b for b in injected_bins if b < NUM_BINS)}): "
                  f"{'CONFIRMED' if hit_confirmed else ('SUSPECTED only' if hit else 'MISSED')}")

        results[name] = {"gru_bins": gru_bins, "cusum_bins": cusum_bins, "mission_plan_bins": mp_bins,
                          "fused_levels": levels, "confirmed_bins": confirmed, "suspected_bins": suspected}

    out_path = os.path.join(_THIS_DIR, "spoofing_fusion_eval_results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
