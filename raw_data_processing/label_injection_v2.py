#!/usr/bin/env python3
"""Label an injection scenario's GPS/IMU CSVs directly (same reliable
direct-comparison approach used for the jamming scenario), applying the
same column filtering as label_csv_with_periods.py but computing the
Label column ourselves instead of relying on its comparison logic."""
import sys
import json
import pandas as pd

BASE = sys.argv[1]

with open(f'{BASE}_attack_onset.json') as f:
    timeline = json.load(f)

idx = timeline['idx']
item_times = {int(k): v for k, v in timeline['item_times_unix'].items()}
# MISSION_CURRENT=N means N is the active target; the leg that actually
# flies to and arrives at the injected waypoint idx spans
# [item_times[idx] (idx becomes target), item_times[idx+1] (idx reached)].
attack_start_unix = item_times[idx]
attack_end_unix = item_times[idx + 1]
print(f"Attack window: leg flying to injected item {idx} (target set -> reached)")
print(f"  duration: {attack_end_unix - attack_start_unix:.1f}s")

def process(ftype):
    csv_path = f'{BASE}_{ftype}.csv'
    df = pd.read_csv(csv_path, header=None, skiprows=1)
    ts = pd.to_datetime(df.iloc[:, 1])
    unix_ts = (ts - pd.Timestamp('1970-01-01')) / pd.Timedelta('1s')

    if ftype == 'gps':
        filter_mask = df.iloc[:, 4] != 1
        df = df[filter_mask].reset_index(drop=True)
        unix_ts = unix_ts[filter_mask].reset_index(drop=True)
        df = df.iloc[:, [1, 10, 11, 12]].copy()
    else:
        all_cols = list(range(df.shape[1]))
        cols_to_remove = [0, 2, 3, 11, 12, 14, 15]
        cols_to_keep = [i for i in all_cols if i not in cols_to_remove and i < 18]
        df = df.iloc[:, cols_to_keep].copy()

    labels = ((unix_ts >= attack_start_unix) & (unix_ts <= attack_end_unix)).astype(int).reset_index(drop=True)
    df = df.reset_index(drop=True)
    df['Label'] = labels
    df.columns = range(df.shape[1])

    out_path = f'{BASE}_{ftype}_labeled.csv'
    df.to_csv(out_path, index=False, header=False)
    n1 = int(labels.sum())
    print(f"{ftype.upper()}: {len(labels)} rows -> label=1: {n1}, label=0: {len(labels)-n1} -> {out_path}")

process('gps')
process('imu')
