#!/usr/bin/env python3
"""Correct the wall-clock Timestamp column of SITL-generated GPS/IMU CSVs and relabel them.

Problem: bin_to_csv_v2.py assumes the first message in a dataflash .BIN is at the
anchor time it is given. ArduPilot only starts logging at arming, so every row was
shifted:
  * jamming files  (anchor = flight_start_unix): CSV time is ~12 s LATE
  * injection files (anchor = boot heartbeat)  : CSV time is ~22 s EARLY
so the *_attack_onset.json windows did not line up with the physical events.

Fix:
  * Jamming: each file's own physical marker (first / last no-fix GPS row) is
    compared with the scripted jam_start/jam_end -> exact per-file shift.
  * Injection: no such marker exists, so use the GPS week/time-of-week clock stored
    in every GPS row (linear in log time), calibrated with the constant c measured
    on the jamming files:  true_time = GPS_clock - c.  (c varies ~0.7 s between
    runs, so injection windows carry roughly +/-0.4 s uncertainty.)

The applied shift is stored in each onset JSON ("timestamp_shift_s") so re-running
is a no-op. After shifting, label_jamming_v3.py / label_injection_v2.py are re-run
unchanged to regenerate the *_gps_labeled.csv / *_imu_labeled.csv files.

Usage: python fix_sitl_timestamps.py <data_dir>      (e.g. data)
"""
import csv
import datetime
import glob
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
GPS_EPOCH_UNIX = 315964800  # 1980-01-06T00:00:00Z
FMT = '%Y-%m-%d %H:%M:%S.%f'


def unix(series):
    return ((pd.to_datetime(series) - pd.Timestamp('1970-01-01')) / pd.Timedelta('1s'))


def load_gps(base):
    g = pd.read_csv(base + '_gps.csv')
    g = g[g['GPS_ID'] == 0].copy()
    g['csv_unix'] = unix(g['Timestamp'])
    g['gps_clock'] = GPS_EPOCH_UNIX + g['GWk'] * 604800 + g['GMS'] / 1000.0
    return g


def jam_shift(base, timeline):
    """Seconds by which CSV time is later than wall-clock, from the no-fix marker."""
    g = load_gps(base)
    nofix = g[g['Status'] < 3]
    step = float(np.median(np.diff(g['csv_unix'])))
    start = nofix['csv_unix'].min() - timeline['jam_start_unix']
    end = nofix['csv_unix'].max() + step - timeline['jam_end_unix']
    return (start + end) / 2.0, float(np.median(g['gps_clock'] - g['csv_unix']))


def shift_csv(path, delta):
    with open(path, newline='') as f:
        rows = list(csv.reader(f))
    for r in rows[1:]:
        t = datetime.datetime.strptime(r[1], FMT) + datetime.timedelta(seconds=delta)
        r[1] = t.strftime(FMT)
    with open(path, 'w', newline='') as f:
        csv.writer(f).writerows(rows)


def main(data_dir):
    jam_jsons = sorted(glob.glob(f'{data_dir}/gps_spoofing/*jamming*_attack_onset.json'))
    inj_jsons = sorted(glob.glob(f'{data_dir}/waypoint_injection/*_attack_onset.json'))

    plan = {}  # json path -> (delta, method)
    consts = []
    for oj in jam_jsons:
        base = oj.replace('_attack_onset.json', '')
        tl = json.load(open(oj))
        if 'timestamp_shift_s' in tl:
            print(f'skip (already shifted {tl["timestamp_shift_s"]:+.2f}s): {os.path.basename(base)}')
            consts.append(tl['gps_clock_constant_c'])
            continue
        late, clock_off = jam_shift(base, tl)
        plan[oj] = (-late, 'jam_outage_marker', clock_off + late)
        consts.append(clock_off + late)
    c_bar = float(np.mean(consts))
    print(f'GPS-clock calibration constant c = {c_bar:.2f}s (per-run spread {min(consts):.2f}..{max(consts):.2f})')

    for oj in inj_jsons:
        base = oj.replace('_attack_onset.json', '')
        tl = json.load(open(oj))
        if 'timestamp_shift_s' in tl:
            print(f'skip (already shifted {tl["timestamp_shift_s"]:+.2f}s): {os.path.basename(base)}')
            continue
        g = load_gps(base)
        clock_off = float(np.median(g['gps_clock'] - g['csv_unix']))
        plan[oj] = (clock_off - c_bar, 'gps_clock_minus_c', c_bar)

    for oj, (delta, method, c) in plan.items():
        base = oj.replace('_attack_onset.json', '')
        for ft in ('gps', 'imu'):
            shift_csv(f'{base}_{ft}.csv', delta)
        tl = json.load(open(oj))
        tl['timestamp_shift_s'] = delta
        tl['timestamp_shift_method'] = method
        tl['gps_clock_constant_c'] = c
        json.dump(tl, open(oj, 'w'), indent=2)
        print(f'shifted {os.path.basename(base)}: {delta:+.2f}s ({method})')
        script = 'label_jamming_v3.py' if 'jam_start_unix' in tl else 'label_injection_v2.py'
        subprocess.run([sys.executable, os.path.join(HERE, script), base], check=True, stdout=subprocess.DEVNULL)


if __name__ == '__main__':
    main(sys.argv[1])
