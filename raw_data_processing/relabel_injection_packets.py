#!/usr/bin/env python3
"""Relabel a SITL waypoint-injection packet capture so Label=1 marks the injection
traffic itself.

pcap_to_labeled_csv.py labeled the *flight leg* to the injected waypoint (hundreds of
seconds after the upload), so every packet of the actual mission upload was Label=0
and the Label=1 packets were ordinary telemetry. The original wp5/wp7 data labels the
attack traffic (the burst on port 5762), so this script does the same: Label=1 for
packets inside [injection_start_unix - before, injection_end_unix + after] from the
scenario's *_attack_onset.json (the MISSION_REQUEST_LIST / MISSION_COUNT /
MISSION_ITEM / MISSION_ACK handshake).

Usage: python relabel_injection_packets.py <packets_labeled.csv> <attack_onset.json> [before_s=0.05] [after_s=0.10]
"""
import json
import sys

import pandas as pd

csv_path, onset_path = sys.argv[1], sys.argv[2]
before = float(sys.argv[3]) if len(sys.argv) > 3 else 0.05
after = float(sys.argv[4]) if len(sys.argv) > 4 else 0.10

tl = json.load(open(onset_path))
start = tl['injection_start_unix'] - before
end = tl['injection_end_unix'] + after

df = pd.read_csv(csv_path)
unix = (pd.to_datetime(df['Timestamp']) - pd.Timestamp('1970-01-01')) / pd.Timedelta('1s')
old_pos = int(df['Label'].sum())
df['Label'] = ((unix >= start) & (unix <= end)).astype(int)
df.to_csv(csv_path, index=False)
print(f"{csv_path}: window {end - start:.2f}s, Label=1 rows {old_pos} -> {int(df['Label'].sum())} of {len(df)}")
