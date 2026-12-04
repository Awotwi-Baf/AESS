#!/usr/bin/env python3
"""Parse a tcp-port-5762 pcap capture into the project's network_packets
labeled CSV format (Timestamp,SrcPort,DstPort,Length,MsgID,Protocol,Label).

Uses tshark's own CLI field-extraction (not pyshark -- pyshark's Python
wrapper depends on asyncio APIs removed in Python 3.14, e.g.
asyncio.set_child_watcher) piped through pymavlink's streaming MAVLink
parser, which correctly handles multiple messages per TCP segment and
messages split across segment boundaries."""
import sys
import json
import subprocess
import datetime
import pandas as pd
from pymavlink import mavutil

pcap_path = sys.argv[1]
timeline_path = sys.argv[2]
mode_arg = sys.argv[3]
out_path = sys.argv[4]

with open(timeline_path) as f:
    timeline = json.load(f)

if mode_arg == 'jam':
    attack_start = timeline['jam_start_unix']
    attack_end = timeline['jam_end_unix']
else:
    idx = int(mode_arg)
    item_times = {int(k): v for k, v in timeline['item_times_unix'].items()}
    attack_start = item_times[idx]
    attack_end = item_times[idx + 1]
print(f"Attack window: {attack_start} -> {attack_end} ({attack_end-attack_start:.1f}s)")

fields_out = subprocess.run(
    ['tshark', '-r', pcap_path, '-T', 'fields',
     '-e', 'frame.time_epoch', '-e', 'tcp.srcport', '-e', 'tcp.dstport',
     '-e', 'tcp.len', '-e', 'tcp.payload',
     '-E', 'separator=|'],
    capture_output=True, text=True, check=True
).stdout

mav_parser = mavutil.mavlink.MAVLink(None)
rows = []
n_packets = 0
for line in fields_out.splitlines():
    parts = line.split('|')
    if len(parts) != 5:
        continue
    ts_str, srcport, dstport, length, payload_hex = parts
    if not payload_hex:
        continue
    n_packets += 1
    ts = float(ts_str)
    try:
        raw_bytes = bytes.fromhex(payload_hex.replace(':', ''))
    except ValueError:
        continue
    for b in raw_bytes:
        try:
            msg = mav_parser.parse_char(bytes([b]))
        except Exception:
            msg = None
        if msg is not None:
            rows.append({
                'Timestamp': ts,
                'SrcPort': int(srcport) if srcport else None,
                'DstPort': int(dstport) if dstport else None,
                'Length': int(length) if length else None,
                'MsgID': msg.get_msgId(), 'Protocol': 1,
            })

print(f"{n_packets} TCP packets with payload, {len(rows)} MAVLink messages parsed")

df = pd.DataFrame(rows)
df['Label'] = ((df['Timestamp'] >= attack_start) & (df['Timestamp'] <= attack_end)).astype(int)
df['Timestamp'] = df['Timestamp'].apply(
    lambda t: datetime.datetime.utcfromtimestamp(t).strftime('%Y-%m-%d %H:%M:%S.%f'))
df.to_csv(out_path, index=False)

n1 = int(df['Label'].sum())
print(f"Rows: {len(df)}  label=1: {n1}  label=0: {len(df)-n1}")
print(f"Saved: {out_path}")
