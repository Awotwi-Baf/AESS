#!/usr/bin/env python3
"""Label the two ORIGINAL waypoint-injection scenarios' GPS/IMU data,
which never got GPS/IMU labels (only packet-level labels). Uses the GPS
message's own GWk/GMS (GPS week + time-of-week) to derive an unambiguous
absolute timestamp per row -- independent of the file's own ambiguous
"MM:SS.s" Timestamp string -- then aligns that against the attack window
already established in the packet-labeled CSV (real wall-clock time,
local/EST = UTC-5, confirmed by cross-checking against the GPS-derived
time for the same rows)."""
import sys
import datetime
import pandas as pd

PROJ = '/mnt/c/Users/awotw/Documents/morgan/depa/Drone/drift-fairroad-2/drift-fairroad-2'
GPS_EPOCH = datetime.datetime(1980, 1, 6)
LEAP_SECONDS = 18
TZ_OFFSET_HOURS = -5  # EST


def gps_row_to_local_time(gwk, gms):
    utc = GPS_EPOCH + datetime.timedelta(weeks=int(gwk), milliseconds=int(gms)) \
          - datetime.timedelta(seconds=LEAP_SECONDS)
    return utc + datetime.timedelta(hours=TZ_OFFSET_HOURS)


def main(scenario):
    base = f'{PROJ}/data/waypoint_injection/{scenario}'
    packet_path = f'{PROJ}/data/network_packets/{scenario}_labeled.csv'

    packets = pd.read_csv(packet_path)
    packets['Timestamp'] = pd.to_datetime(packets['Timestamp'])
    attack_rows = packets[packets['Label'] == 1].sort_values('Timestamp').reset_index(drop=True)

    # Attack packets arrive in discrete bursts, not one continuous span --
    # split into separate periods wherever the gap exceeds 1s (matching
    # raw_data_processing/find_time_periods.py's own gap-threshold logic),
    # rather than taking one global min/max that would wrongly include the
    # idle gaps between bursts as "attack".
    gaps = attack_rows['Timestamp'].diff().dt.total_seconds()
    period_id = (gaps > 1.0).cumsum()
    periods = []
    for _, grp in attack_rows.groupby(period_id):
        periods.append((grp['Timestamp'].min(), grp['Timestamp'].max()))
    total_span = sum((e - s).total_seconds() for s, e in periods)
    print(f"[{scenario}] {len(periods)} attack burst(s) found, total {total_span:.1f}s active:")
    for s, e in periods:
        print(f"    {s} -> {e}  ({(e-s).total_seconds():.2f}s)")

    # ---- GPS ----
    gps = pd.read_csv(f'{base}_gps.csv', header=None, skiprows=1)
    # columns: idx,Timestamp,MsgType,TimeUS,GPS_ID,Status,GMS,GWk,Nstats,HDop,Lat,Lng,Alt,Spd,GCrs,VZ,Yaw,U
    gps['local_time'] = gps.apply(lambda r: gps_row_to_local_time(r[7], r[6]), axis=1)

    def in_any_period(t):
        return any(s <= t <= e for s, e in periods)

    gps_label = gps['local_time'].apply(in_any_period).astype(int)

    # filter+format matching the established _labeled.csv convention
    gps_filtered = gps[gps[4] != 1].copy()  # drop secondary-GPS rows (GPS_ID==1)
    gps_label_f = gps_label[gps[4] != 1].reset_index(drop=True)
    gps_out = gps_filtered[[1, 10, 11, 12]].reset_index(drop=True)  # Timestamp,Lat,Lng,Alt
    gps_out['Label'] = gps_label_f
    gps_out.columns = range(gps_out.shape[1])
    gps_out_path = f'{base}_gps_labeled.csv'
    gps_out.to_csv(gps_out_path, index=False, header=False)
    n1 = int(gps_label_f.sum())
    print(f"[{scenario}] GPS: {len(gps_label_f)} rows -> label=1: {n1}, label=0: {len(gps_label_f)-n1} -> {gps_out_path}")

    # ---- IMU ----
    imu = pd.read_csv(f'{base}_imu.csv', header=None, skiprows=1)
    # columns: idx,Timestamp,MsgType,TimeUS,I,GyrX,GyrY,GyrZ,AccX,AccY,AccZ,EG,EA,T,GH,AH,GHz,AHz
    # IMU has no GWk/GMS of its own -- map each row to the nearest GPS row's
    # already-computed local_time via TimeUS (both share the same elapsed-
    # microseconds clock), then apply the identical period-membership check.
    gps_time_map = gps[[3, 'local_time']].sort_values(3).rename(columns={3: 'TimeUS'})
    imu_sorted = imu.sort_values(3).rename(columns={3: 'TimeUS'})
    merged = pd.merge_asof(imu_sorted, gps_time_map, on='TimeUS', direction='nearest')
    merged.index = imu.sort_values(3).index  # restore original row order/index
    imu_label = merged['local_time'].apply(in_any_period).astype(int).sort_index()

    cols_to_remove = [0, 2, 3, 11, 12, 14, 15]
    all_cols = list(range(imu.shape[1]))
    cols_to_keep = [i for i in all_cols if i not in cols_to_remove and i < 18]
    imu_out = imu[cols_to_keep].reset_index(drop=True)
    imu_out['Label'] = imu_label.reset_index(drop=True)
    imu_out.columns = range(imu_out.shape[1])
    imu_out_path = f'{base}_imu_labeled.csv'
    imu_out.to_csv(imu_out_path, index=False, header=False)
    n1i = int(imu_label.sum())
    print(f"[{scenario}] IMU: {len(imu_label)} rows -> label=1: {n1i}, label=0: {len(imu_label)-n1i} -> {imu_out_path}")


if __name__ == '__main__':
    main(sys.argv[1])
