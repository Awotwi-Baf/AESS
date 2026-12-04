#!/usr/bin/env python3
"""Extract GPS/IMU from a dataflash .BIN into CSVs matching drift-fairroad-2's
column layout, using REAL wall-clock timestamps (not elapsed MM:SS) so the
project's own label_csv_with_periods.py can parse them without ambiguity."""
import sys
import csv
import datetime
from pymavlink import mavutil

GPS_FIELDS = ['TimeUS', 'I', 'Status', 'GMS', 'GWk', 'NSats', 'HDop',
              'Lat', 'Lng', 'Alt', 'Spd', 'GCrs', 'VZ', 'Yaw', 'U']
GPS_HEADER = ['', 'Timestamp', '', 'TimeUS', 'GPS_ID', 'Status', 'GMS', 'GWk',
              'Nstats', 'HDop', 'Lat', 'Lng', 'Alt', 'Spd', 'GCrs', 'VZ', 'Yaw', 'U']

IMU_FIELDS = ['TimeUS', 'I', 'GyrX', 'GyrY', 'GyrZ', 'AccX', 'AccY', 'AccZ',
              'EG', 'EA', 'T', 'GH', 'AH', 'GHz', 'AHz']
IMU_HEADER = ['', 'Timestamp', '', 'TimeUS', 'I', 'GyrX', 'GyrY', 'GyrZ',
              'AccX', 'AccY', 'AccZ', 'EG', 'EA', 'T', 'GH', 'AH', 'GHz', 'AHz']

def main():
    bin_path = sys.argv[1]
    gps_out = sys.argv[2]
    imu_out = sys.argv[3]
    flight_start_unix = float(sys.argv[4])  # wall-clock unix time at TimeUS=t0

    mlog = mavutil.mavlink_connection(bin_path)

    gps_rows = []
    imu_rows = []
    t0_us = None
    idx_gps = 0
    idx_imu = 0

    while True:
        msg = mlog.recv_match(type=['GPS', 'IMU'], blocking=False)
        if msg is None:
            break
        d = msg.to_dict()
        time_us = d.get('TimeUS', 0)
        if t0_us is None:
            t0_us = time_us
        wall_time = flight_start_unix + (time_us - t0_us) / 1e6
        ts = datetime.datetime.utcfromtimestamp(wall_time).strftime('%Y-%m-%d %H:%M:%S.%f')
        mtype = d.get('mavpackettype')

        if mtype == 'GPS':
            row = [idx_gps, ts, 'GPS'] + [d.get(f, '') for f in GPS_FIELDS]
            gps_rows.append(row)
            idx_gps += 1
        elif mtype == 'IMU':
            row = [idx_imu, ts, 'IMU'] + [d.get(f, '') for f in IMU_FIELDS]
            imu_rows.append(row)
            idx_imu += 1

    with open(gps_out, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(GPS_HEADER)
        w.writerows(gps_rows)

    with open(imu_out, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(IMU_HEADER)
        w.writerows(imu_rows)

    print(f"GPS rows: {len(gps_rows)} -> {gps_out}")
    print(f"IMU rows: {len(imu_rows)} -> {imu_out}")

if __name__ == '__main__':
    main()
