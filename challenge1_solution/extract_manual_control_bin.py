"""
Extract GPS/IMU/RCIN from the real SITL manual-control flight's dataflash
.BIN (logs/00000001.BIN, produced by fly_manual_control_sitl.py) into CSVs
matching this project's existing column layout (see
raw_data_processing/bin_to_csv_v2.py) plus an RC csv (new -- no prior
mission in this project ever had non-neutral RCIN, so no RC extraction
path existed yet).
"""
import csv
import datetime
import os
import sys

from pymavlink import mavutil

GPS_FIELDS = ['TimeUS', 'I', 'Status', 'GMS', 'GWk', 'NSats', 'HDop',
              'Lat', 'Lng', 'Alt', 'Spd', 'GCrs', 'VZ', 'Yaw', 'U']
GPS_HEADER = ['', 'Timestamp', '', 'TimeUS', 'GPS_ID', 'Status', 'GMS', 'GWk',
              'Nstats', 'HDop', 'Lat', 'Lng', 'Alt', 'Spd', 'GCrs', 'VZ', 'Yaw', 'U']

IMU_FIELDS = ['TimeUS', 'I', 'GyrX', 'GyrY', 'GyrZ', 'AccX', 'AccY', 'AccZ',
              'EG', 'EA', 'T', 'GH', 'AH', 'GHz', 'AHz']
IMU_HEADER = ['', 'Timestamp', '', 'TimeUS', 'I', 'GyrX', 'GyrY', 'GyrZ',
              'AccX', 'AccY', 'AccZ', 'EG', 'EA', 'T', 'GH', 'AH', 'GHz', 'AHz']

RC_FIELDS = ['TimeUS', 'C1', 'C2', 'C3', 'C4']
RC_HEADER = RC_FIELDS


def main():
    bin_path = sys.argv[1]
    out_dir = sys.argv[2]
    flight_start_unix = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
    os.makedirs(out_dir, exist_ok=True)

    mlog = mavutil.mavlink_connection(bin_path)

    gps_rows, imu_rows, rc_rows = [], [], []
    t0_us = None
    idx_gps = idx_imu = idx_rc = 0

    while True:
        msg = mlog.recv_match(type=['GPS', 'IMU', 'RCIN'], blocking=False)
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
        elif mtype == 'RCIN':
            row = [d.get(f, '') for f in RC_FIELDS]
            rc_rows.append(row)
            idx_rc += 1

    gps_out = os.path.join(out_dir, "sitl_real_gps.csv")
    imu_out = os.path.join(out_dir, "sitl_real_imu.csv")
    rc_out = os.path.join(out_dir, "sitl_real_rc.csv")

    with open(gps_out, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(GPS_HEADER)
        w.writerows(gps_rows)
    with open(imu_out, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(IMU_HEADER)
        w.writerows(imu_rows)
    with open(rc_out, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(RC_HEADER)
        w.writerows(rc_rows)

    print(f"GPS rows: {len(gps_rows)} -> {gps_out}")
    print(f"IMU rows: {len(imu_rows)} -> {imu_out}")
    print(f"RC rows: {len(rc_rows)} -> {rc_out}")


if __name__ == '__main__':
    main()
