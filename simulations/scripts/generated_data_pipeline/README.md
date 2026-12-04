# Generated Attack Data Pipeline Scripts

Scripts used to generate the additional attack scenarios in `data/waypoint_injection/`
and `data/gps_spoofing/` beyond the original dataset (see
`simulations/ATTACK_DATA_GENERATION_REPORT.md` for full methodology).

All require ArduPilot SITL running (`sim_vehicle.py -v ArduCopter -w`, no Gazebo)
with `mission_2_wp_23.waypoints` loaded, connected on `tcp:localhost:5762`.
Pair with `raw_data_processing/bin_to_csv_v2.py` to extract GPS/IMU CSVs from
the resulting dataflash log, then `label_injection_v2.py` or `label_jamming_v3.py`
to add the attack-window `Label` column.

| Script | Status | Usage |
|---|---|---|
| `fly_injection_timed.py` | **Proven reliable** — used for every injection scenario in the dataset | `python fly_injection_timed.py <idx> <alt_offset> <latlon_offset> <timeline_out.json>` |
| `fly_jamming_mission.py` | **Proven reliable** — used for every jamming scenario in the dataset | `python fly_jamming_mission.py <jam_duration_s> <timeline_out.json>` |
| `fly_gps_spoofing.py` | **Unreliable — do not depend on this yet** | Attempted GPS spoofing via a blended external GPS2 (`gps_id=1`, matching `config_gps_injection.param` + the project's own `gps_injection.py`). Produced 4 different failure modes across 4 attempts on this ArduPilot build (V4.8.0-dev): two outright SITL process crashes, a spurious "Baro: GPS alt error" PreArm failure, and a "GPS positions differ"/"GPS blending unhealthy" PreArm failure — inconsistent between runs, suggesting a real race condition in ArduPilot's GPS2-as-external-MAV-blended-source handling in this build, not a parameter mistake. Kept here as a documented starting point, not a working script. |

**Before reusing `fly_gps_spoofing.py`**: try pinning to a stable ArduPilot release
tag instead of `master`/dev, and/or file the reproduction against ArduPilot
upstream — this looks like a genuine firmware-side issue, not something fixable
by adjusting this script further.

## Timestamp correction (required after `bin_to_csv_v2.py`)

ArduPilot only starts dataflash logging at arming, so `bin_to_csv_v2.py`'s assumption
that the first log message sits at the anchor time is wrong (jamming CSVs came out ~12 s
late, injection CSVs ~22 s early). Run, from the project root:

```
python raw_data_processing/fix_sitl_timestamps.py data
```

It shifts the `Timestamp` column of every scenario's `*_gps.csv` / `*_imu.csv`, records
the shift in the onset JSON (`timestamp_shift_s`; re-running is a no-op), and re-runs
`label_jamming_v3.py` / `label_injection_v2.py`. Jamming shifts are exact (measured from
the GPS no-fix marker); injection shifts use the GPS-clock calibration and carry about
+/-0.4 s uncertainty.

For injection **packet** captures, `pcap_to_labeled_csv.py` labels the flight leg, not the
attack traffic. Run `raw_data_processing/relabel_injection_packets.py <packets_labeled.csv>
<attack_onset.json>` to label the mission-upload burst instead (matches the original data).
