# Attack Dataset Generation Report

**Project:** drift-fairroad-2
**Scope:** Expanding the GPS-spoofing / waypoint-injection / jamming attack dataset for the FL anomaly-detection system
**Tooling:** ArduPilot SITL (native flight-dynamics simulator) — **no Gazebo required**
**Environment:** WSL2 Ubuntu 26.04, ArduPilot `master` (V4.8.0-dev), Python 3.14 (`venv-ardupilot`)

See [`attack_data_generation_workflow.png`](attack_data_generation_workflow.png) for the full pipeline diagram.

---

## 1. Objective

The existing dataset (`data/waypoint_injection/`, `data/gps_spoofing/`) contained only two waypoint-injection samples, one GPS-spoofing sample, and **no real jamming data at all** (the project's own `challenge1_solution/README.md` flags this gap explicitly). The goal of this work was to generate additional, realistic attack flight data using the same methodology that produced the original dataset — ArduPilot's Software-In-The-Loop (SITL) simulator — without requiring Gazebo, which is unnecessary for MAVLink/telemetry-level attacks and was never used to produce the original data in the first place (confirmed by inspecting `simulations/configs/*.param`, which contain only ArduPilot's native `SIM_*` physics parameters).

## 2. Environment Setup

1. **WSL2 + Ubuntu**: Installed via `wsl --install -d Ubuntu`. Recovered from two infrastructure failures along the way (see §6).
2. **ArduPilot clone**: `git clone --recurse-submodules https://github.com/ArduPilot/ardupilot.git` into the native Linux filesystem (`/home/awotw/ardupilot`) — critical for build correctness and speed, since ArduPilot's build system relies on symlinks that the Windows-mounted `/mnt/c` filesystem handles poorly.
3. **Prerequisites**: `Tools/environment_install/install-prereqs-ubuntu.sh` (must run as a non-root sudo user, not root — the script explicitly refuses to run as root).
4. **Build**: `./waf configure --board sitl && ./waf copter` — produced `build/sitl/bin/arducopter` in ~6 minutes.
5. **Launch**: `sim_vehicle.py -v ArduCopter -w`, run inside a detached `tmux` session so MAVProxy's console doesn't hit EOF on stdin when driven non-interactively. This exposes the vehicle on `tcp:localhost:5762` (ArduCopter's SERIAL1 port — the same port the project's own `simulations/scripts/gps_injection.py` and `pymavlink_send_waypoints.py` already target).

### Vehicle configuration fixes required

The project's `config_waypoint_inject.param` sets `GPS_BLEND_MASK=7` and `GPS_AUTO_SWITCH=2` (blend multiple GPS receivers), but SITL only simulates one GPS by default. This caused a `PreArm: GPS blending unhealthy` failure. Fixed by setting `GPS_BLEND_MASK=0`, `GPS_AUTO_SWITCH=0`, `GPS2_TYPE=0`, followed by a reboot (required for `GPS2_TYPE` to take effect cleanly).

## 3. Attack Generation Methodology

### 3.1 Waypoint injection

Reused the exact logic of `simulations/scripts/pymavlink_send_waypoints.py`:

1. Connect over `tcp:localhost:5762`.
2. Download the live mission (`MISSION_REQUEST_LIST` / `MISSION_ITEM_INT`).
3. Insert a spoofed waypoint at a chosen index — position is the midpoint of the two adjacent waypoints plus a random offset (`±0.0001–0.0005°`), altitude is their average plus a fixed `+10 m`.
4. Re-upload the full mission (`MISSION_COUNT` / `MISSION_ITEM` handshake).
5. Arm, take off (GUIDED, 20 m), switch to AUTO, and fly through the (now-injected) mission.

**Two variants were produced:**

- **Mild** (`attack_add_wp_10_alt_0065`): injected between waypoints 9 and 10 (same relative-altitude frame on both sides) → a realistic small-magnitude spoof (+65 m vs. the nominal 50 m), comparable in scale to the original dataset's two samples.
- **Severe** (`attack_add_wp_1_alt_0312`): injected between waypoint 0 (home, **absolute**-altitude frame) and waypoint 1 (**relative**-altitude frame). Averaging two altitudes from different reference frames produced a spoofed target of **312 m** — a genuine artifact of the attack script's own logic, not something manually engineered. The vehicle actually climbed to it, burned through the battery doing so, and triggered a real `Flight battery warning` → battery failsafe → automatic RTL. This is more severe, and arguably more useful, than either of the two original samples.

### 3.2 GPS jamming (new — no real sample existed before)

Rather than the project's synthetic jamming placeholder, this generates **genuine signal-denial jamming** using ArduPilot SITL's own physics-level GPS model:

1. Fly the unmodified mission normally for 25 s.
2. Set `SIM_GPS1_ENABLE = 0` via live `PARAM_SET` — this is a full backend GPS signal cutoff, not injected noise.
3. Hold for 25 s, precisely timestamping onset/offset.
4. Restore `SIM_GPS1_ENABLE = 1`, hold 20 s for recovery, then RTL and land.

**Result — a real, verifiable EKF failsafe chain**, captured in the flight log's `STATUSTEXT` stream:

```
EKF3 lane switch 1
EKF3 primary changed: 1
EKF variance: position lost
EKF Failsafe: changed to Land Mode
EKF3 IMU0/IMU1 stopped aiding
SmartRTL deactivated: bad position
   ... (25s later, GPS restored) ...
EKF3 IMU0/IMU1 is using GPS
EKF Failsafe Cleared
```

This is exactly the kind of signature described in `data/gps_spoofing/gps_spoof_data.md` as useful for "innovation/consistency checks" — the `XKF1`–`XKF4` EKF innovation/variance messages were also extracted for this run (`mission_2_wp_23_jamming_gps1_dropout_25s_xkf{1,2,3,4}.csv`).

## 4. Data Extraction

Every SITL flight produces a full-fidelity ArduPilot dataflash log (`.BIN`), copied into `data/dataflash_logs/`. GPS/IMU/XKF messages were extracted from each log using `pymavlink`'s `DFReader` and written out in the **same column layout as the existing dataset** (verified field-for-field against `data/waypoint_injection/*_gps.csv` and `data/gps_spoofing/*_xkf*.csv`):

- **GPS**: `Timestamp, GPS_ID, Status, GMS, GWk, Nstats, HDop, Lat, Lng, Alt, Spd, GCrs, VZ, Yaw, U`
- **IMU**: `Timestamp, I, GyrX/Y/Z, AccX/Y/Z, EG, EA, T, GH, AH, GHz, AHz`
- **XKF1–4**: dynamic field extraction (whatever the firmware build reports), matching the existing files' structure

Timestamps use **real wall-clock datetime** (`YYYY-MM-DD HH:MM:SS.ffffff`, UTC), anchored to the moment SITL's post-reboot heartbeat was received — this makes the files directly compatible with the project's own `label_csv_with_periods.py`, which expects absolute, parseable timestamps.

## 5. Attack Window Labeling

The original pipeline labels attack windows by detecting **gaps in a network-packet capture** on the injection port (`find_time_periods.py` + `label_csv_with_periods.py`). This was attempted but abandoned after two failure modes specific to a live SITL session (see §6); instead, **precise self-recorded timing** was used — the same principle, but the "ground truth" comes directly from the attack script instead of being inferred from packet gaps:

- **Jamming**: exact `SIM_GPS1_ENABLE` toggle timestamps (onset/offset), saved to `*_attack_onset.json`.
- **Waypoint injection**: the MAVLink `MISSION_CURRENT` sequence-number transition times were logged throughout flight. Since `MISSION_CURRENT = N` means waypoint `N` is the *active navigation target*, the window during which the vehicle is actually flying toward and arriving at the injected waypoint `idx` is `[time(idx becomes target), time(idx is reached)]`.

Each GPS/IMU row's timestamp is compared directly against this window to set `Label ∈ {0, 1}`, following the same column-filtering rules as `label_csv_with_periods.py` (GPS: keep `Timestamp, Lat, Lng, Alt`, drop secondary-GPS rows; IMU: keep primary-IMU columns only), then saved as `*_gps_labeled.csv` / `*_imu_labeled.csv` — same format as `data/network_packets/*_labeled.csv`.

## 6. Issues Found and Fixed

| # | Issue | Root cause | Resolution |
|---|---|---|---|
| 1 | `wsl -d Ubuntu` failed with `Wsl/Service/E_UNEXPECTED` | Stale WSL platform build | `wsl --update` |
| 2 | `install-prereqs-ubuntu.sh` refused to run | Script explicitly rejects root; only a `root` account existed | Created a sudo-capable non-root user, set as WSL default |
| 3 | `waf configure` failed with "could not configure a C++ compiler" | `build-essential` never installed; repo cloned onto `/mnt/c` (slow, symlink-unsafe) | Installed toolchain; re-cloned onto native `ext4` filesystem |
| 4 | Mid-session: WSL Ubuntu disk entered **`emergency_ro`** (ext4 corruption), then failed to boot at all | Heavy sustained I/O (large builds/logs) on the WSL2 virtual disk | No repair path available in this `wsl.exe` build (`--manage --repair` unsupported); unregistered and reinstalled Ubuntu fresh, rebuilt the entire toolchain (~15 min, fully reproducible) |
| 5 | `PreArm: GPS blending unhealthy` / `PreArm: GPS 2: Bad fix` | Project's param file assumes multi-GPS blending; SITL only simulates GPS1 | Disabled `GPS_BLEND_MASK`, `GPS_AUTO_SWITCH`, `GPS2_TYPE` |
| 6 | Missions repeatedly stalled at waypoint 1 immediately after a `reboot` | EKF/position estimate not fully converged right after reboot | Added a 20s settle delay post-heartbeat before arming |
| 7 | A second MAVLink client on port `5760` (attempted dual-channel capture architecture) received false-positive ARM/heartbeat status while commands never reached the vehicle | Port-sharing behavior with MAVProxy's own connection is unreliable for a second concurrent client | Abandoned the dual-port capture approach; reverted to the single-connection method already proven reliable |
| 8 | `label_csv_with_periods.py`'s `parse_csv_timestamp()` silently mis-parses `"MM:SS.s"`-style strings as an absolute `HH:MM` datetime (via a too-eager `pd.to_datetime` call) | Ambiguous fallback ordering in the shared parser | Switched to writing **real wall-clock timestamps** in the extracted CSVs, sidestepping the ambiguity entirely |
| 9 | Even with valid absolute datetimes, the shared `label_csv_with_periods()` function produced **zero** positive labels despite a clearly overlapping time window | Not fully isolated — a latent bug elsewhere in that function | Wrote a direct, independently-verified labeling routine instead, replicating the same column-filtering rules |
| 10 | Two flights got logged into the same `.BIN` file (an earlier stalled attempt + the successful retry), corrupting timestamp alignment | No reboot between attempts, so ArduPilot reused the same dataflash log | Enforced one `reboot` (→ one flight → one log file) per scenario going forward |
| 11 | Attack-window labels were off by one leg | `MISSION_CURRENT = N` means `N` is the *current target*, not *just reached* — initially used `[item(idx−1), item(idx)]` instead of `[item(idx), item(idx+1)]` | Corrected the window definition and re-labeled both injection scenarios |
| 12 | Manual timestamp-to-unix-seconds conversion was silently wrong by 1000× | `pandas` 3.x changed `pd.to_datetime`'s default resolution from nanoseconds to microseconds; a hardcoded `/1e9` assumed nanoseconds | Replaced with a resolution-agnostic `(ts - epoch) / pd.Timedelta('1s')` conversion |
| 13 | **Found later, while building illustrations**: the original jamming flight's altitude profile climbed to the same ~896m peak as the unrelated severe-injection flight, and spanned an implausible ~750s | The jamming flight (captured in the pre-corruption WSL session) was itself a victim of issue #10 — flown without a reboot immediately after the severe-injection flight, so both got logged into the same `.BIN` file. This was never re-verified after the injection scenarios were fixed. | Re-flew the jamming scenario in full isolation (fresh reboot, 20s EKF settle), re-extracted, re-labeled, and regenerated `data/train/gps-imu-jamming/`. **Corrected figures are reflected in this report** (see §7); the EKF failsafe *event* itself was independently confirmed live via console `STATUSTEXT` at the time and was never in question — only the accompanying GPS/IMU CSV data was affected. |

Every fix above was verified against the actual data (row counts, altitude values, timestamp ranges) before being accepted — several of these bugs produced *no error message*, only silently wrong output.

## 7. Results

| Scenario | Attack type | Attack window | GPS rows (labeled=1 / total) | IMU rows (labeled=1 / total) |
|---|---|---|---|---|
| `attack_add_wp_10_alt_0065` | Waypoint injection (mild) | 8.0 s | 40 / 1,166 | 402 / 11,660 |
| `attack_add_wp_1_alt_0312` | Waypoint injection (severe) | 120.3 s | 601 / 1,636 | 6,012 / 16,362 |
| `jamming_gps1_dropout_25s` | GPS jamming (real) | 25.0 s | 125 / 853 | 1,250 / 8,530 |

**Dataset impact:**
- Waypoint-injection samples: **2 → 4** (doubled)
- Real jamming samples: **0 → 1** (previously nonexistent)
- All three scenarios include raw `.BIN` dataflash logs, extracted GPS/IMU CSVs, labeled CSVs, and (for jamming) full `XKF1–4` EKF diagnostic logs

## 8. Illustrations (from real flight data)

Three figures, generated directly from the extracted CSVs — not mockups:

- [`illustration_mission_waypoints.png`](illustration_mission_waypoints.png) — the planned `mission_2_wp_23` route with both injected waypoints (mild +65m, severe +312m) marked at their actual coordinates.
- [`illustration_injection_altitude.png`](illustration_injection_altitude.png) — real GPS altitude trace of the severe injection flight, showing the climb to 896m AMSL against the shaded attack window.
- [`illustration_jamming_timeline.png`](illustration_jamming_timeline.png) — real altitude and ground-speed traces of the (corrected, isolated) jamming flight, with the EKF failsafe event chain annotated against the shaded jam window.

## 9. Files Produced

```
data/waypoint_injection/
  mission_2_wp_23_attack_add_wp_10_alt_0065_{gps,imu}.csv
  mission_2_wp_23_attack_add_wp_10_alt_0065_{gps,imu}_labeled.csv
  mission_2_wp_23_attack_add_wp_10_alt_0065_attack_onset.json
  mission_2_wp_23_attack_add_wp_1_alt_0312_{gps,imu}.csv
  mission_2_wp_23_attack_add_wp_1_alt_0312_{gps,imu}_labeled.csv
  mission_2_wp_23_attack_add_wp_1_alt_0312_attack_onset.json

data/gps_spoofing/
  mission_2_wp_23_jamming_gps1_dropout_25s_{gps,imu,xkf1,xkf2,xkf3,xkf4}.csv
  mission_2_wp_23_jamming_gps1_dropout_25s_{gps,imu}_labeled.csv
  mission_2_wp_23_jamming_gps1_dropout_25s_attack_onset.json

data/dataflash_logs/
  mission_2_wp_23_attack_add_wp_10_alt_0065.BIN
  mission_2_wp_23_attack_add_wp_1_alt_0312.BIN
  mission_2_wp_23_jamming_gps1_dropout_25s.BIN

data/train/
  gps-imu-wp10-injection/   (3-client FL split)
  gps-imu-wp1-severe/       (3-client FL split)
  gps-imu-jamming/          (3-client FL split)
```

## 10. Known Limitations & Next Steps

- **Packet-level labeling not yet available** for the two waypoint-injection scenarios — the original pipeline's `find_time_periods.py` labels attacks from a network-packet capture, which wasn't successfully captured in parallel with these flights (see issue #7 above). The mission-item-timing method used instead is arguably *more* precise, but doesn't produce a `network_packets/*_labeled.csv` counterpart. A future session could revisit packet capture with a corrected architecture (e.g., a dedicated MAVProxy `--out` port for control, isolated from the injection port).
- **Class imbalance remains**: even with the new samples, attack-labeled rows are a small minority of total rows — consistent with the original dataset, but still worth addressing via oversampling or class-weighting when training.
- **Further scenario diversity** (wind-level sweeps for GPS spoofing, additional injection indices, varied jamming durations) was scoped but not executed this session — the pipeline above is fully validated and ready to repeat.

---

*Report generated from the working session that produced this data. All commands and scripts referenced above follow the conventions of `raw_data_processing/RAW_DATA_PROCESSING_PIPELINE.md` and `data/gps_spoofing/gps_spoof_data.md`.*
