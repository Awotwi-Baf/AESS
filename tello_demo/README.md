# Tello Demo — Challenges 1 & 2 on a DJI Tello

Adapts `challenge1_solution/` and `challenge2_solution/` to run on a consumer
DJI Tello instead of the ArduPilot/SITL-generated dataset the rest of this
repo is built around. **Challenge 2 is genuine, unmodified code reuse.
Challenge 1 is a ground-up rewrite** that keeps the original's design
philosophy but targets a completely different sensor suite and protocol —
see [why](#why-challenge-1-had-to-be-rewritten) below.

## Quick start (no hardware required)

```bash
pip install -r requirements.txt
python realtime_demo_tello.py --mock --scenario sensor_spoof
python realtime_demo_tello.py --mock --scenario telemetry_dropout
python realtime_demo_tello.py --mock --scenario normal          # confirms no false alarms
```

Each `--mock` run streams synthetic-but-realistic Tello telemetry (see
`mock_tello_state.py`) through the real detectors and the real mitigation
state machine — no drone, no Wi-Fi, no `djitellopy` needed for this part.

## With a real Tello

```bash
pip install djitellopy opencv-python
# connect this machine's Wi-Fi to the Tello's own access point (TELLO-XXXXXX)
python realtime_demo_tello.py --real
```

`--real` connects over `djitellopy`, calibrates the detectors on ~5s of live
telemetry (keep the drone still/hovering during this), then runs the same
detection → mitigation loop against the real state stream, issuing an actual
`rc 0 0 0 0` (hover) or `land` command when it decides to intervene.

## Flying a waypoint mission

```bash
python waypoint_mission.py --mission missions/square_mission.csv          # dry run, no hardware needed
python waypoint_mission.py --mission missions/square_mission.csv --real   # actually takes off and flies it
```

Two sample missions are included: `square_mission.csv` (a flat 1m square)
and `box_survey_mission.csv` (a box with a climb/descend and yaw changes
between legs). Waypoints are relative moves (`x_cm,y_cm,z_cm,speed_cms,yaw_deg`)
rather than absolute coordinates, since there's no GPS to give them a fixed
frame to be absolute *in* — see the script's docstring for the column format
and `missions/` for the sample files. Write your own mission by adding a CSV
with the same header.

`--max-height-cm` (default 300cm) is checked twice: against the mission
plan before takeoff (adds up each leg's `z_cm` on top of the Tello's own
~80cm takeoff rise), and against the live sensor reading after every leg
in flight — if it's ever exceeded it lands immediately instead of
continuing the mission. Lower it (e.g. `--max-height-cm 100`) when flying
somewhere with a low ceiling, like a lab.

Want an exact altitude *from the floor* instead of a relative climb baked
into the CSV? The Tello's own takeoff doesn't rise to a precise height run
to run, so use `--target-height-cm` instead of a `z_cm` climb row: after
takeoff it reads the live height sensor and climbs/descends by exactly
however much is needed to reach that target, then flies the mission's
waypoints from there. `missions/hover_square_150cm.csv` is a small 50cm
square meant to be flown this way:

```bash
python waypoint_mission.py --mission missions/hover_square_150cm.csv \
    --real --target-height-cm 150 --max-height-cm 180
```

Don't want to hand-edit the CSV just to change the leg distance? Pass
`--square` instead of `--mission` to generate a left/forward/right/back
square on the fly. Give the distance with `--square-distance-cm`, or leave
it off and it'll prompt for it interactively before takeoff:

```bash
python waypoint_mission.py --square --square-distance-cm 75 \
    --real --target-height-cm 150 --max-height-cm 180

# or, to be prompted instead:
python waypoint_mission.py --square --real --target-height-cm 150 --max-height-cm 180
#   Square leg distance in cm [50]: 75
```

## Why Challenge 2 needed no changes

`challenge2_video_detector.py` imports `feature_extractor.py` **directly
from `challenge2_solution/`** — no copy, no reimplementation — and loads
the actual trained weights from `challenge2_solution/checkpoints/lightweight_detector.npz`.
The detector was trained on static VisDrone image pairs; here it's applied
to frames pulled from a live camera instead. That's the entire adaptation,
because the detector was never tied to GPS, MAVLink, or anything else this
airframe lacks — a camera is a camera. Verified against the actual
checkpoint and real project images before writing this:

```
clean        -> predicted_adversarial=False  prob=0.283
adversarial  -> predicted_adversarial=True   prob=0.817
```

## Why Challenge 1 had to be rewritten

| | Original (`challenge1_solution/`) | This platform (Tello) |
|---|---|---|
| Position sensor | GPS (lat/lon/alt, HDOP, sat count) | **None** — no GNSS receiver at all |
| Attitude/velocity | IMU, fed to an FL-trained LSTM | IMU only, exposed via `pitch/roll/yaw/vgx/vgy/vgz/agx/agy/agz` |
| Height | GPS altitude + baro | Barometer (`baro`) + independent ToF rangefinder (`tof`) + firmware-fused `h` |
| Wire protocol | MAVLink (message IDs, structured telemetry) | Plain-text UDP state string + text commands (Tello SDK 2.0) |
| Jamming target | GPS fix quality (sat count / HDOP degrading) | The telemetry link itself (UDP broadcast stopping) |
| Network attack surface | MAVLink message-burst statistics | Command-port sender identity + burst rate |
| Safe fallback on attack | GPS-denied dead-reckoning bridge, RTL | No RTL available (no home fix) → hover, escalating to land |

There is no GPS on this airframe, so "GNSS spoofing/jamming" — Challenge 1's
own named example scenario — cannot exist here in its literal form.
Everything in this folder keeps the *original's actual design principles*
(lightweight, real-time, calibrated on normal-flight statistics only, no
attack labels needed, a hysteresis-gated mitigation state machine) while
targeting the sensors and protocol this platform actually exposes.

## What's in here

| File | Original counterpart | Role |
|---|---|---|
| `tello_state.py` | — | Parses the real Tello SDK 2.0 state string; also the live UDP receiver (port 8890) |
| `mock_tello_state.py` | — | Synthetic telemetry generator (`normal` / `sensor_spoof` / `telemetry_dropout`) for hardware-free testing |
| `state_anomaly_detector.py` | `gps_sensor_validator.py` | Per-feature robust z-score **+** a ToF-vs-fused-height fusion-consistency check (the direct analogue of an EKF innovation check) |
| `telemetry_dropout_detector.py` | `jamming_detector.py` | Flags the state-telemetry link going quiet, calibrated to real background Wi-Fi jitter |
| `command_link_monitor.py` | `network_detector.py` + `message_quarantine_guard.py` | Flags commands from an unauthorized sender IP or an abnormal burst rate on the SDK command port; quarantines offending IPs |
| `mitigation_state_machine.py` | `mitigation_controller.py` + `dead_reckoning.py` | Same NORMAL→MITIGATING→RECOVERING structure and recovery hysteresis; mitigation action is hover, escalating to land (no GPS-denied nav mode or RTL exists to fall back on) |
| `challenge2_video_detector.py` | `challenge2_solution/feature_extractor.py` | **Unmodified reuse** — real trained weights, applied to live video frames |
| `realtime_demo_tello.py` | `realtime_demo.py` | Ties detectors + mitigation together; `--mock` or `--real` |
| `waypoint_mission.py` + `missions/*.csv` | `simulations/missions/*.waypoints` | Flies a sequence of waypoints; since the Tello has no GPS, each row is a *relative* x/y/z/speed/yaw move via `go_xyz_speed()`, not an absolute lat/lon. Dry-run by default, `--real` to actually fly |

## Verified so far

All of the above was actually run, not just written — including one real
bug caught and fixed in the process: the first version of
`state_anomaly_detector.py` used a fixed `1e-6` MAD floor to avoid
divide-by-zero, which produced spurious ~700,000-sigma "anomalies" on the
`normal` scenario the moment an integer-quantized field (Tello reports
`pitch`/`roll`/`yaw` as whole degrees) happened to have zero variance in a
given calibration window. Fixed with per-feature MAD floors reflecting the
Tello's actual reporting resolution; `--mock --scenario normal` now
produces **zero** false alarms across a 30s run.

- `--mock --scenario normal`: 0/300 samples flagged (no false alarms)
- `--mock --scenario sensor_spoof`: flagged within ~2s of onset, via both
  the z-score and the ToF/height fusion check; recovers to `NORMAL` cleanly
  once the attack window ends
- `--mock --scenario telemetry_dropout`: flagged immediately as the
  inter-packet gap grows past the calibrated threshold; escalates
  `hover` → `land` after 5s of sustained loss
- `command_link_monitor.py`: correctly ignores legitimate traffic, flags
  and quarantines a rogue sender IP, flags a command-flood burst
- `challenge2_video_detector.py`: correctly classifies a real clean project
  image and a real adversarial project image using the actual trained
  checkpoint (probabilities above)

## Known limitations

- **Not validated against a real Tello in flight** — `--mock` mode proves
  the detection/mitigation logic; `--real` mode has not been flown, only
  written against the documented SDK 2.0 state-string format and
  `djitellopy`'s API.
- **No trained model for Challenge 1's detectors** — these are calibrated
  statistical detectors (median + k·MAD), not learned models, since there
  is no labeled Tello attack dataset to train against (analogous to how
  the original jamming detector itself needs no attack labels — this
  extends that same approach to the sensor validator and network monitor,
  where the original used a trained LSTM instead).
- **`sensor_spoof` in the mock generator is illustrative, not a captured
  real attack** — it manufactures a ToF/height mismatch to exercise the
  fusion-consistency check; an actual GPS-input-style spoofing tool for
  the Tello's own telemetry path does not exist yet, unlike the ArduPilot
  side of this project where `simulations/scripts/gps_injection.py` is a
  real, working attack script.
