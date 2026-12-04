# Defender Console

Scenario launcher for this Mac (the one flying SITL). Pick a mission and a
scenario button; it uploads that mission, flies it, fires the matching
attack payload partway through, and pops up both QGroundControl (visual
flight) and a separate Terminal window (live detector output).

## Setup

```bash
cd defender_dashboard
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

SITL must already be running (`sim_vehicle.py -v ArduCopter -w`, as set up
earlier in this project) with ports 5762 and 5763 free.

## Running

```bash
python3 server.py
```

Open `http://localhost:5051`.

## The five buttons

- **Normal Flight** — clean mission, no attack. Confirms zero false alarms.
- **Jamming Detector** — disables `SIM_GPS1_ENABLE` ~25s into the flight for
  20s, then restores it.
- **Spoofing Detector** — injects a fabricated, drifting `GPS_INPUT` fix
  over the same window.
- **Network Attack Detector** — floods unsolicited `MISSION_COUNT` /
  `MISSION_ITEM_INT` packets over the same window.
- **Fusion of All** — all three attacks, concurrently, over the same window.

The mission dropdown lists every `.waypoints` file in `../simulations/missions/`.

## How it's wired

- `fly_mission.py` — one script for every scenario: connects once to SERIAL1
  (`tcp:localhost:5762`), uploads the chosen mission, flies it, and (unless
  scenario is `normal`) runs the attack payload(s) as background threads on
  that same connection, starting ~25s into the flight. The flight logic
  itself never branches on which attack is active — it only flies.
- `detector_cli.py` — opened in its own Terminal window on every run,
  connects to SERIAL2 (`tcp:localhost:5763`, kept free of flight traffic for
  exactly this) and prints all three detectors' live verdicts plus a
  combined fusion line, regardless of which button triggered it.
- `server.py` — the only thing the Flask page does is orchestrate: bring up
  QGroundControl, open the detector terminal, launch `fly_mission.py`, track
  whether something's already running, and show a log of what it did.

## What's real vs. a live proxy

- **Jamming** — the real calibrated logic from
  `challenge1_solution/jamming_detector.py` (window=50, overlap=25,
  threshold=0.12), scoring a live rolling buffer.
- **Spoofing** and **Network** — live heuristics tuned to react to the
  specific payloads `fly_mission.py` sends (unexpected `GPS_INPUT` /
  position jumps for spoofing, mission-packet bursts for network injection).
  They are **not** the full offline ML models (`gps_sensor_validator.py`,
  `network_detector.py`), which score finished dataflash/packet-capture
  exports after a flight, not a live stream.
