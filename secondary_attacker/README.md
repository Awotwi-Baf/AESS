# Secondary Attacker Console

Copy this whole folder to the second computer and run it there. It gives you
a web dashboard with Start/Stop buttons for three attacks against the drone
flying on the main (victim) machine's ArduPilot SITL instance. All three can
run at the same time.

## One-time setup on the VICTIM machine (the Mac running SITL)

SITL's own serial ports (5760/5762/5763) only accept one client each, and
they're already in use (MAVProxy, flight scripts, the live jamming monitor).
So the attacker connects through a new MAVProxy output link instead. On the
victim Mac, in the MAVProxy console (the `screen -r sitl_jam` session), run:

```
output add udpin:0.0.0.0:14560
```

This opens UDP port 14560 on the Mac, listening for a MAVLink peer from
anywhere on the LAN. Find the Mac's LAN IP with `ifconfig | grep inet` (look
for something like `10.253.63.138`) — that's the "target IP" you'll enter in
this dashboard. Also confirm the Mac's firewall allows inbound UDP on 14560
(System Settings → Network → Firewall).

## Setup on the ATTACKER machine

```bash
cd secondary_attacker
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python3 server.py
```

Open `http://localhost:5050` in a browser on the attacker machine.

## Using it

1. Enter the victim Mac's LAN IP and port `14560`, click **Connect**.
2. Press **Start** on Jamming, GPS Spoofing, and/or Network Injection — any
   combination, any order, all run concurrently in their own threads over
   the same connection.
3. Press **Stop** to end an attack (Jamming restores `SIM_GPS1_ENABLE=1`
   automatically on stop/crash).
4. Watch the detectors react on the victim side's own dashboard
   (`../defender_dashboard`) or terminal.

## What each attack actually does

- **Jamming** — repeatedly sends `PARAM_SET SIM_GPS1_ENABLE=0`. This is a
  simulator-level GPS kill switch, reachable because MAVLink here has no
  authentication. It models an attacker with command-channel access, not a
  literal RF jammer at the antenna.
- **GPS Spoofing** — sends fabricated `GPS_INPUT` messages with a fix that
  drifts away from the real position at a fixed rate. Real fake-data
  insertion, not a denial attack.
- **Network Injection** — floods unsolicited `MISSION_COUNT` /
  `MISSION_ITEM_INT` packets with no legitimate mission upload in progress —
  the exact packet pattern the project's network-side detector watches for.
