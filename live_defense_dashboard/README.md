# Live Defense Console

Run this on the Mac flying SITL, alongside (not instead of) `defender_dashboard`.

`defender_dashboard` demos a *known* scenario: you pick "Jamming" and a script
disables GPS partway through the flight on a timer. This dashboard is the
opposite case: the mission has **no built-in attack at all**. The only thing
that can touch the vehicle is a real attacker on another machine, running
`../secondary_attacker`'s dashboard over the network. The detector terminal
this opens is the same attack-agnostic fusion detector `defender_dashboard`
uses -- it scores jamming, spoofing, and network injection independently and
fuses them live, with no idea in advance which one (if any) is coming. It
just reports whichever real attack actually shows up.

## One-time setup (per SITL session)

In the MAVProxy console (`screen -r sitl_jam`), run:

```
output add udpin:0.0.0.0:14560
```

This opens a UDP link SITL will accept a remote MAVLink peer on. The
dashboard's own header shows your current LAN IP and this port -- give that
to whoever is running the attacker dashboard. Re-run this command if SITL is
ever restarted; it doesn't persist across restarts.

## Running it

```bash
cd live_defense_dashboard
python3 -m venv venv && source venv/bin/activate   # first time only
pip install -r requirements.txt                     # first time only
python3 server.py
```

Open `http://127.0.0.1:5052`.

1. Pick a mission, click **Launch Clean Mission**.
2. QGroundControl comes to the front; a "Live Attack Detector" terminal
   opens and starts scoring GPS health, spoofing signals, and mission-packet
   injection in real time.
3. On the attacker machine, point `secondary_attacker` at this Mac's LAN IP
   and port 14560, connect, and start whichever attack(s) you want.
4. Watch the detector terminal -- it'll name the attack(s) it sees as they
   happen, the same way it does in `defender_dashboard`'s scripted demos,
   except this time nothing scripted it.

**Stop** ends the flight the same way it does in `defender_dashboard`
(SIGTERM, handled gracefully -- the vehicle disarms and any stuck
`SIM_GPS1_ENABLE` the attacker left behind doesn't carry over to the next
run, since the next launch resets it).

## Why a separate dashboard instead of a button on the existing one

`defender_dashboard`'s scenario buttons each *launch* a specific attack
thread inside the flight script itself. Mixing that with "also accept
whatever a stranger sends over the network" on the same button would make it
ambiguous whether a detection came from the scripted payload or the real
one. Keeping this as its own dashboard keeps the demo honest: nothing here
is scripted except the flight path.
