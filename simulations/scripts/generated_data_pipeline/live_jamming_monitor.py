#!/usr/bin/env python3
"""Live adapter for jamming_detector.py's own windowed-degraded-fraction logic
-- reuses its exact window/overlap/threshold convention, but scores a rolling
buffer fed by live GPS_RAW_INT messages instead of a finished CSV.

Not a modification of jamming_detector.py (still the source of truth for the
window/overlap constants and the threshold already calibrated on real wp5
data -- 0.12). This is the live-ingestion adapter that was scoped but never
built: same math, live data.

Field mapping from dataflash (what jamming_detector.py reads) to live MAVLink
GPS_RAW_INT (what this reads):
  Status < 3         -> fix_type < 3          (same 0-6 fix-type convention)
  Nstats == 0         -> satellites_visible == 0
  HDop < 0 (unknown)  -> eph == 65535          (uint16 MAVLink "unknown" sentinel;
                                                 eph can't go negative like HDop does
                                                 in the dataflash export, so this is
                                                 the live equivalent of "unknown fix")

Connects on SERIAL2 (port 5763), deliberately not SERIAL1 (5762) -- ArduPilot's
SITL serial ports are single-client; a second simultaneous connection to the
same port corrupts the MAVLink stream (also documented in
ATTACK_DATA_GENERATION_REPORT.md for the port-5760 dual-channel attempt).
Run this on its own port while the flight script uses 5762.
"""
import sys
import time
from collections import deque
from pymavlink import mavutil

WINDOW_SIZE = 50
OVERLAP = 25
STRIDE = WINDOW_SIZE - OVERLAP
THRESHOLD = 0.12  # from calibrate() run on real wp5 data
RUN_SECONDS = float(sys.argv[1]) if len(sys.argv) > 1 else 150.0

def main():
    print("[Jamming Detector] Connecting to tcp:localhost:5763 ...")
    mav = mavutil.mavlink_connection('tcp:localhost:5763', source_system=254)
    mav.wait_heartbeat(timeout=60)
    print(f"[Jamming Detector] Heartbeat received (system {mav.target_system})")

    mav.mav.command_long_send(
        mav.target_system, mav.target_component,
        mavutil.mavlink.MAV_CMD_SET_MESSAGE_INTERVAL, 0,
        24,       # GPS_RAW_INT
        200000,   # 5 Hz
        0, 0, 0, 0, 0
    )
    print(f"[Jamming Detector] Requested GPS_RAW_INT @5Hz. Live-scoring with threshold={THRESHOLD} "
          f"(window={WINDOW_SIZE}, stride={STRIDE})\n")

    buf = deque(maxlen=WINDOW_SIZE)
    since_last_score = 0
    t0 = time.time()
    last_verdict = None

    while time.time() - t0 < RUN_SECONDS:
        msg = mav.recv_match(type='GPS_RAW_INT', blocking=True, timeout=5)
        if msg is None:
            continue
        degraded = (msg.fix_type < 3) or (msg.satellites_visible == 0) or (msg.eph == 65535)
        buf.append(degraded)
        since_last_score += 1

        if len(buf) == WINDOW_SIZE and since_last_score >= STRIDE:
            since_last_score = 0
            frac = sum(buf) / WINDOW_SIZE
            verdict = "JAMMED" if frac > THRESHOLD else "normal"
            t = time.time() - t0
            marker = " <-- CHANGE" if verdict != last_verdict else ""
            print(f"[t={t:6.1f}s] window degraded_fraction={frac:.3f}  "
                  f"fix_type={msg.fix_type} sats={msg.satellites_visible}  -> {verdict}{marker}")
            last_verdict = verdict

    print("\n[Jamming Detector] Done.")

if __name__ == '__main__':
    main()
