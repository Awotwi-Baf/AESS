#!/usr/bin/env python3
"""Live detector terminal. Opened automatically by server.py in its own
Terminal window for every scenario run; connects on SERIAL2 (tcp:localhost:5763,
kept free of flight scripts for exactly this) and prints all three detectors'
live verdicts plus a combined fusion line, regardless of which scenario
triggered it -- the point is to see everything the sensors show, not just the
one attack type the button name suggests.

Math is identical to challenge1_solution/jamming_detector.py's calibrated
windowed-degraded-fraction check for jamming. Spoofing/network are live
heuristics (see README) tuned to the payloads fly_mission.py's attack threads
actually send -- not the full offline ML models, which score finished
post-flight exports.
"""
import sys
import time
import math
from collections import deque

from pymavlink import mavutil

LABEL = sys.argv[1] if len(sys.argv) > 1 else 'normal'

WINDOW_SIZE = 50
OVERLAP = 25
STRIDE = WINDOW_SIZE - OVERLAP
JAM_THRESHOLD = 0.12
POS_JUMP_THRESHOLD_M = 50.0
NETWORK_BURST_WINDOW_S = 5.0
NETWORK_BURST_COUNT = 3


def haversine_m(lat1, lon1, lat2, lon2):
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlambda / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def main():
    print(f'[Detector: {LABEL}] Connecting to tcp:localhost:5763 ...')
    mav = mavutil.mavlink_connection('tcp:localhost:5763', source_system=252)
    mav.wait_heartbeat(timeout=60)
    print(f'[Detector: {LABEL}] Heartbeat received (system {mav.target_system})')

    for msg_id, hz in ((24, 5), (33, 5)):  # GPS_RAW_INT, GLOBAL_POSITION_INT
        mav.mav.command_long_send(mav.target_system, mav.target_component,
                                   mavutil.mavlink.MAV_CMD_SET_MESSAGE_INTERVAL, 0,
                                   msg_id, int(1e6 / hz), 0, 0, 0, 0, 0)

    print(f'[Detector: {LABEL}] Live-scoring jamming (window={WINDOW_SIZE}, threshold={JAM_THRESHOLD}), '
          f'spoofing and network heuristics active.\n')

    jam_buf = deque(maxlen=WINDOW_SIZE)
    since_last_score = 0
    jam_verdict = 'normal'

    last_pos = None
    spoof_verdict = 'normal'
    spoof_until = 0.0

    mission_events = deque()
    net_verdict = 'normal'
    net_until = 0.0
    # Every flight's legitimate mission upload also sends a tight burst of
    # MISSION_ITEM_INT packets (one per waypoint) -- that alone trips the
    # burst-count heuristic below. Only start counting packets as suspicious
    # once the real upload's own MISSION_ACK has been seen, so the one-time
    # setup burst isn't mistaken for the attack's sustained 20s flood.
    upload_acked = False

    was_armed = False
    # fly_mission.py often ferries the vehicle home (arm/takeoff/land/disarm
    # in GUIDED) before the real scenario mission, whenever the last run
    # left it away from the pad. That's a full, legitimate disarm cycle --
    # exiting on the first one we see means we report "flight complete"
    # during the ferry and never see the actual mission or attack. Only the
    # real mission switches to AUTO (custom_mode==3); the ferry never does.
    AUTO_MODE = 3
    seen_auto_this_arm = False

    t0 = time.time()
    while True:
        msg = mav.recv_match(blocking=True, timeout=5)
        now = time.time()
        mtype = msg.get_type() if msg else None
        changed = False

        if mtype == 'HEARTBEAT':
            if msg.get_srcSystem() != mav.target_system:
                continue  # MAVProxy's own GCS heartbeat shares this link and always reports base_mode=0
            armed = bool(msg.base_mode & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED)
            if armed:
                was_armed = True
                if msg.custom_mode == AUTO_MODE:
                    seen_auto_this_arm = True
            elif was_armed:
                if seen_auto_this_arm:
                    print(f'\n[t={now-t0:6.1f}s] vehicle disarmed (landed)')
                    print(f'=== FLIGHT COMPLETE ({LABEL}) ===')
                    return
                print(f'\n[t={now-t0:6.1f}s] vehicle disarmed after a ferry/repositioning hop '
                      f'(never entered AUTO) -- waiting for the real mission...')
                was_armed = False
                seen_auto_this_arm = False

        if mtype == 'GPS_RAW_INT':
            degraded = (msg.fix_type < 3) or (msg.satellites_visible == 0) or (msg.eph == 65535)
            jam_buf.append(degraded)
            since_last_score += 1
            if len(jam_buf) == WINDOW_SIZE and since_last_score >= STRIDE:
                since_last_score = 0
                frac = sum(jam_buf) / WINDOW_SIZE
                new_verdict = 'JAMMED' if frac > JAM_THRESHOLD else 'normal'
                changed = new_verdict != jam_verdict
                jam_verdict = new_verdict
                print(f'[t={now-t0:6.1f}s] jamming   degraded_fraction={frac:.3f}  -> {jam_verdict}'
                      f'{" <-- CHANGE" if changed else ""}')

        elif mtype == 'GLOBAL_POSITION_INT':
            lat, lon = msg.lat / 1e7, msg.lon / 1e7
            if last_pos is not None:
                dist = haversine_m(last_pos[0], last_pos[1], lat, lon)
                if dist > POS_JUMP_THRESHOLD_M:
                    changed = spoof_verdict != 'SPOOFED'
                    spoof_verdict = 'SPOOFED'
                    spoof_until = now + 8
                    print(f'[t={now-t0:6.1f}s] spoofing  position jumped {dist:.0f}m  -> SPOOFED'
                          f'{" <-- CHANGE" if changed else ""}')
            last_pos = (lat, lon)

        elif mtype == 'GPS_INPUT':
            changed = spoof_verdict != 'SPOOFED'
            spoof_verdict = 'SPOOFED'
            spoof_until = now + 8
            print(f'[t={now-t0:6.1f}s] spoofing  unexpected GPS_INPUT on link  -> SPOOFED'
                  f'{" <-- CHANGE" if changed else ""}')

        elif mtype == 'MISSION_ACK':
            upload_acked = True

        elif mtype in ('MISSION_COUNT', 'MISSION_ITEM_INT', 'MISSION_ITEM'):
            if not upload_acked:
                continue  # part of the legitimate pre-flight upload, not an attack
            mission_events.append(now)
            while mission_events and now - mission_events[0] > NETWORK_BURST_WINDOW_S:
                mission_events.popleft()
            if len(mission_events) >= NETWORK_BURST_COUNT:
                changed = net_verdict != 'INJECTION'
                net_verdict = 'INJECTION'
                net_until = now + 8
                print(f'[t={now-t0:6.1f}s] network   {len(mission_events)} mission pkts/'
                      f'{NETWORK_BURST_WINDOW_S:.0f}s  -> INJECTION'
                      f'{" <-- CHANGE" if changed else ""}')

        if spoof_verdict != 'normal' and now > spoof_until:
            spoof_verdict = 'normal'
            print(f'[t={now-t0:6.1f}s] spoofing  quiet for 8s  -> normal')
        if net_verdict != 'normal' and now > net_until:
            net_verdict = 'normal'
            mission_events.clear()
            print(f'[t={now-t0:6.1f}s] network   quiet for 8s  -> normal')

        if changed:
            any_attack = jam_verdict == 'JAMMED' or spoof_verdict == 'SPOOFED' or net_verdict == 'INJECTION'
            fused = []
            if jam_verdict == 'JAMMED':
                fused.append('JAMMING')
            if spoof_verdict == 'SPOOFED':
                fused.append('SPOOFING')
            if net_verdict == 'INJECTION':
                fused.append('NETWORK')
            fusion_line = ('ATTACK DETECTED: ' + '+'.join(fused)) if any_attack else 'clear'
            print(f'           >>> FUSION: {fusion_line}\n')


if __name__ == '__main__':
    main()
