#!/usr/bin/env python3
"""Fly the clean mission and inject a real GPS jamming event (full signal
denial via SIM_GPS1_ENABLE) partway through, recording the jam window."""
import sys
import time
import json
from pymavlink import mavutil

JAM_DURATION_S = float(sys.argv[1]) if len(sys.argv) > 1 else 25.0
TIMELINE_OUT = sys.argv[2] if len(sys.argv) > 2 else '/home/awotw/jam_timeline.json'

def wait_ack(mav, cmd, timeout=10):
    t0 = time.time()
    while time.time() - t0 < timeout:
        ack = mav.recv_match(type='COMMAND_ACK', blocking=True, timeout=timeout)
        if ack and ack.command == cmd:
            return ack
    return None

def set_param(mav, name, value):
    mav.mav.param_set_send(
        mav.target_system, mav.target_component,
        name.encode('utf-8'), float(value),
        mavutil.mavlink.MAV_PARAM_TYPE_REAL32
    )

def main():
    print("[+] Connecting to tcp:localhost:5762 ...")
    mav = mavutil.mavlink_connection('tcp:localhost:5762', source_system=255)
    mav.wait_heartbeat(timeout=60)
    print(f"[+] Heartbeat received (system {mav.target_system})")
    print("[+] Settling 20s for EKF to fully converge post-reboot...")
    time.sleep(20)

    mav.mav.request_data_stream_send(
        mav.target_system, mav.target_component,
        mavutil.mavlink.MAV_DATA_STREAM_ALL, 4, 1
    )

    print("[+] Mode GUIDED...")
    mav.set_mode_apm('GUIDED')
    time.sleep(2)

    print("[+] Arming...")
    mav.mav.command_long_send(
        mav.target_system, mav.target_component,
        mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM, 0, 1, 0, 0, 0, 0, 0, 0
    )
    wait_ack(mav, mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM)
    t0 = time.time()
    armed = False
    while time.time() - t0 < 15:
        hb = mav.recv_match(type='HEARTBEAT', blocking=True, timeout=5)
        if hb and (hb.base_mode & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED):
            armed = True
            break
    if not armed:
        print("[!] Failed to arm")
        sys.exit(1)
    print("[+] ARMED")

    print("[+] Takeoff to 20m...")
    mav.mav.command_long_send(
        mav.target_system, mav.target_component,
        mavutil.mavlink.MAV_CMD_NAV_TAKEOFF, 0, 0, 0, 0, 0, 0, 0, 20
    )
    wait_ack(mav, mavutil.mavlink.MAV_CMD_NAV_TAKEOFF)
    t0 = time.time()
    while time.time() - t0 < 40:
        pos = mav.recv_match(type='GLOBAL_POSITION_INT', blocking=True, timeout=5)
        if pos and pos.relative_alt / 1000.0 >= 15:
            print(f"[+] Reached takeoff altitude {pos.relative_alt/1000.0:.1f}m")
            break

    print("[+] Setting mission current to item 1...")
    mav.mav.command_long_send(
        mav.target_system, mav.target_component,
        mavutil.mavlink.MAV_CMD_DO_SET_MISSION_CURRENT, 0, 1, 0, 0, 0, 0, 0, 0
    )
    time.sleep(1)

    print("[+] Mode AUTO -- flying mission...")
    mav.set_mode_apm('AUTO')

    flight_start = time.time()
    last_seq = -1
    jam_triggered = False
    jam_start_wall = None
    jam_end_wall = None
    timeline = {"flight_start_unix": flight_start}

    t0 = time.time()
    while time.time() - t0 < 300:
        msg = mav.recv_match(type=['MISSION_CURRENT', 'STATUSTEXT'], blocking=True, timeout=5)
        now = time.time()

        if not jam_triggered and (now - flight_start) >= 25:
            print(f"[!] Triggering GPS1 JAMMING (full signal denial) at t={now-flight_start:.1f}s")
            set_param(mav, 'SIM_GPS1_ENABLE', 0)
            jam_triggered = True
            jam_start_wall = now
            timeline['jam_start_unix'] = jam_start_wall
            timeline['jam_start_elapsed_s'] = now - flight_start

        if jam_triggered and jam_end_wall is None and (now - jam_start_wall) >= JAM_DURATION_S:
            print(f"[!] Restoring GPS1 at t={now-flight_start:.1f}s (jammed for {now-jam_start_wall:.1f}s)")
            set_param(mav, 'SIM_GPS1_ENABLE', 1)
            jam_end_wall = now
            timeline['jam_end_unix'] = jam_end_wall
            timeline['jam_end_elapsed_s'] = now - flight_start

        if msg is None:
            continue
        if msg.get_type() == 'MISSION_CURRENT':
            if msg.seq != last_seq:
                print(f"[+] Mission item: {msg.seq} (t={now-flight_start:.1f}s)")
                last_seq = msg.seq
        elif msg.get_type() == 'STATUSTEXT':
            print(f"[STATUSTEXT] {msg.text}")

        if jam_end_wall is not None and (now - jam_end_wall) >= 20:
            print("[+] Post-jam recovery window elapsed, ending flight")
            break

    print("[+] Commanding RTL...")
    mav.set_mode_apm('RTL')
    t0 = time.time()
    landed = False
    while time.time() - t0 < 90:
        hb = mav.recv_match(type='HEARTBEAT', blocking=True, timeout=5)
        if hb and not (hb.base_mode & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED):
            landed = True
            break
    print("[+] Landed and disarmed" if landed else "[!] Did not confirm disarm within timeout")

    with open(TIMELINE_OUT, 'w') as f:
        json.dump(timeline, f, indent=2)
    print(f"[+] Timeline saved: {timeline}")
    print("\n=== JAMMING MISSION FLIGHT COMPLETE ===")

if __name__ == '__main__':
    main()
