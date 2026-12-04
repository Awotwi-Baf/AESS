"""
Flies the SAME scripted RC-stick timeline used by manual_control_simulator.py
(default_clean_timeline()) through a REAL ArduPilot SITL instance via
RC_CHANNELS_OVERRIDE, in ALT_HOLD mode (manual roll/pitch/yaw, barometer-
assisted throttle -- the mode a real manual RC pilot most commonly flies in,
not a full autopilot mission). This produces a genuine dataflash .BIN log
with real GPS/IMU/RCIN data to validate manual_control_consistency_detector.py
against, instead of only the synthetic fallback.

Requires a running SITL instance at tcp:127.0.0.1:5760 (see README notes
from this session: built via `waf configure --board sitl && waf copter`,
launched with `sim_vehicle.py -v ArduCopter -N -w --no-mavproxy -l <home>`).
"""
import time
import sys

from pymavlink import mavutil

CONNECTION = "tcp:127.0.0.1:5760"
TAKEOFF_ALT_M = 10.0
HOVER_PWM = 1500

# identical to manual_control_simulator.py's default_clean_timeline(), so
# the real-SITL flight and the synthetic flight are directly comparable
STICK_TIMELINE = [
    (5.0, HOVER_PWM, HOVER_PWM, HOVER_PWM, HOVER_PWM),
    (10.0, HOVER_PWM, 1800, HOVER_PWM, HOVER_PWM),
    (6.0, HOVER_PWM, HOVER_PWM, HOVER_PWM, 1700),
    (10.0, 1800, 1800, HOVER_PWM, HOVER_PWM),
    (8.0, HOVER_PWM, HOVER_PWM, 1750, HOVER_PWM),
    (12.0, HOVER_PWM, HOVER_PWM, HOVER_PWM, HOVER_PWM),
    (8.0, HOVER_PWM, HOVER_PWM, 1250, HOVER_PWM),
    (10.0, HOVER_PWM, 1200, HOVER_PWM, HOVER_PWM),
    (6.0, HOVER_PWM, HOVER_PWM, HOVER_PWM, 1300),
    (15.0, HOVER_PWM, HOVER_PWM, HOVER_PWM, HOVER_PWM),
]


def send_override(m, c1, c2, c3, c4):
    m.mav.rc_channels_override_send(
        m.target_system, m.target_component,
        c1, c2, c3, c4, 0, 0, 0, 0,
    )


def main():
    print(f"Connecting to {CONNECTION} ...")
    m = mavutil.mavlink_connection(CONNECTION)
    m.wait_heartbeat(timeout=15)
    print("Connected. Setting mode GUIDED, arming...")

    m.mav.set_mode_send(
        m.target_system, mavutil.mavlink.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED,
        m.mode_mapping()["GUIDED"])
    time.sleep(1)

    m.mav.command_long_send(
        m.target_system, m.target_component,
        mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM, 0, 1, 0, 0, 0, 0, 0, 0)
    ack = m.recv_match(type="COMMAND_ACK", blocking=True, timeout=10)
    print("Arm ack:", ack)

    print(f"Taking off to {TAKEOFF_ALT_M}m...")
    m.mav.command_long_send(
        m.target_system, m.target_component,
        mavutil.mavlink.MAV_CMD_NAV_TAKEOFF, 0, 0, 0, 0, 0, 0, 0, TAKEOFF_ALT_M)
    ack = m.recv_match(type="COMMAND_ACK", blocking=True, timeout=10)
    print("Takeoff ack:", ack)

    t0 = time.time()
    while time.time() - t0 < 25:
        msg = m.recv_match(type="GLOBAL_POSITION_INT", blocking=True, timeout=2)
        if msg is None:
            continue
        alt_m = msg.relative_alt / 1000.0
        print(f"  climbing... relative_alt={alt_m:.1f}m")
        if alt_m >= TAKEOFF_ALT_M * 0.9:
            break

    print("Switching to ALT_HOLD for manual stick control...")
    m.mav.set_mode_send(
        m.target_system, mavutil.mavlink.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED,
        m.mode_mapping()["ALT_HOLD"])
    time.sleep(1)

    print("Flying scripted RC-stick timeline...")
    for duration_s, c1, c2, c3, c4 in STICK_TIMELINE:
        print(f"  [{duration_s:.0f}s] C1={c1} C2={c2} C3={c3} C4={c4}")
        t_phase = time.time()
        while time.time() - t_phase < duration_s:
            send_override(m, c1, c2, c3, c4)
            time.sleep(0.1)

    print("Sequence complete. Landing...")
    send_override(m, HOVER_PWM, HOVER_PWM, HOVER_PWM, HOVER_PWM)
    m.mav.set_mode_send(
        m.target_system, mavutil.mavlink.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED,
        m.mode_mapping()["LAND"])

    t0 = time.time()
    while time.time() - t0 < 60:
        hb = m.recv_match(type="HEARTBEAT", blocking=True, timeout=3)
        if hb is None:
            continue
        armed = bool(hb.base_mode & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED)
        if not armed:
            print("Disarmed -- landed.")
            break
    else:
        print("WARNING: did not confirm disarm within timeout.")

    print("Clearing RC overrides...")
    send_override(m, 0, 0, 0, 0)
    print("Done.")


if __name__ == "__main__":
    sys.exit(main())
