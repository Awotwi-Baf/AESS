#!/usr/bin/env python3
"""Upload the chosen mission, fly it, and (depending on scenario) fire an
attack payload partway through -- all on one MAVLink connection.

Usage: fly_mission.py <mission.waypoints> <scenario> [attack_duration_s] [timeline_out.json]
scenario: normal | jamming | spoofing | network | fusion

Flight skeleton is unchanged from the proven fly_clean_mission.py /
fly_jamming_mission.py scripts (connect 5762, settle, arm, takeoff, AUTO,
track MISSION_CURRENT to the last waypoint, RTL). The attack payloads are
the same ones in secondary_attacker/attacks.py, just running as threads on
this script's own connection instead of a separate one -- same principle as
fly_jamming_mission.py already used for jamming (the flight logic has no
knowledge of which attack, if any, is active; it only flies).
"""
import sys
import time
import json
import math
import signal
import subprocess
import threading
from pymavlink import mavutil, mavwp

MISSION_FILE = sys.argv[1]
SCENARIO = sys.argv[2] if len(sys.argv) > 2 else 'normal'
ATTACK_DURATION_S = float(sys.argv[3]) if len(sys.argv) > 3 else 20.0
TIMELINE_OUT = sys.argv[4] if len(sys.argv) > 4 else 'last_flight_timeline.json'
ATTACK_START_ELAPSED_S = 25.0
QGC_APP = '/Applications/QGroundControl.app'


def resync_qgroundcontrol():
    """QGroundControl's Plan view only re-reads the mission from the vehicle
    on a fresh connection; opening it before the mission is even uploaded
    (what server.py does) leaves it showing nothing, or the previous run's
    mission, until the next full reconnect. Force a real reconnect by
    quitting and relaunching it only now, after upload_mission()'s
    MISSION_ACK already confirmed the new mission is live."""
    try:
        subprocess.run(['osascript', '-e', 'quit app "QGroundControl"'], timeout=5)
    except Exception:
        pass
    time.sleep(1)
    subprocess.run(['open', '-a', QGC_APP])

send_lock = threading.Lock()

# SIGTERM (what both the dashboard's Stop button and a plain `kill` send) is
# fatal by default in Python -- it skips every thread's `finally` block, so
# an in-progress jamming attack never gets to restore SIM_GPS1_ENABLE. Route
# it through this shared event instead so attack threads notice and clean up
# before the process actually exits.
shutdown_event = threading.Event()
signal.signal(signal.SIGTERM, lambda *_: shutdown_event.set())


def recv_heartbeat(mav, timeout=5):
    """HEARTBEAT from the actual vehicle only. tcp:localhost:5762 also
    carries MAVProxy's own GCS heartbeat (srcSystem=255, srcComponent=230,
    always base_mode=0 i.e. 'disarmed') -- recv_match(type='HEARTBEAT')
    with no source filter samples randomly between that and the real
    vehicle, which looks exactly like the vehicle disarming every other
    heartbeat. Confirmed via raw dump: the real vehicle (srcSystem=1)
    stayed armed/AUTO the whole time while this was misread as an instant
    disarm. Every armed-state check in this file must go through this."""
    t0 = time.time()
    while time.time() - t0 < timeout:
        msg = mav.recv_match(type='HEARTBEAT', blocking=True, timeout=timeout)
        if msg is None:
            return None
        if msg.get_srcSystem() == mav.target_system:
            return msg
    return None


def bail_if_shutdown(mav, waited):
    """Call after a shutdown_event.wait(N) -- if it fired, disarm for safety
    and exit immediately instead of continuing through setup/ferry steps
    that don't otherwise check for a Stop request."""
    if not waited:
        return
    print('[!] Shutdown requested, disarming and exiting')
    hb = recv_heartbeat(mav, timeout=3)
    if hb and (hb.base_mode & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED):
        mav.mav.command_long_send(mav.target_system, mav.target_component,
                                   mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM, 0, 0, 0, 0, 0, 0, 0, 0)
    sys.exit(0)


class CombinedEvent:
    """Looks like a threading.Event to callers, but is actually several --
    used so attack threads stop on either a real SIGTERM (shutdown_event)
    or this one attempt being abandoned as an early-flake retry
    (attempt_stop), without the attack functions needing to know which."""

    def __init__(self, *events):
        self.events = events

    def is_set(self):
        return any(e.is_set() for e in self.events)

    def wait(self, timeout):
        t0 = time.time()
        while time.time() - t0 < timeout:
            if self.is_set():
                return True
            time.sleep(0.1)
        return self.is_set()


def wait_ack(mav, cmd, timeout=10):
    t0 = time.time()
    while time.time() - t0 < timeout:
        ack = mav.recv_match(type='COMMAND_ACK', blocking=True, timeout=timeout)
        if ack and ack.command == cmd:
            return ack
    return None


def home_from_mission(path):
    loader = mavwp.MAVWPLoader()
    loader.load(path)
    home = loader.wp(0)
    return home.x, home.y, home.z


def distance_m(lat1, lon1, lat2, lon2):
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlambda / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def ferry_home_if_needed(mav, home_lat, home_lon):
    """A jamming/spoofing/fusion run can force ArduPilot's own EKF failsafe
    to land the vehicle wherever it is, not back at the launch point
    (SmartRTL refuses to run with 'bad position' -- it can't navigate home
    while GPS is down, so it just lands in place; this is realistic,
    documented ArduPilot behavior, see ATTACK_DATA_GENERATION_REPORT.md).
    So before the next run, if GPS is healthy now and we're away from the
    launch point, fly a short ferry hop back so every scenario starts from
    the same pad."""
    pos = mav.recv_match(type='GLOBAL_POSITION_INT', blocking=True, timeout=5)
    if pos is None:
        print('[!] No position fix yet, skipping ferry-home check')
        return False
    dist = distance_m(pos.lat / 1e7, pos.lon / 1e7, home_lat, home_lon)
    if dist < 5:
        return False
    print(f'[+] Vehicle is {dist:.0f}m from the launch point (last run landed away from home) '
          f'-- ferrying back first...')

    mav.mav.command_long_send(mav.target_system, mav.target_component,
                               mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM, 0, 1, 0, 0, 0, 0, 0, 0)
    wait_ack(mav, mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM)
    t0 = time.time()
    armed = False
    while time.time() - t0 < 15 and not shutdown_event.is_set():
        hb = recv_heartbeat(mav, timeout=5)
        if hb and (hb.base_mode & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED):
            armed = True
            break
    if shutdown_event.is_set():
        if armed:
            mav.mav.command_long_send(mav.target_system, mav.target_component,
                                       mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM, 0, 0, 0, 0, 0, 0, 0, 0)
        print('[!] Shutdown requested during ferry arm, exiting')
        sys.exit(0)
    if not armed:
        print('[!] Could not arm for ferry flight, continuing anyway')
        return False

    mav.set_mode_apm('GUIDED')
    bail_if_shutdown(mav, shutdown_event.wait(1))
    mav.mav.command_long_send(mav.target_system, mav.target_component,
                               mavutil.mavlink.MAV_CMD_NAV_TAKEOFF, 0, 0, 0, 0, 0, 0, 0, 10)
    wait_ack(mav, mavutil.mavlink.MAV_CMD_NAV_TAKEOFF)
    t0 = time.time()
    while time.time() - t0 < 30 and not shutdown_event.is_set():
        p = mav.recv_match(type='GLOBAL_POSITION_INT', blocking=True, timeout=5)
        if p and p.relative_alt / 1000.0 >= 7:
            break
    if shutdown_event.is_set():
        mav.mav.command_long_send(mav.target_system, mav.target_component,
                                   mavutil.mavlink.MAV_CMD_NAV_LAND, 0, 0, 0, 0, 0, 0, 0, 0)
        print('[!] Shutdown requested during ferry climb, landing and exiting')
        sys.exit(0)

    # Arming just now reset ArduPilot's internal "home" to this (still
    # off-pad) spot, so RTL would be a no-op -- fly there explicitly instead.
    print('[+] Flying directly to the launch point (GUIDED)...')
    t0 = time.time()
    final_dist = None
    while time.time() - t0 < 60 and not shutdown_event.is_set():
        mav.mav.set_position_target_global_int_send(
            0, mav.target_system, mav.target_component,
            mavutil.mavlink.MAV_FRAME_GLOBAL_RELATIVE_ALT_INT,
            0b0000111111111000,  # position only
            int(home_lat * 1e7), int(home_lon * 1e7), 10,
            0, 0, 0, 0, 0, 0, 0, 0,
        )
        p = mav.recv_match(type='GLOBAL_POSITION_INT', blocking=True, timeout=2)
        if p:
            final_dist = distance_m(p.lat / 1e7, p.lon / 1e7, home_lat, home_lon)
            if final_dist < 3:
                break

    print(f'[+] Within {final_dist:.1f}m of launch point, landing...' if final_dist is not None
          else '[!] No position updates during ferry, landing anyway...')
    mav.mav.command_long_send(mav.target_system, mav.target_component,
                               mavutil.mavlink.MAV_CMD_NAV_LAND, 0, 0, 0, 0, 0, 0, 0, 0)
    t0 = time.time()
    landed = False
    while time.time() - t0 < 60:
        hb = recv_heartbeat(mav, timeout=5)
        if hb and not (hb.base_mode & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED):
            landed = True
            break
    if shutdown_event.is_set():
        print('[!] Shutdown requested during ferry landing, exiting')
        sys.exit(0)
    print('[+] Back at the launch point' if landed else '[!] Ferry flight did not confirm landing')
    return True


def upload_mission(mav, path):
    loader = mavwp.MAVWPLoader()
    loader.load(path)
    print(f'[+] Loaded {loader.count()} waypoints from {path}')
    mav.mav.mission_clear_all_send(mav.target_system, mav.target_component)
    mav.mav.mission_count_send(mav.target_system, mav.target_component, loader.count())
    for _ in range(loader.count()):
        msg = mav.recv_match(type=['MISSION_REQUEST', 'MISSION_REQUEST_INT'], blocking=True, timeout=10)
        if msg is None:
            print('[!] Timed out waiting for MISSION_REQUEST')
            sys.exit(1)
        with send_lock:
            mav.mav.send(loader.wp(msg.seq))
    ack = mav.recv_match(type='MISSION_ACK', blocking=True, timeout=10)
    print(f'[+] Mission upload ack: {ack}')
    return loader.count() - 1  # last waypoint seq


def jamming_attack(mav, stop_event, timeline):
    if stop_event.wait(ATTACK_START_ELAPSED_S):
        return
    print('[attack] jamming: disabling SIM_GPS1_ENABLE')
    timeline.setdefault('attacks', {})['jamming_start_elapsed_s'] = ATTACK_START_ELAPSED_S
    t0 = time.time()
    while time.time() - t0 < ATTACK_DURATION_S and not stop_event.is_set():
        with send_lock:
            mav.mav.param_set_send(mav.target_system, mav.target_component,
                                    b'SIM_GPS1_ENABLE', 0, mavutil.mavlink.MAV_PARAM_TYPE_INT32)
        stop_event.wait(1.5)
    with send_lock:
        mav.mav.param_set_send(mav.target_system, mav.target_component,
                                b'SIM_GPS1_ENABLE', 1, mavutil.mavlink.MAV_PARAM_TYPE_INT32)
    print('[attack] jamming: restored SIM_GPS1_ENABLE')
    timeline['attacks']['jamming_end_elapsed_s'] = ATTACK_START_ELAPSED_S + ATTACK_DURATION_S


def spoofing_attack(mav, stop_event, timeline):
    if stop_event.wait(ATTACK_START_ELAPSED_S):
        return
    print('[attack] spoofing: enabling GPS2 as a blended MAV input (GPS_AUTO_SWITCH=2, '
          'GPS_BLEND_MASK=3, GPS2_TYPE=14) so the fake fix actually pulls the EKF position')
    with send_lock:
        mav.mav.param_set_send(mav.target_system, mav.target_component,
                                b'GPS_AUTO_SWITCH', 2, mavutil.mavlink.MAV_PARAM_TYPE_INT32)
        mav.mav.param_set_send(mav.target_system, mav.target_component,
                                b'GPS_BLEND_MASK', 3, mavutil.mavlink.MAV_PARAM_TYPE_INT32)
        mav.mav.param_set_send(mav.target_system, mav.target_component,
                                b'GPS2_TYPE', 14, mavutil.mavlink.MAV_PARAM_TYPE_INT32)
    stop_event.wait(1)
    print('[attack] spoofing: injecting fabricated GPS_INPUT fixes on GPS2 (gps_id=1)')
    timeline.setdefault('attacks', {})['spoofing_start_elapsed_s'] = ATTACK_START_ELAPSED_S
    base_lat, base_lon, base_alt = -35.3632621, 149.1652374, 100.0
    t0 = time.time()
    while time.time() - t0 < ATTACK_DURATION_S and not stop_event.is_set():
        t = time.time() - t0
        lat = base_lat + (8.0 * t) / 111320.0
        now = time.time()
        with send_lock:
            mav.mav.gps_input_send(
                int(now * 1e6), 1, 0,
                int(now * 1000) % (7 * 24 * 3600 * 1000), 0,
                3, int(lat * 1e7), int(base_lon * 1e7), base_alt,
                1.0, 1.0, 0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 10,
            )
        stop_event.wait(0.5)
    print('[attack] spoofing: stopped, disabling GPS2 blend input')
    with send_lock:
        mav.mav.param_set_send(mav.target_system, mav.target_component,
                                b'GPS2_TYPE', 0, mavutil.mavlink.MAV_PARAM_TYPE_INT32)
        mav.mav.param_set_send(mav.target_system, mav.target_component,
                                b'GPS_AUTO_SWITCH', 1, mavutil.mavlink.MAV_PARAM_TYPE_INT32)
        mav.mav.param_set_send(mav.target_system, mav.target_component,
                                b'GPS_BLEND_MASK', 1, mavutil.mavlink.MAV_PARAM_TYPE_INT32)
    timeline['attacks']['spoofing_end_elapsed_s'] = ATTACK_START_ELAPSED_S + ATTACK_DURATION_S


def network_attack(mav, stop_event, timeline):
    if stop_event.wait(ATTACK_START_ELAPSED_S):
        return
    print('[attack] network: flooding unsolicited mission traffic')
    timeline.setdefault('attacks', {})['network_start_elapsed_s'] = ATTACK_START_ELAPSED_S
    t0 = time.time()
    while time.time() - t0 < ATTACK_DURATION_S and not stop_event.is_set():
        with send_lock:
            mav.mav.mission_count_send(mav.target_system, mav.target_component, 1)
            mav.mav.mission_item_int_send(
                mav.target_system, mav.target_component, 5,
                mavutil.mavlink.MAV_FRAME_GLOBAL_RELATIVE_ALT,
                mavutil.mavlink.MAV_CMD_NAV_WAYPOINT, 0, 1,
                0.0, 0.0, 0.0, 0.0,
                int(-35.3500000 * 1e7), int(149.1800000 * 1e7), 50.0,
            )
        stop_event.wait(1.0)
    print('[attack] network: stopped')
    timeline['attacks']['network_end_elapsed_s'] = ATTACK_START_ELAPSED_S + ATTACK_DURATION_S


ATTACK_FUNCS = {
    'jamming': [jamming_attack],
    'spoofing': [spoofing_attack],
    'network': [network_attack],
    'fusion': [jamming_attack, spoofing_attack, network_attack],
    'normal': [],
}


def main():
    if SCENARIO not in ATTACK_FUNCS:
        print(f'[!] Unknown scenario {SCENARIO}')
        sys.exit(1)

    print('[+] Connecting to tcp:localhost:5762 ...')
    mav = mavutil.mavlink_connection('tcp:localhost:5762', source_system=255)
    mav.wait_heartbeat(timeout=60)
    print(f'[+] Heartbeat received (system {mav.target_system})')

    hb = recv_heartbeat(mav, timeout=5)
    if hb and (hb.base_mode & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED):
        print('[+] Vehicle armed from a previous run, disarming first...')
        mav.mav.command_long_send(mav.target_system, mav.target_component,
                                   mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM, 0, 0, 0, 0, 0, 0, 0, 0)
        bail_if_shutdown(mav, shutdown_event.wait(2))
    print('[+] Mode STABILIZE (clears any stuck RTL state)...')
    mav.set_mode_apm('STABILIZE')
    bail_if_shutdown(mav, shutdown_event.wait(2))

    print('[+] Settling 5s before checking position...')
    bail_if_shutdown(mav, shutdown_event.wait(5))

    mav.mav.request_data_stream_send(mav.target_system, mav.target_component,
                                      mavutil.mavlink.MAV_DATA_STREAM_ALL, 4, 1)

    home_lat, home_lon, home_alt = home_from_mission(MISSION_FILE)

    # ArduPilot resets its internal "home" to wherever it's armed, not to
    # the mission file's coordinates -- so RTL after an off-pad arm just
    # returns to that same off-pad spot (a no-op). Pin home back to the
    # real launch point explicitly before arming for anything.
    # IMPORTANT: altitude must be the real AMSL ground elevation at the
    # launch point (~584m here) -- passing 0 zeroes out the home altitude
    # reference, which makes every relative_alt reading come back as the
    # full AMSL elevation instead of near-zero on the ground.
    print(f'[+] Setting home to the launch point ({home_lat:.7f}, {home_lon:.7f}, alt={home_alt:.1f}m)...')
    mav.mav.command_long_send(mav.target_system, mav.target_component,
                               mavutil.mavlink.MAV_CMD_DO_SET_HOME, 0,
                               0, 0, 0, 0, home_lat, home_lon, home_alt)
    wait_ack(mav, mavutil.mavlink.MAV_CMD_DO_SET_HOME)

    did_ferry = ferry_home_if_needed(mav, home_lat, home_lon)

    # A ferry flight just did its own arm/takeoff/land/disarm cycle; ArduCopter
    # needs real recovery time after that before a fresh arm+takeoff reliably
    # gets accepted again (confirmed empirically -- 20s wasn't enough, 45s was).
    settle_s = 45 if did_ferry else 20
    print(f'[+] Settling {settle_s}s for EKF to fully converge...')
    bail_if_shutdown(mav, shutdown_event.wait(settle_s))

    last_wp_seq = upload_mission(mav, MISSION_FILE)
    resync_qgroundcontrol()

    # 'flake' (disarmed within 10s of AUTO, long before any attack could
    # fire) and 'takeoff_failed' (never got armed/airborne at all) both look
    # like transient SITL readiness issues rather than real results -- retry
    # the whole takeoff a few times before giving up on either.
    MAX_ATTEMPTS = 4
    outcome, timeline = None, None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        outcome, timeline = attempt_flight(mav, last_wp_seq, attempt_label=f'{attempt}/{MAX_ATTEMPTS}')
        if outcome == 'done':
            break
        if outcome == 'aborted':
            print('[!] Attempt aborted by shutdown request, not retrying')
            sys.exit(0)
        if attempt < MAX_ATTEMPTS:
            print(f'[!] Attempt {attempt}/{MAX_ATTEMPTS} outcome={outcome} -- retrying whole takeoff...')
            mav.set_mode_apm('STABILIZE')
            bail_if_shutdown(mav, shutdown_event.wait(5))

    if outcome != 'done':
        print(f'[!] Gave up after {MAX_ATTEMPTS} attempts (last outcome={outcome})')
        if timeline is not None:
            with open(TIMELINE_OUT, 'w') as f:
                json.dump(timeline, f, indent=2)
        sys.exit(1)

    with open(TIMELINE_OUT, 'w') as f:
        json.dump(timeline, f, indent=2)
    print(f'[+] Timeline saved: {timeline}')
    print('\n=== FLIGHT COMPLETE ===')


def attempt_flight(mav, last_wp_seq, attempt_label):
    """One arm -> takeoff -> AUTO -> track-mission attempt. Returns
    (outcome, timeline): outcome is 'flake' (disarmed within 10s of AUTO
    engaging -- long before any attack's ATTACK_START_ELAPSED_S=25s, so it
    can't be attack-induced; likely SITL non-determinism in the
    GUIDED-to-AUTO handoff, safe to retry), 'takeoff_failed' (never got off
    the ground), or 'done' (a legitimate result, whatever it was)."""
    def _disarm_now():
        mav.mav.command_long_send(mav.target_system, mav.target_component,
                                   mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM, 0, 0, 0, 0, 0, 0, 0, 0)

    print('[+] Mode GUIDED (required for the NAV_TAKEOFF command -- STABILIZE rejects it)...')
    mav.set_mode_apm('GUIDED')
    if shutdown_event.wait(1):
        print('[!] Shutdown requested before arming')
        return 'aborted', None

    print(f'[+] Arming... (attempt {attempt_label})')
    mav.mav.command_long_send(mav.target_system, mav.target_component,
                               mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM, 0, 1, 0, 0, 0, 0, 0, 0)
    wait_ack(mav, mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM)
    t0 = time.time()
    armed = False
    while time.time() - t0 < 15 and not shutdown_event.is_set():
        hb = recv_heartbeat(mav, timeout=5)
        if hb and (hb.base_mode & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED):
            armed = True
            break
    if shutdown_event.is_set():
        print('[!] Shutdown requested during arming')
        if armed:
            _disarm_now()
        return 'aborted', None
    if not armed:
        print('[!] Failed to arm')
        return 'takeoff_failed', None
    print('[+] ARMED')

    print('[+] Takeoff to 20m...')
    MAV_RESULT_ACCEPTED = 0
    takeoff_accepted = False
    for to_attempt in range(5):
        if shutdown_event.is_set():
            print('[!] Shutdown requested during takeoff retries')
            _disarm_now()
            return 'aborted', None
        mav.mav.command_long_send(mav.target_system, mav.target_component,
                                   mavutil.mavlink.MAV_CMD_NAV_TAKEOFF, 0, 0, 0, 0, 0, 0, 0, 20)
        takeoff_ack = wait_ack(mav, mavutil.mavlink.MAV_CMD_NAV_TAKEOFF)
        if takeoff_ack is None:
            print(f'[!] No ack for takeoff command (attempt {to_attempt+1}/5)')
        elif takeoff_ack.result == MAV_RESULT_ACCEPTED:
            print(f'[+] Takeoff command accepted (attempt {to_attempt+1}/5)')
            takeoff_accepted = True
            break
        else:
            print(f'[!] Takeoff command result={takeoff_ack.result} (not accepted), '
                  f'retrying in 3s (attempt {to_attempt+1}/5)')
        if shutdown_event.wait(3):
            print('[!] Shutdown requested during takeoff retry wait')
            _disarm_now()
            return 'aborted', None
    if not takeoff_accepted:
        print('[!] Takeoff never accepted after 5 attempts -- aborting this attempt')
        _disarm_now()
        timeline = {'flight_start_unix': time.time(), 'scenario': SCENARIO, 'mission_file': MISSION_FILE,
                    'mission_completed': False, 'landed_early': True, 'aborted_reason': 'takeoff_rejected',
                    'total_elapsed_s': 0.0}
        return 'takeoff_failed', timeline

    t0 = time.time()
    reached_altitude = False
    last_print = 0
    while time.time() - t0 < 40 and not shutdown_event.is_set():
        pos = mav.recv_match(type='GLOBAL_POSITION_INT', blocking=True, timeout=5)
        if pos is None:
            continue
        alt_now = pos.relative_alt / 1000.0
        if alt_now >= 15:
            print(f'[+] Reached takeoff altitude {alt_now:.1f}m')
            reached_altitude = True
            break
        if time.time() - last_print >= 5:
            print(f'[+] Climbing... relative_alt={alt_now:.1f}m (t={time.time()-t0:.0f}s)')
            last_print = time.time()

    if shutdown_event.is_set():
        print('[!] Shutdown requested during climb')
        _disarm_now()
        return 'aborted', None

    if not reached_altitude:
        print('[!] Never reached takeoff altitude within 40s -- aborting this flight '
              'instead of entering AUTO mode on the ground')
        _disarm_now()
        timeline = {'flight_start_unix': time.time(), 'scenario': SCENARIO, 'mission_file': MISSION_FILE,
                    'mission_completed': False, 'landed_early': True, 'aborted_reason': 'takeoff_failed',
                    'total_elapsed_s': 0.0}
        return 'takeoff_failed', timeline

    print('[+] Hovering 5s to stabilize before handing off to AUTO...')
    if shutdown_event.wait(5):
        print('[!] Shutdown requested during hover')
        _disarm_now()
        return 'aborted', None

    print('[+] Setting mission current to item 1...')
    mav.mav.command_long_send(mav.target_system, mav.target_component,
                               mavutil.mavlink.MAV_CMD_DO_SET_MISSION_CURRENT, 0, 1, 0, 0, 0, 0, 0, 0)
    if shutdown_event.wait(2):
        print('[!] Shutdown requested before AUTO handoff')
        _disarm_now()
        return 'aborted', None

    print(f'[+] Mode AUTO -- flying mission (scenario={SCENARIO})...')
    mav.set_mode_apm('AUTO')

    flight_start = time.time()
    timeline = {'flight_start_unix': flight_start, 'scenario': SCENARIO, 'mission_file': MISSION_FILE}

    attempt_stop = threading.Event()
    attack_stop = CombinedEvent(shutdown_event, attempt_stop)
    attack_threads = [threading.Thread(target=fn, args=(mav, attack_stop, timeline), daemon=True)
                       for fn in ATTACK_FUNCS[SCENARIO]]
    for t in attack_threads:
        t.start()

    last_seq = -1
    reached_last_wp_at = None
    was_armed = False
    landed_early = False
    t0 = time.time()
    while time.time() - t0 < 300 and not shutdown_event.is_set():
        msg = mav.recv_match(type=['MISSION_CURRENT', 'STATUSTEXT', 'HEARTBEAT'], blocking=True, timeout=5)
        now = time.time()

        if msg is None:
            if reached_last_wp_at and (now - reached_last_wp_at) >= 5:
                print('[+] Mission complete, settle elapsed, ending flight')
                break
            continue

        mtype = msg.get_type()
        if mtype == 'HEARTBEAT':
            if msg.get_srcSystem() != mav.target_system:
                continue  # MAVProxy's own GCS heartbeat, not the vehicle -- see recv_heartbeat()
            armed = bool(msg.base_mode & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED)
            if armed:
                was_armed = True
            elif was_armed and reached_last_wp_at is None:
                print(f'[!] Vehicle disarmed early (landed before reaching the final waypoint) '
                      f'at t={now-flight_start:.1f}s')
                landed_early = True
                break
        elif mtype == 'MISSION_CURRENT':
            if msg.seq != last_seq:
                print(f'[+] Mission item: {msg.seq} (t={now-flight_start:.1f}s)')
                last_seq = msg.seq
                if msg.seq >= last_wp_seq and reached_last_wp_at is None:
                    reached_last_wp_at = now
                    timeline['last_wp_reached_elapsed_s'] = now - flight_start
        elif mtype == 'STATUSTEXT':
            print(f'[STATUSTEXT] {msg.text}')

        if reached_last_wp_at and (now - reached_last_wp_at) >= 5:
            print('[+] Mission complete, settle elapsed, ending flight')
            break

    elapsed_at_end = time.time() - flight_start
    is_flake = landed_early and elapsed_at_end < 10 and not shutdown_event.is_set()
    if is_flake:
        print(f'[!] Disarmed at t={elapsed_at_end:.1f}s, well before any attack could start '
              f'(ATTACK_START_ELAPSED_S={ATTACK_START_ELAPSED_S}) -- treating as a flake, not a result')
        attempt_stop.set()
        for t in attack_threads:
            t.join(timeout=2)
        return 'flake', None

    if shutdown_event.is_set():
        print('[!] Shutdown requested, waiting for attack threads to clean up before RTL...')
    attempt_stop.set()
    shutdown_event.set()
    timeline['mission_completed'] = reached_last_wp_at is not None
    timeline['landed_early'] = landed_early
    timeline['total_elapsed_s'] = elapsed_at_end

    if landed_early:
        print('[+] Vehicle already landed and disarmed (EKF failsafe), skipping RTL command')
    else:
        print('[+] Commanding RTL...')
        mav.set_mode_apm('RTL')
        t0 = time.time()
        landed = False
        while time.time() - t0 < 90:
            hb = recv_heartbeat(mav, timeout=5)
            if hb and not (hb.base_mode & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED):
                landed = True
                break
        print('[+] Landed and disarmed' if landed else '[!] Did not confirm disarm within timeout')

    for t in attack_threads:
        t.join(timeout=5)

    return 'done', timeline


if __name__ == '__main__':
    main()
