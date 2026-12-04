#!/usr/bin/env python3
"""Defender dashboard / scenario launcher. Run this on the Mac flying SITL.

Each button is a flight scenario. Pressing one:
  1. brings QGroundControl to the front (visual flight)
  2. opens a separate Terminal window running the live detector
  3. launches fly_mission.py in the background, which uploads the chosen
     mission and flies it, firing the matching attack payload (if any)
     partway through
"""
import json
import os
import subprocess
import sys
import threading
import time

from flask import Flask, jsonify, request, send_from_directory

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(BASE_DIR)
MISSIONS_DIR = os.path.join(PROJECT_ROOT, 'simulations', 'missions')

SCENARIOS = {
    'normal': 'Normal Flight',
    'jamming': 'Jamming Detector',
    'spoofing': 'Spoofing Detector',
    'network': 'Network Attack Detector',
    'fusion': 'Fusion of All',
}

app = Flask(__name__, static_folder='static', static_url_path='')

LOG = []
LOG_LOCK = threading.Lock()

STATE = {
    'running': False,
    'scenario': None,
    'mission': None,
    'started_at': None,
    'proc': None,
    'last_timeline': None,
}


def log(msg):
    with LOG_LOCK:
        LOG.append({'ts': time.time(), 'msg': msg})
        del LOG[:-200]
    print(f'[orchestrator] {msg}', flush=True)


def _applescript_escape(s):
    return s.replace('\\', '\\\\').replace('"', '\\"')


def open_terminal_window(title, command):
    safe_command = _applescript_escape(command)
    safe_title = _applescript_escape(title)
    script = f'''
tell application "Terminal"
    set newTab to do script "{safe_command}"
    set custom title of newTab to "{safe_title}"
    activate
end tell
'''
    subprocess.run(['osascript', '-'], input=script, text=True, check=True)


def fix_vehicle_state():
    """Quick connect/fix/disconnect so a stuck RTL or armed state from a
    previous run doesn't block the next one. Mirrors the manual pre-flight
    checklist used throughout this project."""
    from pymavlink import mavutil
    mav = mavutil.mavlink_connection('tcp:localhost:5762', source_system=251)
    if mav.wait_heartbeat(timeout=10) is None:
        mav.close()
        raise TimeoutError('no heartbeat on tcp:localhost:5762')
    hb = None
    t0 = time.time()
    while time.time() - t0 < 5:
        m = mav.recv_match(type='HEARTBEAT', blocking=True, timeout=5)
        if m and m.get_srcSystem() == mav.target_system:
            hb = m
            break
    if hb and (hb.base_mode & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED):
        log('vehicle armed from a previous run, disarming...')
        mav.mav.command_long_send(mav.target_system, mav.target_component,
                                   mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM, 0, 0, 0, 0, 0, 0, 0, 0)
        time.sleep(2)
    mav.set_mode_apm('STABILIZE')
    time.sleep(1)

    # ArduPilot's own PreArm/Arm GPS-consistency check caches the last
    # disagreement it ever saw between GPS1 and a GPS2 that a spoofing
    # attack enabled, and keeps reporting it ("GPS positions differ by Nm")
    # even after GPS2_TYPE is reset back to 0 -- a plain PARAM_SET reset
    # does not clear that cache, only a reboot does. An unconditional
    # reboot here was tried, but MAV_CMD_PREFLIGHT_REBOOT_SHUTDOWN on this
    # particular SITL build leaves it in a broken state afterward (its TCP
    # backend spins forever logging "EOF on TCP socket" and never serves a
    # clean connection again), which is far more disruptive than the bug it
    # was meant to fix. So: reset the params (fixes every normal case) and
    # skip the reboot. The one known gap this reopens -- the cached
    # mismatch surviving after a real spoofing attack -- requires manually
    # restarting SITL to clear, same as before that reboot fix existed.
    log('resetting GPS params (no reboot -- see comment in fix_vehicle_state for why)')
    mav.mav.param_set_send(mav.target_system, mav.target_component,
                            b'GPS2_TYPE', 0, mavutil.mavlink.MAV_PARAM_TYPE_INT32)
    mav.mav.param_set_send(mav.target_system, mav.target_component,
                            b'GPS_AUTO_SWITCH', 1, mavutil.mavlink.MAV_PARAM_TYPE_INT32)
    mav.mav.param_set_send(mav.target_system, mav.target_component,
                            b'GPS_BLEND_MASK', 1, mavutil.mavlink.MAV_PARAM_TYPE_INT32)
    time.sleep(1)
    mav.close()


def watch_process(proc, scenario, timeline_path):
    proc.wait()
    with LOG_LOCK:
        pass
    log(f'{SCENARIOS.get(scenario, scenario)} flight finished (exit code {proc.returncode})')
    timeline = None
    if os.path.exists(timeline_path):
        try:
            with open(timeline_path) as f:
                timeline = json.load(f)
        except Exception as exc:
            log(f'could not read timeline: {exc}')
    STATE['running'] = False
    STATE['proc'] = None
    STATE['last_timeline'] = timeline


@app.route('/')
def index():
    return send_from_directory(app.static_folder, 'index.html')


@app.route('/api/missions')
def missions():
    if not os.path.isdir(MISSIONS_DIR):
        return jsonify([])
    files = sorted(f for f in os.listdir(MISSIONS_DIR) if f.endswith('.waypoints'))
    return jsonify(files)


@app.route('/api/scenario/start', methods=['POST'])
def start_scenario():
    data = request.get_json(force=True) or {}
    scenario = data.get('scenario')
    mission = data.get('mission')
    duration = float(data.get('duration', 20))

    if scenario not in SCENARIOS:
        return jsonify(ok=False, error='unknown scenario'), 400
    if STATE['running']:
        return jsonify(ok=False, error='a scenario is already running'), 400

    mission_path = os.path.join(MISSIONS_DIR, mission or '')
    if not mission or not os.path.isfile(mission_path):
        return jsonify(ok=False, error='unknown mission file'), 400

    try:
        log('checking vehicle state before launch...')
        fix_vehicle_state()
    except Exception as exc:
        return jsonify(ok=False, error=f'could not reach vehicle: {exc}'), 400

    # QGroundControl is opened by fly_mission.py itself, right after the new
    # mission's MISSION_ACK comes back -- not here. QGC's Plan view only
    # re-reads the mission on a fresh connect, so opening it before the
    # upload even starts shows nothing, or the previous run's mission.

    terminal_title = SCENARIOS[scenario]
    detector_cmd = f'cd {BASE_DIR} && python3 -u detector_cli.py "{terminal_title}"'
    log(f'opening detector terminal: {terminal_title}')
    try:
        open_terminal_window(terminal_title, detector_cmd)
    except Exception as exc:
        log(f'could not open detector terminal: {exc}')

    timeline_path = os.path.join(BASE_DIR, 'last_flight_timeline.json')
    cmd = [sys.executable, '-u', os.path.join(BASE_DIR, 'fly_mission.py'),
           mission_path, scenario, str(duration), timeline_path]
    log(f'launching flight: scenario={scenario} mission={mission}')
    proc = subprocess.Popen(cmd, cwd=BASE_DIR)

    STATE.update(running=True, scenario=scenario, mission=mission, started_at=time.time(),
                 proc=proc, last_timeline=None)
    threading.Thread(target=watch_process, args=(proc, scenario, timeline_path), daemon=True).start()

    return jsonify(ok=True)


@app.route('/api/scenario/stop', methods=['POST'])
def stop_scenario():
    proc = STATE.get('proc')
    if not proc or not STATE['running']:
        return jsonify(ok=False, error='nothing running'), 400
    log('stop requested, terminating flight process')
    proc.terminate()
    return jsonify(ok=True)


@app.route('/api/status')
def status():
    with LOG_LOCK:
        recent_log = LOG[-80:]
    return jsonify(
        running=STATE['running'],
        scenario=STATE['scenario'],
        mission=STATE['mission'],
        started_at=STATE['started_at'],
        last_timeline=STATE['last_timeline'],
        scenarios=SCENARIOS,
        log=recent_log,
    )


def cleanup_stale_processes():
    """Restarting this server doesn't kill a fly_mission.py it already
    spawned (Popen children survive their parent). An orphan left holding
    SERIAL1 blocks every future connection with 'no heartbeat', and if it
    was killed mid-attack SIM_GPS1_ENABLE can be stuck at 0. Clear both on
    startup."""
    out = subprocess.run(['pgrep', '-f', 'fly_mission.py'], capture_output=True, text=True).stdout
    pids = [p for p in out.split() if p.isdigit()]
    for pid in pids:
        print(f'[orchestrator] killing orphaned fly_mission.py (pid {pid})')
        subprocess.run(['kill', '-TERM', pid])
    if pids:
        time.sleep(2)

    try:
        from pymavlink import mavutil
        mav = mavutil.mavlink_connection('tcp:localhost:5762', source_system=251)
        if mav.wait_heartbeat(timeout=5) is not None:
            mav.mav.param_set_send(mav.target_system, mav.target_component,
                                    b'SIM_GPS1_ENABLE', 1, mavutil.mavlink.MAV_PARAM_TYPE_INT32)
            # A spoofing attack killed mid-run can leave GPS2 live as a
            # blended MAV input -- clear it the same way jamming's
            # SIM_GPS1_ENABLE gets cleared above.
            mav.mav.param_set_send(mav.target_system, mav.target_component,
                                    b'GPS2_TYPE', 0, mavutil.mavlink.MAV_PARAM_TYPE_INT32)
            mav.mav.param_set_send(mav.target_system, mav.target_component,
                                    b'GPS_AUTO_SWITCH', 1, mavutil.mavlink.MAV_PARAM_TYPE_INT32)
            mav.mav.param_set_send(mav.target_system, mav.target_component,
                                    b'GPS_BLEND_MASK', 1, mavutil.mavlink.MAV_PARAM_TYPE_INT32)
            print('[orchestrator] startup safety reset: SIM_GPS1_ENABLE=1, GPS2_TYPE=0, '
                  'GPS_AUTO_SWITCH=1, GPS_BLEND_MASK=1')
        mav.close()
    except Exception as exc:
        print(f'[orchestrator] startup safety reset skipped: {exc}')


if __name__ == '__main__':
    cleanup_stale_processes()
    app.run(host='127.0.0.1', port=5051, threaded=True)
