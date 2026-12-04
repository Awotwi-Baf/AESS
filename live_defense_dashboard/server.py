#!/usr/bin/env python3
"""Live-attack defender dashboard. Run this on the Mac flying SITL.

Unlike defender_dashboard (which fires its own scripted attack partway
through the flight to demo a known scenario), this one flies a clean mission
with zero built-in attack. The only thing that can attack the vehicle is
whatever an operator on another machine sends over the network with
../secondary_attacker's dashboard. The detector terminal this opens is the
same attack-agnostic fusion detector used there (jamming / spoofing /
network, scored independently and fused live) -- it has no idea an attack is
coming, and names whichever one actually shows up.
"""
import json
import os
import socket
import subprocess
import sys
import threading
import time

from flask import Flask, jsonify, request, send_from_directory

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(BASE_DIR)
MISSIONS_DIR = os.path.join(PROJECT_ROOT, 'simulations', 'missions')
ATTACKER_PORT = 14560
SITL_SCREEN_SESSION = 'sitl_jam'

app = Flask(__name__, static_folder='static', static_url_path='')

LOG = []
LOG_LOCK = threading.Lock()

STATE = {
    'running': False,
    'mission': None,
    'started_at': None,
    'proc': None,
    'last_timeline': None,
}


def log(msg):
    with LOG_LOCK:
        LOG.append({'ts': time.time(), 'msg': msg})
        del LOG[:-200]
    print(f'[live-defense] {msg}', flush=True)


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


def lan_ip():
    """Best-effort LAN IP for the attacker-setup info panel -- doesn't
    actually send anything, just asks the OS which interface would be used
    to reach the open internet."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(('8.8.8.8', 80))
        return s.getsockname()[0]
    except Exception:
        return None
    finally:
        s.close()


def fix_vehicle_state():
    """Quick connect/fix/disconnect so a stuck state from a previous run
    doesn't block the next one."""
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


def watch_process(proc, timeline_path):
    proc.wait()
    log(f'flight finished (exit code {proc.returncode})')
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


def attacker_bridge_open():
    out = subprocess.run(['lsof', '-nP', f'-iUDP:{ATTACKER_PORT}'], capture_output=True, text=True).stdout
    return bool(out.strip())


@app.route('/api/network-info')
def network_info():
    ip = lan_ip()
    return jsonify(
        lan_ip=ip,
        attacker_port=ATTACKER_PORT,
        setup_command=f'output add udpin:0.0.0.0:{ATTACKER_PORT}',
        bridge_open=attacker_bridge_open(),
    )


@app.route('/api/network/open-bridge', methods=['POST'])
def open_bridge():
    """Types `output add udpin:0.0.0.0:<port>` into the sitl_jam MAVProxy
    console for you -- the one manual step that used to require attaching to
    the screen session by hand. Idempotent: if the port's already open
    (from an earlier click, or a prior SITL session that never restarted),
    this is a no-op."""
    if attacker_bridge_open():
        return jsonify(ok=True, already_open=True)

    screens = subprocess.run(['screen', '-ls'], capture_output=True, text=True).stdout
    if SITL_SCREEN_SESSION not in screens:
        return jsonify(ok=False, error=f'no "{SITL_SCREEN_SESSION}" screen session found -- '
                                        f'is SITL running?'), 400

    try:
        subprocess.run(['screen', '-S', SITL_SCREEN_SESSION, '-p', '0', '-X', 'stuff',
                         f'output add udpin:0.0.0.0:{ATTACKER_PORT}\r'],
                        check=True, timeout=5)
    except Exception as exc:
        return jsonify(ok=False, error=f'could not send command to screen session: {exc}'), 500

    for _ in range(10):
        time.sleep(0.5)
        if attacker_bridge_open():
            log(f'opened attacker UDP bridge on port {ATTACKER_PORT}')
            return jsonify(ok=True, already_open=False)

    return jsonify(ok=False, error='command sent but the port never opened -- check the '
                                    'sitl_jam console by hand (screen -r sitl_jam)'), 500


@app.route('/api/mission/start', methods=['POST'])
def start_mission():
    data = request.get_json(force=True) or {}
    mission = data.get('mission')

    if STATE['running']:
        return jsonify(ok=False, error='a mission is already running'), 400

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

    terminal_title = 'Live Attack Detector'
    detector_cmd = f'cd {BASE_DIR} && python3 -u detector_cli.py "{terminal_title}"'
    log('opening live fusion detector terminal (no scripted attack -- watching for a real one)')
    try:
        open_terminal_window(terminal_title, detector_cmd)
    except Exception as exc:
        log(f'could not open detector terminal: {exc}')

    timeline_path = os.path.join(BASE_DIR, 'last_flight_timeline.json')
    # scenario is always 'normal' -- fly_mission.py starts zero attack
    # threads for that scenario, so the only attack that can ever happen is
    # one an external attacker sends over the network.
    cmd = [sys.executable, '-u', os.path.join(BASE_DIR, 'fly_mission.py'),
           mission_path, 'normal', '0', timeline_path]
    log(f'launching clean flight: mission={mission}')
    proc = subprocess.Popen(cmd, cwd=BASE_DIR)

    STATE.update(running=True, mission=mission, started_at=time.time(),
                 proc=proc, last_timeline=None)
    threading.Thread(target=watch_process, args=(proc, timeline_path), daemon=True).start()

    return jsonify(ok=True)


@app.route('/api/mission/stop', methods=['POST'])
def stop_mission():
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
        mission=STATE['mission'],
        started_at=STATE['started_at'],
        last_timeline=STATE['last_timeline'],
        log=recent_log,
    )


def cleanup_stale_processes():
    """Same issue as defender_dashboard: a fly_mission.py this server
    already spawned survives a server restart and can leave SIM_GPS1_ENABLE
    stuck low if it was mid-jam when killed. Clear both on startup."""
    out = subprocess.run(['pgrep', '-f', 'fly_mission.py'], capture_output=True, text=True).stdout
    pids = [p for p in out.split() if p.isdigit()]
    for pid in pids:
        print(f'[live-defense] killing orphaned fly_mission.py (pid {pid})')
        subprocess.run(['kill', '-TERM', pid])
    if pids:
        time.sleep(2)

    try:
        from pymavlink import mavutil
        mav = mavutil.mavlink_connection('tcp:localhost:5762', source_system=251)
        if mav.wait_heartbeat(timeout=5) is not None:
            mav.mav.param_set_send(mav.target_system, mav.target_component,
                                    b'SIM_GPS1_ENABLE', 1, mavutil.mavlink.MAV_PARAM_TYPE_INT32)
            # A remote spoofing attack killed mid-run (dropped network, killed
            # process) can leave GPS2 live as a blended MAV input -- clear it
            # the same way jamming's SIM_GPS1_ENABLE gets cleared above.
            mav.mav.param_set_send(mav.target_system, mav.target_component,
                                    b'GPS2_TYPE', 0, mavutil.mavlink.MAV_PARAM_TYPE_INT32)
            mav.mav.param_set_send(mav.target_system, mav.target_component,
                                    b'GPS_AUTO_SWITCH', 1, mavutil.mavlink.MAV_PARAM_TYPE_INT32)
            mav.mav.param_set_send(mav.target_system, mav.target_component,
                                    b'GPS_BLEND_MASK', 1, mavutil.mavlink.MAV_PARAM_TYPE_INT32)
            print('[live-defense] startup safety reset: SIM_GPS1_ENABLE=1, GPS2_TYPE=0, '
                  'GPS_AUTO_SWITCH=1, GPS_BLEND_MASK=1')
        mav.close()
    except Exception as exc:
        print(f'[live-defense] startup safety reset skipped: {exc}')


if __name__ == '__main__':
    cleanup_stale_processes()
    app.run(host='127.0.0.1', port=5052, threaded=True)
