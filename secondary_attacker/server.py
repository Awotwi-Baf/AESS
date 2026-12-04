#!/usr/bin/env python3
"""Attacker dashboard backend. Run this on the SECOND computer.

Flask app that lets you connect to a target drone over the network and fire
jamming / spoofing / network-injection attacks, each in its own thread, so
any combination can run at the same time.
"""
import time
import threading

from flask import Flask, jsonify, request, send_from_directory

from attacks import link, ATTACK_LOOPS

app = Flask(__name__, static_folder='static', static_url_path='')

LOG = []
LOG_LOCK = threading.Lock()

STATE = {
    'connected': False,
    'target_ip': None,
    'target_port': None,
    'target_system': None,
    'attacks': {name: {'running': False, 'stop_event': None, 'started_at': None} for name in ATTACK_LOOPS},
}


def log(msg):
    with LOG_LOCK:
        LOG.append({'ts': time.time(), 'msg': msg})
        del LOG[:-200]
    print(f'[attacker] {msg}', flush=True)


@app.route('/')
def index():
    return send_from_directory(app.static_folder, 'index.html')


@app.route('/api/connect', methods=['POST'])
def connect():
    data = request.get_json(force=True) or {}
    target_ip = data.get('target_ip', '').strip()
    port = int(data.get('port', 14560))
    if not target_ip:
        return jsonify(ok=False, error='target_ip is required'), 400
    try:
        sysid = link.connect(target_ip, port)
    except Exception as exc:
        log(f'connect to {target_ip}:{port} failed: {exc}')
        return jsonify(ok=False, error=str(exc)), 400
    STATE.update(connected=True, target_ip=target_ip, target_port=port, target_system=sysid)
    log(f'connected to {target_ip}:{port} (vehicle system id {sysid})')
    return jsonify(ok=True, target_system=sysid)


def _run_attack(name, stop_event, params):
    try:
        ATTACK_LOOPS[name](stop_event, log, **params)
    except Exception as exc:
        log(f'{name} attack crashed: {exc}')
    finally:
        STATE['attacks'][name]['running'] = False


@app.route('/api/attack/<name>/start', methods=['POST'])
def start_attack(name):
    if name not in ATTACK_LOOPS:
        return jsonify(ok=False, error='unknown attack'), 404
    if not STATE['connected']:
        return jsonify(ok=False, error='not connected to a target yet'), 400
    entry = STATE['attacks'][name]
    if entry['running']:
        return jsonify(ok=False, error=f'{name} already running'), 400
    params = request.get_json(silent=True) or {}
    stop_event = threading.Event()
    entry.update(running=True, stop_event=stop_event, started_at=time.time())
    threading.Thread(target=_run_attack, args=(name, stop_event, params), daemon=True).start()
    log(f'started {name} attack')
    return jsonify(ok=True)


@app.route('/api/attack/<name>/stop', methods=['POST'])
def stop_attack(name):
    entry = STATE['attacks'].get(name)
    if not entry or not entry['running']:
        return jsonify(ok=False, error=f'{name} not running'), 400
    entry['stop_event'].set()
    log(f'stopping {name} attack')
    return jsonify(ok=True)


@app.route('/api/status')
def status():
    with LOG_LOCK:
        recent_log = LOG[-50:]
    return jsonify(
        connected=STATE['connected'],
        target_ip=STATE['target_ip'],
        target_port=STATE['target_port'],
        target_system=STATE['target_system'],
        attacks={
            name: {'running': e['running'], 'started_at': e['started_at']}
            for name, e in STATE['attacks'].items()
        },
        log=recent_log,
    )


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5050, threaded=True)
