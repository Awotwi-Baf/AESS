# -*- coding: utf-8 -*-
"""
Tello SDK 2.0 state-telemetry parsing and acquisition.

The Tello broadcasts a semicolon-separated ASCII state string over UDP on
port 8890, roughly 10x/second, e.g.:

    pitch:0;roll:0;yaw:-45;vgx:0;vgy:0;vgz:0;templ:60;temph:63;tof:10;
    h:0;bat:83;baro:126.33;time:0;agx:-2.00;agy:2.00;agz:-998.00;

This is the closest Tello equivalent to a MAVLink telemetry stream: it is
the ONLY sensor data this platform exposes over the network. There is no
GPS field because the Tello has no GNSS receiver -- it stabilizes purely
from IMU + barometer + a downward time-of-flight (ToF) rangefinder + an
optical-flow-style vision positioning system (VPS) baked into the firmware
(the VPS output itself is not exposed; only its effect on vgx/vgy/vgz is).

Field meanings (SDK 2.0 spec):
    pitch, roll, yaw   -- attitude, degrees
    vgx, vgy, vgz      -- body-frame velocity, cm/s
    templ, temph       -- board temperature range, degC
    tof                -- time-of-flight distance to ground, cm (10-based min)
    h                  -- height, cm (barometer + ToF fused by firmware)
    bat                -- battery percentage
    baro               -- barometric altitude, m
    time               -- motor-on time, s
    agx, agy, agz      -- body-frame acceleration, cm/s^2 (agz ~ -1000 at rest)
"""
import re
import socket
import time
from dataclasses import dataclass, fields
from typing import Optional

STATE_PORT = 8890
COMMAND_PORT = 8889

_STATE_FIELDS = [
    'pitch', 'roll', 'yaw', 'vgx', 'vgy', 'vgz', 'templ', 'temph',
    'tof', 'h', 'bat', 'baro', 'time', 'agx', 'agy', 'agz',
]
_STATE_RE = re.compile(r'([a-z]+):(-?\d+\.?\d*)')


@dataclass
class TelloState:
    """One parsed state sample, plus the wall-clock time it was received."""
    recv_time: float
    pitch: float = 0.0
    roll: float = 0.0
    yaw: float = 0.0
    vgx: float = 0.0
    vgy: float = 0.0
    vgz: float = 0.0
    templ: float = 0.0
    temph: float = 0.0
    tof: float = 0.0
    h: float = 0.0
    bat: float = 0.0
    baro: float = 0.0
    time: float = 0.0
    agx: float = 0.0
    agy: float = 0.0
    agz: float = 0.0

    def as_feature_vector(self):
        """Numeric features used by the anomaly detectors -- everything
        except recv_time/bat/templ/temph, which aren't flight-dynamics
        signals."""
        return [
            self.pitch, self.roll, self.yaw,
            self.vgx, self.vgy, self.vgz,
            self.tof, self.h, self.baro,
            self.agx, self.agy, self.agz,
        ]

    FEATURE_NAMES = [
        'pitch', 'roll', 'yaw', 'vgx', 'vgy', 'vgz',
        'tof', 'h', 'baro', 'agx', 'agy', 'agz',
    ]


def parse_state_string(raw: str, recv_time: Optional[float] = None) -> Optional[TelloState]:
    """Parse one raw Tello state string into a TelloState. Returns None if
    the string doesn't look like a valid Tello state packet."""
    if recv_time is None:
        recv_time = time.time()
    matches = dict(_STATE_RE.findall(raw))
    if not matches or 'pitch' not in matches:
        return None
    kwargs = {'recv_time': recv_time}
    for f in _STATE_FIELDS:
        if f in matches:
            try:
                kwargs[f] = float(matches[f])
            except ValueError:
                pass
    return TelloState(**kwargs)


class TelloStateReceiver:
    """Listens for real Tello state broadcasts on UDP port 8890.

    Requires the Tello to already be in SDK mode (a 'command' string sent
    to port 8889 first -- djitellopy or the demo scripts handle that) and
    the controlling machine's Wi-Fi to be associated with the Tello's own
    access point (TELLO-XXXXXX).
    """

    def __init__(self, bind_ip='0.0.0.0', port=STATE_PORT, timeout=2.0):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind((bind_ip, port))
        self.sock.settimeout(timeout)

    def read(self) -> Optional[TelloState]:
        try:
            data, _ = self.sock.recvfrom(1024)
        except socket.timeout:
            return None
        recv_time = time.time()
        return parse_state_string(data.decode('utf-8', errors='ignore'), recv_time)

    def close(self):
        self.sock.close()
