# -*- coding: utf-8 -*-
"""
Tello adaptation of challenge1_solution/network_detector.py and
message_quarantine_guard.py.

WHY THIS IS A REWRITE
----------------------
The originals key off MAVLink message IDs and burst statistics over a
MAVLink stream. The Tello SDK is a plain-text UDP command protocol (e.g.
b"command", b"takeoff", b"rc 10 0 0 0") on port 8889 -- there is no MsgID
field and no MAVLink framing to parse.

WHAT'S THE SAME MECHANISM, DIFFERENT PROTOCOL
------------------------------------------------
The original's core idea -- a robust statistic over packet timing/origin,
no model needed -- transfers directly once rewritten against Tello's own
protocol:

  1. SENDER-IDENTITY CHECK: the real DJI firmware is a known real-world
     vulnerability class -- the Tello SDK accepts commands from whichever
     IP most recently sent it "command", so a second attacker on the same
     Wi-Fi network can hijack control by sending its own "command" packet.
     This monitor flags any command-port traffic from a source IP other
     than the one that opened the session.

  2. BURST-RATE CHECK: legitimate control loops (djitellopy, manual RC)
     send `rc a b c d` at a bounded rate. A command-injection or replay
     attack that floods the port produces a burst-rate statistic well
     outside that bound -- the same "message-burst statistic, no model"
     approach the original network_detector.py uses.

Quarantine (from message_quarantine_guard.py) is the natural pairing:
once a rogue sender is identified, discard further datagrams from it
rather than passing them to the flight-command handler.
"""
import time
from collections import deque, defaultdict
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class LinkMonitorResult:
    t: float
    source_ip: str
    is_authorized_sender: bool
    burst_rate_hz: float
    is_burst_flag: bool
    quarantined_ips: set = field(default_factory=set)

    @property
    def is_anomalous(self):
        return (not self.is_authorized_sender) or self.is_burst_flag


class CommandLinkMonitor:
    def __init__(self, max_rate_hz=30.0, burst_window_s=1.0):
        """
        max_rate_hz: legitimate control loops top out well under this
            (djitellopy's rc-control loop is typically ~10-20Hz); anything
            sustained above it over burst_window_s is flagged.
        """
        self.max_rate_hz = max_rate_hz
        self.burst_window_s = burst_window_s
        self.authorized_ip: Optional[str] = None
        self.quarantined_ips = set()
        self._timestamps_by_ip = defaultdict(lambda: deque())

    def authorize(self, ip: str):
        """Call once, when the legitimate controller sends the initial
        'command' packet that puts the Tello into SDK mode."""
        self.authorized_ip = ip

    def on_command_packet(self, source_ip: str, t: Optional[float] = None) -> LinkMonitorResult:
        if t is None:
            t = time.time()

        dq = self._timestamps_by_ip[source_ip]
        dq.append(t)
        while dq and t - dq[0] > self.burst_window_s:
            dq.popleft()
        rate = len(dq) / self.burst_window_s

        is_authorized = (self.authorized_ip is None) or (source_ip == self.authorized_ip)
        is_burst = rate > self.max_rate_hz

        if (not is_authorized) or is_burst:
            self.quarantined_ips.add(source_ip)

        return LinkMonitorResult(
            t=t, source_ip=source_ip,
            is_authorized_sender=is_authorized,
            burst_rate_hz=rate, is_burst_flag=is_burst,
            quarantined_ips=set(self.quarantined_ips),
        )

    def should_quarantine(self, source_ip: str) -> bool:
        return source_ip in self.quarantined_ips
