"""
Cross-layer fusion + mitigation for Challenge 1's "Robust, scalable design
for multiple threats with graceful degradation" focus area.

Combines the network-layer (MsgID burst) and sensor-layer (GPS/IMU residual)
detectors into one alert + a concrete mitigation action. Designed so either
input stream can be missing (e.g. a client with no packet capture, or a GPS
outage) and the engine still produces a valid, lower-confidence verdict
instead of failing -- that's the "graceful degradation" requirement.
"""
from dataclasses import dataclass
from enum import Enum
from typing import Optional


class ThreatLevel(Enum):
    NORMAL = "normal"
    SUSPECTED = "suspected"      # one modality alarms
    CONFIRMED = "confirmed"      # both modalities alarm (corroborated)
    UNKNOWN = "unknown"          # no modality available at all


@dataclass
class FusionResult:
    threat_level: ThreatLevel
    sources: list
    degraded: bool
    mitigation_action: str
    detail: str


_MITIGATIONS = {
    ("gps",): (
        "GNSS spoofing suspected: mark GPS fix as untrusted; fall back to "
        "IMU dead-reckoning / hold last trusted position; reject waypoint "
        "changes derived solely from GPS; raise operator advisory."
    ),
    ("network",): (
        "C2-link injection suspected: quarantine the session; require "
        "message re-authentication before accepting further waypoint/param "
        "commands; do not execute newly received waypoints without operator "
        "confirmation; raise operator advisory."
    ),
    ("gps", "network"): (
        "Corroborated multi-vector attack (GNSS + C2 link): full lockdown -- "
        "reject GPS input and switch to IMU-only position hold, block all "
        "inbound C2 commands except from the authenticated ground-control "
        "channel, alert operator immediately, snapshot telemetry for forensics."
    ),
    (): "No anomaly detected; continue nominal operation.",
}


class ThreatFusionEngine:
    """Stateless per-window fusion; call evaluate() once per aligned window."""

    def evaluate(self, gps_flag: Optional[bool], network_flag: Optional[bool]) -> FusionResult:
        available = []
        alarmed = []
        if gps_flag is not None:
            available.append("gps")
            if gps_flag:
                alarmed.append("gps")
        if network_flag is not None:
            available.append("network")
            if network_flag:
                alarmed.append("network")

        if not available:
            return FusionResult(ThreatLevel.UNKNOWN, [], True,
                                 "No sensor/network stream available -- cannot assess. "
                                 "Operate under last-known-safe policy.",
                                 "no modalities available")

        degraded = len(available) < 2
        key = tuple(sorted(alarmed))
        mitigation = _MITIGATIONS.get(key, _MITIGATIONS[("gps", "network")])

        if not alarmed:
            level = ThreatLevel.NORMAL
        elif len(alarmed) == len(available) and len(available) == 2:
            level = ThreatLevel.CONFIRMED
        else:
            level = ThreatLevel.SUSPECTED

        detail = (f"available={available} alarmed={alarmed} "
                  f"{'(single-modality / degraded mode)' if degraded else '(cross-validated)'}")
        return FusionResult(level, alarmed, degraded, mitigation, detail)
