# -*- coding: utf-8 -*-
"""
Tello adaptation of challenge1_solution/mitigation_controller.py and
dead_reckoning.py.

WHAT'S PRESERVED
----------------
The NORMAL -> MITIGATING -> RECOVERING state machine and its recovery
hysteresis (don't drop mitigation the instant a detector goes quiet --
require a clean run first) transfer unchanged; that logic has nothing
GPS-specific in it.

WHAT'S DIFFERENT: THE MITIGATION ACTION ITSELF
------------------------------------------------
The original's dead_reckoning.py bridges a GPS outage with short-horizon
IMU integration, because ArduPilot has a GPS-denied navigation mode to
fall into. The Tello firmware has no such mode exposed over the SDK, and
with no GPS there is no "return to a saved home coordinate" available
either. The safe fallback this platform actually supports is the one DJI
firmware itself uses on real signal loss: STOP AND HOVER IN PLACE (zero
out RC input) or, if the anomaly persists, LAND immediately rather than
attempt any further autonomous navigation. That is what MITIGATING
enters here, and it is a materially more conservative action than the
original's -- the tradeoff for having a much smaller sensor suite to
reason from.
"""
import time
from dataclasses import dataclass
from enum import Enum


class MitigationState(Enum):
    NORMAL = 'NORMAL'
    MITIGATING = 'MITIGATING'
    RECOVERING = 'RECOVERING'


@dataclass
class MitigationDecision:
    state: MitigationState
    action: str          # 'none' | 'hover' | 'land'
    reason: str


class TelloMitigationController:
    def __init__(self, recovery_clean_samples=30, escalate_after_s=5.0):
        """
        recovery_clean_samples: consecutive clean detector reads required
            before leaving MITIGATING (the hysteresis the original uses).
        escalate_after_s: if MITIGATING persists this long without
            clearing, escalate from 'hover' to 'land' -- don't hover
            indefinitely on a real, ongoing attack.
        """
        self.recovery_clean_samples = recovery_clean_samples
        self.escalate_after_s = escalate_after_s
        self.state = MitigationState.NORMAL
        self._clean_streak = 0
        self._mitigating_since = None

    def update(self, is_anomalous: bool, reason: str = '', now=None) -> MitigationDecision:
        if now is None:
            now = time.time()

        if self.state == MitigationState.NORMAL:
            if is_anomalous:
                self.state = MitigationState.MITIGATING
                self._mitigating_since = now
                self._clean_streak = 0
                return MitigationDecision(self.state, 'hover', reason or 'anomaly detected')
            return MitigationDecision(self.state, 'none', '')

        if self.state == MitigationState.MITIGATING:
            elapsed = now - self._mitigating_since
            if is_anomalous:
                self._clean_streak = 0
                if elapsed > self.escalate_after_s:
                    return MitigationDecision(self.state, 'land',
                                               f'anomaly persisted {elapsed:.1f}s, escalating')
                return MitigationDecision(self.state, 'hover', reason or 'anomaly ongoing')
            self._clean_streak += 1
            if self._clean_streak >= self.recovery_clean_samples:
                self.state = MitigationState.RECOVERING
                return MitigationDecision(self.state, 'hover', 'entering recovery hold')
            return MitigationDecision(self.state, 'hover', 'awaiting clean streak')

        if self.state == MitigationState.RECOVERING:
            if is_anomalous:
                self.state = MitigationState.MITIGATING
                self._mitigating_since = now
                self._clean_streak = 0
                return MitigationDecision(self.state, 'hover', 'anomaly recurred during recovery')
            self.state = MitigationState.NORMAL
            return MitigationDecision(self.state, 'none', 'recovered')

        raise AssertionError('unreachable')
