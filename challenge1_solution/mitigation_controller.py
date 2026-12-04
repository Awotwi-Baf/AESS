"""
The piece the original solution was missing: fusion.py only ever LABELED a
verdict ("reject GPS fix", "quarantine link"); nothing tracked STATE over
time or decided when it's safe to stand down. This is a small state machine
with real hysteresis (closes "rapid recovery and continued safe operation"
from the RFP, which the original solution didn't address at all), that
drives the two concrete mitigation mechanisms:
  - message_quarantine_guard.py for network/burst alarms
  - dead_reckoning.py (2s bridge only, then HOLD) for jamming/GPS-loss alarms

States:
  NORMAL      -- no alarm active.
  MITIGATING  -- an alarm is active; the corresponding concrete mitigation
                 (quarantine or dead-reckon-then-hold) is in effect.
  RECOVERING  -- the alarm has cleared, but the controller waits for
                 `recovery_hysteresis` consecutive clean windows before
                 declaring NORMAL again, so a single clean reading right
                 after a real attack doesn't immediately drop the guard
                 (and re-trigger MITIGATING on the very next flicker).
"""
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional


class State(Enum):
    NORMAL = "normal"
    MITIGATING = "mitigating"
    RECOVERING = "recovering"


@dataclass
class Transition:
    bin_idx: int
    from_state: State
    to_state: State
    reason: Optional[str]


@dataclass
class BinRecord:
    bin_idx: int
    state: State
    alarm_type: Optional[str]  # 'network', 'gps_sensor', 'jamming', or None


class MitigationController:
    def __init__(self, recovery_hysteresis: int = 3):
        self.recovery_hysteresis = recovery_hysteresis
        self.state = State.NORMAL
        self._clean_streak = 0
        self.transitions: List[Transition] = []
        self.history: List[BinRecord] = []

    def step(self, bin_idx: int, alarm_type: Optional[str]) -> State:
        prev = self.state
        if alarm_type is not None:
            self._clean_streak = 0
            self.state = State.MITIGATING
        else:
            if self.state == State.MITIGATING:
                self.state = State.RECOVERING
                self._clean_streak = 1
            elif self.state == State.RECOVERING:
                self._clean_streak += 1
                if self._clean_streak >= self.recovery_hysteresis:
                    self.state = State.NORMAL
            # NORMAL with no alarm stays NORMAL

        if self.state != prev:
            self.transitions.append(Transition(bin_idx, prev, self.state, alarm_type))
        self.history.append(BinRecord(bin_idx, self.state, alarm_type))
        return self.state

    def recovery_latencies(self) -> List[int]:
        """Bins spent in RECOVERING before each successful return to NORMAL."""
        latencies = []
        entered_recovering_at = None
        for t in self.transitions:
            if t.to_state == State.RECOVERING:
                entered_recovering_at = t.bin_idx
            elif t.to_state == State.NORMAL and entered_recovering_at is not None:
                latencies.append(t.bin_idx - entered_recovering_at)
                entered_recovering_at = None
        return latencies

    def flap_count(self) -> int:
        """Number of times the controller re-entered MITIGATING directly from RECOVERING (would-be flapping)."""
        return sum(1 for t in self.transitions if t.from_state == State.RECOVERING and t.to_state == State.MITIGATING)
