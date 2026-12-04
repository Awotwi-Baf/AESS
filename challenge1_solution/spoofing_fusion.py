"""
Tier-1 fusion for the three GPS-spoofing detectors built this round:
GRU (gps_sensor_validator.py), CUSUM dead-reckoning
(dead_reckoning_cusum_detector.py), and mission-plan deviation
(mission_plan_deviation_detector.py).

WHY A SEPARATE ENGINE FROM fusion.py, NOT A THIRD INPUT BOLTED ONTO IT
-------------------------------------------------------------------------
fusion.py's ThreatFusionEngine combines "gps" and "network" -- two
DIFFERENT ATTACK TYPES (spoofing vs. command-link injection). The three
detectors here are not that: they are three independent OPINIONS ON THE
SAME QUESTION (is GPS being spoofed, right now?). Averaging all five
signals (these three plus jamming plus network) into one flat vote would
blur "two spoofing checks corroborate" together with "jamming fired
instead of spoofing" into a single number that means neither thing.

The intended wiring is two tiers:
  Tier 1 (this file): GRU + CUSUM + mission-plan -> one spoofing verdict
  Tier 2 (fusion.py, unchanged): that spoofing verdict feeds in as the
          existing gps_flag, alongside jamming and network as their own
          separate, parallel alarm sources.

WHY CORROBORATION, NOT A SINGLE "BEST" DETECTOR
-------------------------------------------------------------------------
Each of the three detectors was shown (eval_gru_vs_lstm.py,
eval_dead_reckoning_cusum.py, eval_mission_plan_deviation.py) to have a
different sensitivity floor:
  - GRU/CUSUM: miss a slow/small-enough GPS drift (local-consistency checks)
  - CUSUM: fails independently of GRU (never reads GPS as input)
  - Mission-plan: the only one of the three whose sensitivity does not
    decay with attacker patience (compares against an absolute planned
    route, not recent context)
No single one is "the" spoofing detector; two agreeing is real
corroborating evidence, not two guesses at the same thing.

GRACEFUL DEGRADATION
-------------------------------------------------------------------------
Same principle as fusion.py's own UNKNOWN state: a detector whose input
stream is unavailable (e.g. no mission plan for a reactive-tasking flight)
is passed as None, not False. The verdict degrades instead of silently
assuming "normal."
"""
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional


class SpoofingLevel(Enum):
    NORMAL = "normal"
    SUSPECTED = "suspected"      # exactly one of the available detectors alarms
    CONFIRMED = "confirmed"      # two or more available detectors alarm
    UNKNOWN = "unknown"          # no detector stream available at all


@dataclass
class SpoofingFusionResult:
    level: SpoofingLevel
    available: List[str]
    alarmed: List[str]
    degraded: bool               # fewer than all 3 streams were available
    detail: str


class SpoofingFusionEngine:
    """Stateless per-bin fusion of the three spoofing detectors. Call
    evaluate() once per aligned time bin (see eval_spoofing_fusion.py for
    how the three detectors' different native windowing gets aligned to a
    common bin grid before this is called)."""

    def evaluate(
        self,
        gru_flag: Optional[bool],
        cusum_flag: Optional[bool],
        mission_plan_flag: Optional[bool],
    ) -> SpoofingFusionResult:
        sources = {
            "gru": gru_flag,
            "cusum": cusum_flag,
            "mission_plan": mission_plan_flag,
        }
        available = [name for name, flag in sources.items() if flag is not None]
        alarmed = [name for name in available if sources[name]]

        if not available:
            return SpoofingFusionResult(
                level=SpoofingLevel.UNKNOWN,
                available=[], alarmed=[], degraded=True,
                detail="no spoofing-detector stream available -- cannot assess",
            )

        degraded = len(available) < 3
        if not alarmed:
            level = SpoofingLevel.NORMAL
        elif len(alarmed) >= 2:
            level = SpoofingLevel.CONFIRMED
        else:
            level = SpoofingLevel.SUSPECTED

        detail = (f"available={available} alarmed={alarmed} "
                  f"{'(degraded -- fewer than 3 streams)' if degraded else '(full corroboration)'}")
        return SpoofingFusionResult(level=level, available=available, alarmed=alarmed,
                                     degraded=degraded, detail=detail)
