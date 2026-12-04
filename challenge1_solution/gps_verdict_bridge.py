"""
Bridges Tier-1 spoofing fusion (spoofing_fusion.py: GRU+CUSUM+mission-plan)
and the standalone jamming detector (jamming_detector.py) into the single
`gps_flag` that fusion.py's ThreatFusionEngine (Tier-2/3) was already built
to accept, alongside `network_flag` from network_detector.py.

This is the piece that was missing: fusion.py has had a `gps_flag` slot
since it was written, but nothing upstream of it combined the TWO separate
GPS-side verdicts (spoofing vs. jamming -- different attack types, same
sensor) into one flag. The rule is the same corroboration-by-OR logic used
everywhere else in this project: either sub-system alarming is enough to
alarm the GPS side overall, because they're independent failure modes, not
duplicate opinions (spoofing_fusion.py already makes that argument for its
own three inputs; jamming is a fourth, structurally different one again --
denial, not fabrication).
"""
from typing import Optional

from spoofing_fusion import SpoofingLevel


def to_gps_flag(spoofing_level: Optional[SpoofingLevel], jamming_flag: Optional[bool]) -> Optional[bool]:
    """
    None only when BOTH sub-systems are unavailable -- matches fusion.py's
    own "no modality available" UNKNOWN handling. If either is available,
    the GPS side reports what it knows rather than going silent.
    """
    if spoofing_level is None and jamming_flag is None:
        return None
    spoof_alarm = spoofing_level in (SpoofingLevel.SUSPECTED, SpoofingLevel.CONFIRMED) if spoofing_level is not None else False
    jam_alarm = bool(jamming_flag) if jamming_flag is not None else False
    return spoof_alarm or jam_alarm
