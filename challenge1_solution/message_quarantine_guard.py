"""
The concrete, testable mitigation mechanism for a network-burst alarm --
closes the "mitigation is just a label" gap for the injection-attack side
(see dead_reckoning.py for the equivalent on the jamming side).

Ground truth check first: in wp7's labeled packets, attack-labeled rows are
overwhelmingly one message type -- MsgID 253 (MAVLink STATUSTEXT) appears
350 times under Label==1 versus being effectively absent from normal
traffic; every other MsgID appears exactly 17 times in both, which is
background traffic that happens to sit inside the labeled attack time
window, not the injection itself. So the real attack here is a flood of one
specific message type, not "commands" in general -- and the right
mitigation is a precisely targeted quarantine of THAT message type, not a
blanket block of all traffic (which would just be a self-inflicted denial
of service on legitimate messages).

Mechanism: while a window is in the MITIGATING state because the burst
detector fired on message type X, this guard passes through only the first
`normal_rate` packets of type X in that window (normal_rate = the burst
detector's own calibrated normal-window count) and quarantines (drops) the
rest. Every other message type passes through untouched.
"""
from dataclasses import dataclass
from typing import List, Optional

import pandas as pd


@dataclass
class GuardResult:
    total_packets: int
    quarantined_packets: int
    quarantined_true_attack: int
    quarantined_false_positive: int
    passed_true_attack: int
    normal_traffic_untouched: int


def apply_quarantine(packet_df: pd.DataFrame, window_size: int, overlap: int,
                      flagged_windows: List[int], normal_rate: int,
                      msgid_col: str = "MsgID", label_col: str = "Label") -> GuardResult:
    """
    packet_df: full ordered packet stream for one mission (must include the
        real Label column -- used ONLY to score the guard's effectiveness
        after the fact, never to decide what to quarantine).
    flagged_windows: window indices the burst detector alarmed on (i.e. the
        MITIGATING windows).
    normal_rate: the burst detector's calibrated normal per-window repeat
        count (the same threshold basis network_detector.py already uses).
    """
    stride = window_size - overlap
    quarantined_mask = pd.Series(False, index=packet_df.index)

    for w in flagged_windows:
        start = w * stride
        end = start + window_size
        window = packet_df.iloc[start:end]
        if window.empty:
            continue
        offending_msgid = window[msgid_col].value_counts().idxmax()
        offending_rows = window[window[msgid_col] == offending_msgid]
        # keep the first `normal_rate` packets of the offending type, quarantine the rest
        to_quarantine = offending_rows.iloc[normal_rate:]
        quarantined_mask.loc[to_quarantine.index] = True

    quarantined = packet_df[quarantined_mask]
    passed = packet_df[~quarantined_mask]
    true_attack = packet_df[label_col] == 1

    return GuardResult(
        total_packets=len(packet_df),
        quarantined_packets=int(quarantined_mask.sum()),
        quarantined_true_attack=int((quarantined_mask & true_attack).sum()),
        quarantined_false_positive=int((quarantined_mask & ~true_attack).sum()),
        passed_true_attack=int((~quarantined_mask & true_attack).sum()),
        normal_traffic_untouched=int((~quarantined_mask & ~true_attack).sum()),
    )
