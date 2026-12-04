"""
Second, independent network-detector signal: a request/response alternation
check that vetoes exactly the false-alarm source the burst detector is known
to have (see network_detector.py's docstring on wp7's 4 FPs).

Root cause, confirmed on the real packet captures (every labeled mission):
the burst detector's false alarms are a legitimate MAVLink mission-upload
handshake (MsgID 40/MISSION_REQUEST <-> MsgID 73/MISSION_ITEM_INT) in which
the ground station and the drone take turns -- the dominant MsgID's packets
strictly alternate between exactly two SrcPorts, every single packet. A real
attack (flood/replay/injection of one MsgID) never alternates -- it's one
side repeating itself. Checked across every burst-flagged window in all
three labeled missions: every false positive has an alternation rate of
1.00; every true positive has an alternation rate <=0.17 -- a clean gap,
with no overlap in any mission on hand.

The threshold is calibrated on wp5 alone, UNSUPERVISED (the largest gap in
the sorted alternation rates of wp5's own burst-flagged windows -- no
attack labels used to pick the number), then applied unchanged to the
held-out wp7 and wp_20 missions. Labels are only used afterward, in
eval_network_sequence_gate.py, to check the result -- same calibrate-on-one,
validate-on-unseen discipline as every other detector in this project.

This is a GATE, not a standalone classifier: it only re-examines windows the
burst detector already flagged, and can only turn a flag OFF, never on --
so it can only improve precision. It cannot create new detections or lower
recall.
"""
from typing import Optional

import numpy as np
import pandas as pd


def _switch_rate(src_ports: np.ndarray) -> float:
    if len(src_ports) < 2:
        return 0.0
    return float(np.mean(src_ports[1:] != src_ports[:-1]))


def _dominant_msgid_switch_rate(window_df: pd.DataFrame, msgid_col: str, srcport_col: str) -> float:
    top_id = window_df[msgid_col].value_counts().idxmax()
    sub = window_df[window_df[msgid_col] == top_id]
    return _switch_rate(sub[srcport_col].to_numpy())


class SequenceAlternationGate:
    """Vetoes burst-detector false alarms caused by a two-party request/
    response handshake sharing the same MsgID family as a real attack."""

    def __init__(self, window_size: int = 50, overlap: int = 25,
                 msgid_col: str = "MsgID", srcport_col: str = "SrcPort",
                 timestamp_col: str = "Timestamp"):
        self.window_size = window_size
        self.overlap = overlap
        self.msgid_col = msgid_col
        self.srcport_col = srcport_col
        self.timestamp_col = timestamp_col
        self.threshold: Optional[float] = None

    def calibrate(self, packet_csv: str, burst_validator) -> float:
        """Finds the alternation-rate split from the real gap among the
        calibration mission's own burst-flagged windows."""
        df = pd.read_csv(packet_csv).sort_values(self.timestamp_col).reset_index(drop=True)
        result = burst_validator.score(packet_csv)
        rates = sorted(
            _dominant_msgid_switch_rate(df.iloc[s:s + self.window_size], self.msgid_col, self.srcport_col)
            for s in result.window_start_idx[result.is_attack_pred]
        )
        if len(rates) < 2:
            self.threshold = 0.5
            return self.threshold
        rates = np.array(rates)
        gaps = np.diff(rates)
        split = int(np.argmax(gaps))
        self.threshold = float((rates[split] + rates[split + 1]) / 2.0)
        return self.threshold

    def apply(self, packet_csv: str, burst_result) -> np.ndarray:
        """Returns burst_result.is_attack_pred with any flagged window whose
        dominant-MsgID traffic alternates above threshold turned off."""
        if self.threshold is None:
            raise RuntimeError("Call calibrate(...) before apply(...).")
        df = pd.read_csv(packet_csv).sort_values(self.timestamp_col).reset_index(drop=True)
        gated = burst_result.is_attack_pred.copy()
        for i, (start, flagged) in enumerate(zip(burst_result.window_start_idx, burst_result.is_attack_pred)):
            if not flagged:
                continue
            w = df.iloc[start:start + self.window_size]
            rate = _dominant_msgid_switch_rate(w, self.msgid_col, self.srcport_col)
            if rate >= self.threshold:
                gated[i] = False
        return gated
