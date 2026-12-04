"""
Mission-plan deviation detector -- checks reported GPS position against the
PLANNED ROUTE (simulations/missions/mission_2_wp_23.waypoints), not against
recent sensor history the way every other detector in this project does.

WHY THIS IS A DIFFERENT MECHANISM AGAIN (not a third copy of the same idea)
----------------------------------------------------------------------------
GRU and the CUSUM dead-reckoning detector are both LOCAL-CONSISTENCY checks:
GRU compares against a recent window, CUSUM re-anchors from the most recent
GPS fix every 2s. Both were shown (eval_gru_vs_lstm.py, eval_dead_reckoning_
cusum.py) to have a real floor: a slow/small-enough drift evades both,
because local checks only ever see the LOCAL increment of a drift, not its
accumulated total.

This detector compares against an ABSOLUTE, FIXED reference instead -- the
planned route, known before the flight ever starts and never updated from
GPS. A slow spoof doesn't get quieter to this detector as it goes; the
accumulated offset from the planned corridor only grows, so (unlike GRU and
CUSUM) this detector's sensitivity does not decay with attacker patience.
That is the entire reason to add it, not because it is more accurate in
general.

WHAT IT DOES NOT FIX (stated plainly, same convention as every other
detector in this project)
----------------------------------------------------------------------------
- Needs a known, fixed route. No help at all for dynamic/reactive tasking
  with no pre-planned path to compare against.
- The route file itself becomes a target: nothing here verifies the stored
  mission plan hasn't also been tampered with. An attacker able to spoof
  GPS has no guaranteed inability to also alter the stored plan.
- Calibration tension: real flights deviate from plan somewhat already
  (wind, imprecise tracking, terrain/obstacle avoidance). Too tight a
  corridor false-alarms on ordinary flying; too loose and a careful slow
  drift just stays inside normal piloting slop.
- Inherently slow to matter for a genuinely tiny drift: the accumulated
  offset still has to exceed normal corridor noise before it's visible,
  same as every other detector here -- it has a different floor, not zero
  floor.
- Calibrated on the TRAINING mission's own flown path (wp5), which includes
  a real waypoint-injection attack partway through; robust (median/MAD)
  statistics are used specifically so that one contaminated stretch doesn't
  dominate the "normal deviation" estimate, but it is not purged out
  explicitly -- noted here rather than silently assumed clean.
"""
import math
import os
from dataclasses import dataclass, field
from typing import List, Tuple

import numpy as np
import pandas as pd

from dead_reckoning import latlon_to_local_en, EARTH_RADIUS_M  # noqa: F401  (reuse the same projection)

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_THIS_DIR)
DEFAULT_MISSION_PATH = os.path.join(_REPO_ROOT, "simulations", "missions", "mission_2_wp_23.waypoints")


def load_mission_plan(path: str = DEFAULT_MISSION_PATH) -> List[Tuple[float, float]]:
    """Parse a QGC WPL 110 (.waypoints) file into a list of (lat, lon)
    NAV_WAYPOINT (command 16) points, in sequence order -- the planned
    route as a polyline."""
    waypoints = []
    with open(path) as f:
        lines = f.readlines()
    for line in lines[1:]:  # line 0 is the "QGC WPL 110" header
        parts = line.strip().split("\t")
        if len(parts) < 11:
            continue
        command = int(parts[3])
        if command != 16:  # MAV_CMD_NAV_WAYPOINT only
            continue
        lat, lon = float(parts[8]), float(parts[9])
        waypoints.append((lat, lon))
    return waypoints


def _point_to_segment_dist_m(px, py, ax, ay, bx, by) -> float:
    """Shortest distance from point (px,py) to segment [(ax,ay),(bx,by)], in
    the same local East/North meters frame everything else is projected to."""
    abx, aby = bx - ax, by - ay
    seg_len_sq = abx * abx + aby * aby
    if seg_len_sq < 1e-9:
        return math.hypot(px - ax, py - ay)
    t = ((px - ax) * abx + (py - ay) * aby) / seg_len_sq
    t = max(0.0, min(1.0, t))
    proj_x, proj_y = ax + t * abx, ay + t * aby
    return math.hypot(px - proj_x, py - proj_y)


@dataclass
class DeviationResult:
    deviation_m: np.ndarray
    is_flagged: np.ndarray
    num_points: int
    flagged_indices: List[int] = field(default_factory=list)


class MissionPlanDeviationDetector:
    def __init__(self, k: float = 8.0, mission_path: str = DEFAULT_MISSION_PATH):
        """k=8.0 default: eval_mission_plan_deviation.py's own sweep found
        k=4..6 all leave 2/126 points flagged on held-out CLEAN pre-jam
        data (a real false alarm, not acceptable); k=8 is the smallest
        value that clears it, with huge remaining margin on real attacks
        (65m slow-drift spoof still reaches 47.6m against a 1.19m
        threshold at k=8 -- not a close call)."""
        self.k = k
        self.waypoints_latlon = load_mission_plan(mission_path)
        if len(self.waypoints_latlon) < 2:
            raise ValueError(f"Mission plan at {mission_path} has fewer than 2 waypoints -- nothing to check against.")
        self.ref_lat, self.ref_lon = self.waypoints_latlon[0]
        self.route_en = [latlon_to_local_en(lat, lon, self.ref_lat, self.ref_lon) for lat, lon in self.waypoints_latlon]
        self.calib_median = None
        self.calib_mad = None
        self.threshold = None

    def _deviation_series(self, gps_df: pd.DataFrame) -> np.ndarray:
        """Per-row perpendicular distance from the reported GPS position to
        the nearest leg of the planned route polyline. Degraded (Status<3)
        rows report Lat=Lng=0 ("null island") and are excluded, same
        convention as dead_reckoning.py."""
        good = gps_df[gps_df["Status"] >= 3]
        devs = np.empty(len(good))
        for i, (_, row) in enumerate(good.iterrows()):
            px, py = latlon_to_local_en(row["Lat"], row["Lng"], self.ref_lat, self.ref_lon)
            best = min(
                _point_to_segment_dist_m(px, py, *self.route_en[j], *self.route_en[j + 1])
                for j in range(len(self.route_en) - 1)
            )
            devs[i] = best
        return devs

    def calibrate(self, gps_file: str) -> float:
        df = pd.read_csv(gps_file)
        devs = self._deviation_series(df)
        self.calib_median = float(np.median(devs))
        self.calib_mad = float(np.median(np.abs(devs - self.calib_median))) or 1e-6
        self.threshold = self.calib_median + self.k * 1.4826 * self.calib_mad
        return self.threshold

    def score(self, gps_file: str) -> DeviationResult:
        if self.threshold is None:
            raise RuntimeError("Call calibrate(...) before score(...).")
        df = pd.read_csv(gps_file)
        devs = self._deviation_series(df)
        flagged = devs > self.threshold
        return DeviationResult(
            deviation_m=devs,
            is_flagged=flagged,
            num_points=len(devs),
            flagged_indices=np.where(flagged)[0].tolist(),
        )
