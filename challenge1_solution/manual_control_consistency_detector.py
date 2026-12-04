"""
Manual-control consistency detector -- closes the "manual/RC-controlled
flight" gap flagged earlier in this project: mission_plan_deviation_detector.py
needs a known, fixed, pre-planned route, which doesn't exist when a human
is flying reactively. This detector's reference is the PILOT'S OWN STICK
INPUT instead of a pre-planned route -- the one reference signal that's
always available in manual flight and is external to both GPS and IMU.

CORE IDEA
----------------------------------------------------------------------------
At every short window, the RC stick (roll/pitch/throttle/yaw) implies an
intended body-frame motion. Compare that intent against what GPS says
actually happened:
  - stick commands clear directional motion, GPS shows motion elsewhere (or
    none at all) -> GPS is lying about the vehicle's response to a real
    command (spoofing), or the position feed has frozen/dropped out (jamming)
  - stick is at/near neutral (pilot intends to hover), GPS shows real
    displacement anyway -> there is no legitimate explanation for that
    displacement; this is the cleanest, least ambiguous signal this
    detector produces, structurally similar to mission-plan-deviation's
    strength (no gain/inertia model uncertainty -- "should not be moving,
    but is" doesn't depend on how fast the vehicle normally responds)

WHY HEADING COMES FROM THE GYRO, NOT FROM GPS
----------------------------------------------------------------------------
Converting body-frame stick (roll/pitch) into a world-frame expected
direction needs the vehicle's heading. Using GPS-reported heading (GCrs)
for that would make this detector partially dependent on the very channel
it's supposed to be checking -- precisely the coupling that was found,
after the fact, in dead_reckoning_cusum_detector.py (which re-seeds its
velocity direction from GPS Spd/GCrs every step, and was shown to partially
miss a heading spoof as a result). Here, heading is integrated from GyrZ
only, continuously, and never reset from GPS -- this detector is fully
GPS-independent on the "what do we expect" side, by design, informed
directly by that earlier finding.

WHAT THIS DOES NOT FIX, STATED PLAINLY
----------------------------------------------------------------------------
- Near-neutral stick input carries almost no directional information, so a
  slow, small spoof injected WHILE the pilot is already commanding motion in
  roughly the right direction has very little to be caught against -- same
  "different floor, not zero floor" caveat as every other detector here.
- Pure gyro heading integration drifts slowly over time with no GPS
  correction (a deliberate choice, see above) -- fine over a single flight's
  timescale, not validated over arbitrarily long missions.
- Assumes the RC link itself is trustworthy. An attacker able to spoof GPS
  AND fabricate a matching fake RC telemetry stream could defeat this the
  same way a sufficiently coordinated attack can defeat any cross-check --
  not a weakness specific to this detector, but not solved by it either.
- The body-frame response model (gain, lag) is a simple, deliberately rough
  approximation (see manual_control_simulator.py), not fit to any specific
  vehicle's real flight dynamics.
"""
import math
from dataclasses import dataclass, field
from typing import List

import numpy as np
import pandas as pd

EARTH_RADIUS_M = 6371000.0

STEP_S = 2.0
STICK_DEADZONE = 0.15          # |roll|,|pitch| below this = "not commanding direction"
GPS_NOISE_FLOOR_M = 0.6        # displacement below this over one step = "not really moving"
HOVER_PWM = 1500
PWM_RANGE = 500


def _rc_to_cmd(pwm, center=HOVER_PWM, rng=PWM_RANGE):
    return np.clip((pwm - center) / rng, -1.0, 1.0)


def _latlon_to_local_en(lat, lon, ref_lat, ref_lon):
    lat_r, ref_lat_r = math.radians(lat), math.radians(ref_lat)
    dlat = math.radians(lat - ref_lat)
    dlon = math.radians(lon - ref_lon)
    north = dlat * EARTH_RADIUS_M
    east = dlon * EARTH_RADIUS_M * math.cos(ref_lat_r)
    return east, north


@dataclass
class ManualControlResult:
    step_times_s: np.ndarray
    mismatch_score_m: np.ndarray
    is_flagged: np.ndarray
    num_steps: int
    flagged_indices: List[int] = field(default_factory=list)


class ManualControlConsistencyDetector:
    def __init__(self, step_s: float = STEP_S, margin_frac: float = 0.5):
        """Calibration uses worst-observed-clean-case + margin, NOT
        median+k*MAD -- same reason as jamming_detector.py: most windows
        legitimately score exactly 0.0 (stick neutral and vehicle genuinely
        stationary, or stick active and GPS agrees), so the score
        distribution is zero-inflated the same way jamming's per-window
        degraded-row count is; verified directly (median+k*MAD collapsed to
        a ~6e-6 threshold here, flagging 14/44 windows on a genuinely clean
        flight). margin_frac=0.5 is a round, unswept safety margin on top
        of the worst clean score -- not independently tuned for this
        detector, same honest gap as this project's other unswept margins."""
        self.step_s = step_s
        self.margin_frac = margin_frac
        self.calib_median = None
        self.calib_mad = None
        self.calib_max = None
        self.threshold = None

    def _mismatch_scores(self, gps_df: pd.DataFrame, imu_df: pd.DataFrame, rc_df: pd.DataFrame):
        """Returns (scores, t_min_us) -- t_min_us is the first good GPS
        fix's own TimeUS, needed by callers to convert window index -> real
        elapsed time (window i starts at t_min_us + i*step_us, NOT i*step_s
        alone -- a flight's log doesn't start at TimeUS=0, confirmed the
        hard way: a diagnostic script mislabeled a correctly-detected
        freeze-injection window as happening ~18s before the injection,
        purely from dropping this offset when reporting, not a detection bug)."""
        good = gps_df[gps_df["Status"] >= 3].reset_index(drop=True)
        ref_lat, ref_lon = good["Lat"].iloc[0], good["Lng"].iloc[0]
        t_min, t_max = good["TimeUS"].min(), good["TimeUS"].max()
        step_us = int(self.step_s * 1e6)

        # Real vehicles (and this project's own manual_control_simulator.py)
        # coast for a bit after the stick returns to neutral -- momentum
        # doesn't vanish instantly. Treating "stick neutral" as "expect zero
        # velocity RIGHT NOW" flagged that coasting as a false inconsistency
        # (verified: ~1.7-2.6m spurious score on a genuinely clean flight, at
        # the exact windows following a stick-to-neutral transition). Fix:
        # only apply the strict "should be stationary" rule once the stick
        # has been within the deadzone continuously for SETTLE_S -- a
        # documented, deliberately simple assumption about response lag,
        # same spirit as CUSUM's own step_s=2.0 choice, not a precise model.
        # SETTLE_S=6.0: verified empirically against a genuinely clean
        # flight -- 3.0s (~2.5x the simulator's own 1.2s lag constant) still
        # left ~1.3m of real residual coasting velocity visible at the
        # window boundary (flagged as a false inconsistency); 6.0s (~5x)
        # clears it with margin.
        SETTLE_S = 6.0

        rc_times_s = (rc_df["TimeUS"].to_numpy() / 1e6)
        rc_stick_mag = np.hypot(
            np.asarray(_rc_to_cmd(rc_df["C1"].to_numpy())),
            np.asarray(_rc_to_cmd(rc_df["C2"].to_numpy())),
        )
        active_times_s = rc_times_s[rc_stick_mag > STICK_DEADZONE]

        psi = 0.0  # gyro-only heading estimate, radians, never reset from GPS
        last_gyr_t = t_min
        scores = []

        t = t_min
        while t + step_us <= t_max:
            # integrate heading from GyrZ only, up to this step's start
            gyr_win = imu_df[(imu_df["TimeUS"] >= last_gyr_t) & (imu_df["TimeUS"] < t)].sort_values("TimeUS")
            times = gyr_win["TimeUS"].to_numpy() / 1e6
            gz = gyr_win["GyrZ"].to_numpy()
            for i in range(1, len(times)):
                dt = times[i] - times[i - 1]
                if 0 < dt <= 1.0:
                    psi += gz[i] * dt
            last_gyr_t = t

            # average the commanded stick over the FULL window, not a single
            # instant -- GPS displacement below is also integrated over the
            # full window, so a single-point sample taken at the window's
            # start spuriously disagrees with it whenever the stick changes
            # near a window boundary (verified: this was producing ~1.7-2.6m
            # "mismatch" on a genuinely clean flight, purely from sampling
            # mismatch, not any real inconsistency)
            rc_win = rc_df[(rc_df["TimeUS"] >= t) & (rc_df["TimeUS"] < t + step_us)]
            if len(rc_win) == 0:
                rc_win = rc_df.iloc[[(rc_df["TimeUS"] - t).abs().argmin()]]
            roll_cmd = float(_rc_to_cmd(rc_win["C1"]).mean())
            # ArduPilot's real pitch channel is reversed from the naive PWM
            # mapping (standard aviation elevator convention) -- confirmed
            # empirically against a real SITL flight: C2=1800 (high) produced
            # measured GPS displacement BACKWARD (opposite the gyro-tracked
            # nose direction), C2=1200 (low) produced displacement FORWARD.
            # Roll (C1) needed no such flip -- independently verified high
            # C1 produces rightward displacement, confirmed in the same flight.
            pitch_cmd = -float(_rc_to_cmd(rc_win["C2"]).mean())
            stick_mag = math.hypot(roll_cmd, pitch_cmd)

            try:
                before = good[good["TimeUS"] <= t].iloc[-1]
                after = good[good["TimeUS"] >= t + step_us].iloc[0]
            except IndexError:
                t += step_us
                continue

            e0, n0 = _latlon_to_local_en(before["Lat"], before["Lng"], ref_lat, ref_lon)
            e1, n1 = _latlon_to_local_en(after["Lat"], after["Lng"], ref_lat, ref_lon)
            disp_east, disp_north = e1 - e0, n1 - n0
            disp_mag = math.hypot(disp_east, disp_north)

            commanding = stick_mag > STICK_DEADZONE
            moving = disp_mag > GPS_NOISE_FLOOR_M

            if commanding and moving:
                # expected world-frame direction from body-frame stick, rotated by gyro-only heading
                exp_east = pitch_cmd * math.sin(psi) + roll_cmd * math.cos(psi)
                exp_north = pitch_cmd * math.cos(psi) - roll_cmd * math.sin(psi)
                exp_mag = math.hypot(exp_east, exp_north)
                cos_sim = (exp_east * disp_east + exp_north * disp_north) / (exp_mag * disp_mag)
                cos_sim = max(-1.0, min(1.0, cos_sim))
                score = ((1.0 - cos_sim) / 2.0) * disp_mag
            elif commanding and not moving:
                score = stick_mag * 3.0  # commanded clear motion, GPS shows ~nothing -- scaled to be comparable to the other branches' meter units
            elif (not commanding) and moving:
                window_end_s = (t + step_us) / 1e6
                past_active = active_times_s[active_times_s <= window_end_s]
                settled = len(past_active) == 0 or (window_end_s - past_active[-1]) >= SETTLE_S
                score = disp_mag if settled else 0.0  # still coasting from recent stick input -- not evaluated yet
            else:
                score = 0.0

            scores.append(score)
            t += step_us

        return np.array(scores), t_min / 1e6

    def calibrate(self, gps_file: str, imu_file: str, rc_file: str) -> float:
        gps_df, imu_df, rc_df = pd.read_csv(gps_file), pd.read_csv(imu_file), pd.read_csv(rc_file)
        scores, _ = self._mismatch_scores(gps_df, imu_df, rc_df)
        self.calib_median = float(np.median(scores))
        self.calib_mad = float(np.median(np.abs(scores - self.calib_median)))
        self.calib_max = float(scores.max()) if len(scores) else 0.0
        self.threshold = self.calib_max * (1.0 + self.margin_frac)
        return self.threshold

    def score(self, gps_file: str, imu_file: str, rc_file: str) -> ManualControlResult:
        if self.threshold is None:
            raise RuntimeError("Call calibrate(...) before score(...).")
        gps_df, imu_df, rc_df = pd.read_csv(gps_file), pd.read_csv(imu_file), pd.read_csv(rc_file)
        scores, t_min_s = self._mismatch_scores(gps_df, imu_df, rc_df)
        flagged = scores > self.threshold
        return ManualControlResult(
            step_times_s=t_min_s + np.arange(len(scores)) * self.step_s,
            mismatch_score_m=scores,
            is_flagged=flagged,
            num_steps=len(scores),
            flagged_indices=np.where(flagged)[0].tolist(),
        )
