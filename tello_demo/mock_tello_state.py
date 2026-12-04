# -*- coding: utf-8 -*-
"""
Synthetic Tello state-telemetry generator, for developing and smoke-testing
the detectors in this folder WITHOUT physical hardware.

Generates the same raw state-string format the real Tello broadcasts (so
it round-trips through tello_state.parse_state_string exactly like a real
UDP packet would), across three injectable scenarios:

  - 'normal'          : stable hover with small sensor noise
  - 'sensor_spoof'     : IMU/velocity telemetry gradually drifts away from
                         true motion (Tello analogue of GNSS spoofing --
                         the reported state is plausible but wrong)
  - 'telemetry_dropout': the state stream stops updating entirely for a
                         window (Tello analogue of GPS jamming -- signal
                         denial, not deception)

Run directly to print a short demo sequence; import generate_stream() to
drive the detectors programmatically.
"""
import math
import random
import time

from tello_state import TelloState, parse_state_string

HZ = 10.0  # Tello broadcasts state at ~10Hz


def _make_state_string(t, pitch, roll, yaw, vgx, vgy, vgz, tof, h, baro,
                        agx, agy, agz, bat=80, templ=60, temph=65):
    return (
        f"pitch:{pitch:.0f};roll:{roll:.0f};yaw:{yaw:.0f};"
        f"vgx:{vgx:.0f};vgy:{vgy:.0f};vgz:{vgz:.0f};"
        f"templ:{templ:.0f};temph:{temph:.0f};tof:{tof:.0f};h:{h:.0f};"
        f"bat:{bat:.0f};baro:{baro:.2f};time:{t:.0f};"
        f"agx:{agx:.2f};agy:{agy:.2f};agz:{agz:.2f};\r\n"
    )


def generate_stream(duration_s=60.0, hz=HZ, scenario='normal',
                     attack_start_s=None, attack_end_s=None, seed=42):
    """Yield (elapsed_seconds, raw_state_string, TelloState) tuples.

    scenario: 'normal' | 'sensor_spoof' | 'telemetry_dropout'
    attack_start_s/attack_end_s: window within which the attack is active
        (ignored for scenario='normal'). Defaults to the middle third of
        the run.
    """
    rng = random.Random(seed)
    n = int(duration_s * hz)
    if attack_start_s is None:
        attack_start_s = duration_s / 3
    if attack_end_s is None:
        attack_end_s = 2 * duration_s / 3

    true_h = 100.0       # cm, hovering at 1m
    true_baro = 120.0    # m local pressure altitude
    drift_accum = 0.0

    for i in range(n):
        t = i / hz
        in_attack = attack_start_s <= t <= attack_end_s

        # ground-truth-ish stable hover with small natural noise
        pitch = rng.uniform(-1, 1)
        roll = rng.uniform(-1, 1)
        yaw = rng.uniform(-2, 2)
        vgx = rng.uniform(-3, 3)
        vgy = rng.uniform(-3, 3)
        vgz = rng.uniform(-2, 2)
        tof = true_h + rng.uniform(-2, 2)
        h = true_h + rng.uniform(-2, 2)
        baro = true_baro + rng.uniform(-0.05, 0.05)
        agx = rng.uniform(-15, 15)
        agy = rng.uniform(-15, 15)
        agz = -1000 + rng.uniform(-10, 10)

        raw = None  # set below unless dropped

        if scenario == 'sensor_spoof' and in_attack:
            # gradually drift reported height/baro away from true value,
            # while velocity stays "plausible" -- the deceptive case
            drift_accum += 3.0 / hz  # +3 cm/s drift onset
            h = true_h + drift_accum + rng.uniform(-2, 2)
            baro = true_baro + drift_accum / 100.0 + rng.uniform(-0.05, 0.05)
            tof = true_h + rng.uniform(-2, 2)  # ToF still sees the truth!
            # (the ToF/height mismatch is exactly what a residual check
            # should be able to catch -- fusion inconsistency, same idea
            # as the original GPS/EKF innovation check)

        if scenario == 'telemetry_dropout' and in_attack:
            raw = None
            state = None
            yield t, raw, state
            continue

        raw = _make_state_string(t, pitch, roll, yaw, vgx, vgy, vgz,
                                  tof, h, baro, agx, agy, agz)
        state = parse_state_string(raw, recv_time=time.time())
        yield t, raw, state


if __name__ == '__main__':
    print("Demo: 6s of normal telemetry from the mock generator\n")
    for t, raw, state in generate_stream(duration_s=6.0, scenario='normal'):
        print(f"t={t:5.1f}  {raw.strip()}")
