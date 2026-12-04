# -*- coding: utf-8 -*-
"""
End-to-end demo, mirroring the structure of
challenge1_solution/realtime_demo.py: telemetry in, detectors, fusion into
one mitigation decision, printed live -- but running against a Tello
(real or mocked) instead of a SITL-recorded mission.

Usage:
    python realtime_demo_tello.py --mock --scenario sensor_spoof
    python realtime_demo_tello.py --mock --scenario telemetry_dropout
    python realtime_demo_tello.py --real          # needs djitellopy + a real Tello

--mock runs entirely offline against mock_tello_state.py -- no hardware,
no Wi-Fi, no djitellopy required. This is what to run first to see the
detectors work before ever touching a real drone.
"""
import argparse
import time

from state_anomaly_detector import StateAnomalyDetector
from telemetry_dropout_detector import TelemetryDropoutDetector
from mitigation_state_machine import TelloMitigationController


def run_mock(scenario: str, duration_s: float):
    from mock_tello_state import generate_stream

    sensor_detector = StateAnomalyDetector(calibration_window=50)
    dropout_detector = TelemetryDropoutDetector(calibration_window=50)
    mitigation = TelloMitigationController(recovery_clean_samples=20)

    print(f"=== Tello real-time demo (MOCK) -- scenario: {scenario} ===\n")
    n_anomalous = 0
    n_total = 0

    for t, raw, state in generate_stream(duration_s=duration_s, scenario=scenario):
        n_total += 1
        if state is None:
            # a dropped packet -- still tick the dropout detector on wall time
            dr = dropout_detector.on_tick(t)
            is_anom = dr.is_dropout
            reason = f"telemetry dropout ({dr.gap_s:.1f}s gap)" if is_anom else ''
        else:
            dropout_detector.on_sample(t)
            ar = sensor_detector.check(state)
            is_anom = ar.is_anomalous
            reason = ''
            if ar.zscore_flag:
                reason = f"{ar.max_feature} z={ar.max_zscore:.1f}"
            elif ar.fusion_flag:
                reason = f"tof/h mismatch={ar.tof_h_residual:.1f}cm"

        decision = mitigation.update(is_anom, reason, now=t)
        if is_anom:
            n_anomalous += 1

        if decision.action != 'none' or (n_total % 20 == 0):
            print(f"t={t:6.1f}s  state={decision.state.value:11s}  "
                  f"action={decision.action:5s}  {decision.reason}")

        if decision.action == 'land':
            print(f"\n!!! Escalated mitigation at t={t:.1f}s: would command LAND on real hardware.")
            break

    print(f"\n{n_total} samples processed, {n_anomalous} flagged anomalous "
          f"({100*n_anomalous/max(n_total,1):.1f}%)")


def run_real(max_duration_s: float, min_battery: int):
    """Connects to a real Tello over Wi-Fi, takes off, and holds a hover
    while the detection/mitigation loop runs. Requires djitellopy and the
    controlling machine's Wi-Fi already associated with the Tello's AP."""
    try:
        from djitellopy import Tello
    except ImportError:
        raise SystemExit(
            "djitellopy is required for --real mode: pip install djitellopy"
        )
    from tello_state import parse_state_string

    tello = Tello()
    tello.connect()
    battery = tello.get_battery()
    print(f"Connected. Battery: {battery}%")
    if battery < min_battery:
        raise SystemExit(
            f"Battery too low to fly ({battery}% < {min_battery}%). "
            f"Charge the drone or pass --min-battery to override."
        )

    print("Taking off...")
    tello.takeoff()
    print("Airborne -- settling for 2s before calibration...\n")
    time.sleep(2.0)

    sensor_detector = StateAnomalyDetector(calibration_window=50)
    dropout_detector = TelemetryDropoutDetector(calibration_window=50)
    mitigation = TelloMitigationController(recovery_clean_samples=20)

    print("=== Tello real-time demo (REAL HARDWARE) ===")
    print(f"Calibrating on live telemetry, then holding hover for up to "
          f"{max_duration_s:.0f}s (auto-land at the end)...\n")

    t0 = time.time()
    try:
        while True:
            if time.time() - t0 > max_duration_s:
                print(f"\nReached --max-duration ({max_duration_s:.0f}s): landing.")
                tello.land()
                break
            raw_state = tello.get_current_state()
            # djitellopy parses this itself; re-serialize is unnecessary --
            # build a TelloState directly from its dict instead:
            from tello_state import TelloState
            state = TelloState(recv_time=time.time(), **{
                k: float(v) for k, v in raw_state.items()
                if k in TelloState.FEATURE_NAMES or k in ('bat', 'templ', 'temph', 'time')
            })

            t = state.recv_time - t0
            dropout_detector.on_sample(state.recv_time)
            ar = sensor_detector.check(state)
            reason = ''
            if ar.zscore_flag:
                reason = f"{ar.max_feature} z={ar.max_zscore:.1f}"
            elif ar.fusion_flag:
                reason = f"tof/h mismatch={ar.tof_h_residual:.1f}cm"

            decision = mitigation.update(ar.is_anomalous, reason, now=state.recv_time)
            print(f"t={t:6.1f}s  state={decision.state.value:11s}  "
                  f"action={decision.action:5s}  {decision.reason}")

            if decision.action == 'hover':
                tello.send_rc_control(0, 0, 0, 0)
            elif decision.action == 'land':
                print("!!! Escalated mitigation: landing.")
                tello.land()
                break

            time.sleep(0.1)  # ~10Hz, matching the Tello's own state broadcast rate
    except KeyboardInterrupt:
        print("\nInterrupted -- landing for safety.")
        tello.land()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mock', action='store_true', help='run against synthetic telemetry (no hardware)')
    parser.add_argument('--real', action='store_true', help='connect to a real Tello via djitellopy')
    parser.add_argument('--scenario', default='sensor_spoof',
                         choices=['normal', 'sensor_spoof', 'telemetry_dropout'],
                         help='mock-mode only: which attack to simulate')
    parser.add_argument('--duration', type=float, default=60.0, help='mock-mode run length, seconds')
    parser.add_argument('--max-duration', type=float, default=30.0,
                         help='real-mode only: auto-land after this many seconds airborne')
    parser.add_argument('--min-battery', type=int, default=20,
                         help='real-mode only: abort takeoff if battery is below this percent')
    args = parser.parse_args()

    if args.real:
        run_real(args.max_duration, args.min_battery)
    else:
        run_mock(args.scenario, args.duration)
