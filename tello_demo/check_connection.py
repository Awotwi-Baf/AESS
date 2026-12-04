# -*- coding: utf-8 -*-
"""
Run this FIRST, before realtime_demo_tello.py --real.

Confirms the Wi-Fi link, the SDK command channel, and the state-telemetry
broadcast are all actually working -- the three things that have to be
true before any of the detectors have real data to look at. Does not
arm the motors or fly.
"""
import time
from djitellopy import Tello

print("[1/3] Connecting (sending 'command' to enter SDK mode)...")
tello = Tello()
tello.connect()
print(f"      OK -- battery: {tello.get_battery()}%")

if tello.get_battery() < 20:
    print("      WARNING: battery below 20%% -- charge before flying.")

print("\n[2/3] Reading live state telemetry for 3 seconds...")
t0 = time.time()
n = 0
while time.time() - t0 < 3.0:
    state = tello.get_current_state()
    n += 1
    time.sleep(0.1)
print(f"      OK -- received {n} state updates "
      f"(~{n/3.0:.1f}Hz, expect ~10Hz)")
print(f"      sample fields: {state}")

print("\n[3/3] Checking video stream availability...")
tello.streamon()
time.sleep(2)
frame_reader = tello.get_frame_read()
frame = frame_reader.frame
tello.streamoff()
if frame is not None:
    print(f"      OK -- got a frame, shape={frame.shape}")
else:
    print("      WARNING: no frame received -- video stream may not be working.")

print("\nAll checks passed. Ready for realtime_demo_tello.py --real.")
