# -*- coding: utf-8 -*-
"""
Fly a Tello through a sequence of waypoints loaded from a CSV file.

The Tello has no GPS (see ../README.md), so there's no such thing as an
absolute lat/lon waypoint here. Each row is a *relative* move -- forward/
right/up displacement in cm from wherever the drone currently is and is
currently facing, executed with go_xyz_speed(), optionally followed by a
relative yaw. That also means a yaw on one leg changes what "forward" means
for every leg after it, same as it would flying it by hand.

CSV columns: x_cm,y_cm,z_cm,speed_cms,yaw_deg[,note]
    x_cm      forward(+)/back(-),   -500..500
    y_cm      right(+)/left(-),     -500..500
    z_cm      up(+)/down(-),        -500..500
    speed_cms travel speed,         10..100
    yaw_deg   rotation after the move, clockwise(+)/counter-clockwise(-)
    note      optional, ignored by the flight logic

Usage:
    python waypoint_mission.py                                    # dry run
    python waypoint_mission.py --mission missions/square_mission.csv --real
"""
import argparse
import csv
import sys
from dataclasses import dataclass

DEFAULT_MISSION = 'missions/square_mission.csv'
DEFAULT_MAX_HEIGHT_CM = 300
# The Tello's own `takeoff` command always rises to about this height on its
# own (SDK 2.0 behavior, not something a waypoint can control) -- used only
# to sanity-check the mission plan before ever leaving the ground. The real
# safety net is the live get_height() check in fly_mission().
ESTIMATED_TAKEOFF_HEIGHT_CM = 80


@dataclass
class Waypoint:
    x: int
    y: int
    z: int
    speed: int
    yaw: int
    note: str


def load_mission(path: str) -> list[Waypoint]:
    waypoints = []
    with open(path, newline='') as f:
        for i, row in enumerate(csv.DictReader(f), start=1):
            try:
                wp = Waypoint(
                    x=int(row['x_cm']), y=int(row['y_cm']), z=int(row['z_cm']),
                    speed=int(row['speed_cms']), yaw=int(row.get('yaw_deg') or 0),
                    note=(row.get('note') or '').strip(),
                )
            except (KeyError, ValueError) as e:
                sys.exit(f"{path}: bad row {i}: {e}")
            _validate(wp, path, i)
            waypoints.append(wp)
    if not waypoints:
        sys.exit(f"{path}: no waypoints found")
    return waypoints


def _validate(wp: Waypoint, path: str, row_num: int):
    if not all(-500 <= v <= 500 for v in (wp.x, wp.y, wp.z)):
        sys.exit(f"{path}: row {row_num}: x/y/z must each be in -500..500")
    if all(-20 <= v <= 20 for v in (wp.x, wp.y, wp.z)):
        sys.exit(
            f"{path}: row {row_num}: x, y, z can't all be within -20..20cm "
            f"at once -- the Tello SDK rejects moves that short as noise"
        )
    if not 10 <= wp.speed <= 100:
        sys.exit(f"{path}: row {row_num}: speed_cms must be in 10..100")
    if not -360 <= wp.yaw <= 360:
        sys.exit(f"{path}: row {row_num}: yaw_deg must be in -360..360")


def build_square_mission(distance_cm: int, speed: int = 40) -> list[Waypoint]:
    """left -> forward -> right -> back, closing back at the start."""
    legs = [
        (0, -distance_cm, 0, 'left'),
        (distance_cm, 0, 0, 'forward'),
        (0, distance_cm, 0, 'right'),
        (-distance_cm, 0, 0, 'back, closes the square'),
    ]
    waypoints = [Waypoint(x=x, y=y, z=z, speed=speed, yaw=0, note=note)
                 for x, y, z, note in legs]
    for i, wp in enumerate(waypoints, start=1):
        _validate(wp, '<--square>', i)
    return waypoints


def prompt_square_distance(default_cm: int = 50) -> int:
    raw = input(f"Square leg distance in cm [{default_cm}]: ").strip()
    if not raw:
        return default_cm
    try:
        return int(raw)
    except ValueError:
        sys.exit(f"Invalid distance: {raw!r}")


def print_plan(waypoints: list[Waypoint]):
    print(f"{len(waypoints)} waypoint(s):")
    for i, wp in enumerate(waypoints, start=1):
        yaw = f", yaw {wp.yaw:+d} deg" if wp.yaw else ""
        note = f"  -- {wp.note}" if wp.note else ""
        print(f"  {i}. go_xyz_speed(x={wp.x}, y={wp.y}, z={wp.z}, "
              f"speed={wp.speed}){yaw}{note}")


def check_planned_height(waypoints: list[Waypoint], max_height_cm: int,
                          target_height_cm: int | None):
    """Reject the mission up front if the estimated altitude ever leaves a
    safe band -- before the drone ever leaves the ground."""
    height = ESTIMATED_TAKEOFF_HEIGHT_CM if target_height_cm is None else target_height_cm
    for i, wp in enumerate(waypoints, start=1):
        height += wp.z
        if height > max_height_cm:
            sys.exit(
                f"Refusing mission: by leg {i} the drone would be an "
                f"estimated ~{height}cm up, above --max-height-cm "
                f"{max_height_cm}. Lower the climb in the mission file or "
                f"raise --max-height-cm if you're sure there's clearance."
            )
        if height < 20:
            sys.exit(
                f"Refusing mission: by leg {i} the drone would be an "
                f"estimated ~{height}cm up -- too close to the ground."
            )


def _height_ok(tello, max_height_cm: int, context: str) -> bool:
    height = tello.get_height()
    print(f"Measured height {context}: {height}cm")
    if height > max_height_cm:
        print(f"ABORT: {height}cm exceeds --max-height-cm {max_height_cm} "
              f"-- landing now.")
        return False
    return True


def fly_mission(waypoints: list[Waypoint], min_battery: int, max_height_cm: int,
                 target_height_cm: int | None):
    import time

    from djitellopy import Tello, TelloException

    tello = Tello()
    tello.connect()
    battery = tello.get_battery()
    print(f"Connected. Battery: {battery}%")
    if battery < min_battery:
        sys.exit(f"Refusing to fly: battery {battery}% < {min_battery}%")

    flying = False
    try:
        print("Taking off...")
        tello.takeoff()
        flying = True

        # The Tello's flight controller needs a moment after takeoff to get
        # a valid IMU/position-hold estimate; movement commands sent too
        # soon fail with 'error No valid imu'.
        print("Settling for 2s before issuing movement commands...")
        time.sleep(2)

        if target_height_cm is not None:
            for attempt in range(1, 4):
                current = tello.get_height()
                delta = target_height_cm - current
                print(f"[climb attempt {attempt}] height {current}cm -> "
                      f"target {target_height_cm}cm (delta {delta:+d}cm)")
                if abs(delta) <= 20:
                    print("Within 20cm of target height -- close enough.")
                    break
                if delta > 0:
                    tello.move_up(min(delta, 500))
                else:
                    tello.move_down(min(-delta, 500))
            else:
                print("Warning: didn't converge on target height after 3 "
                      "attempts -- continuing with the mission anyway.")
            if not _height_ok(tello, max_height_cm, "after climb to target height"):
                tello.land()
                flying = False
                return

        for i, wp in enumerate(waypoints, start=1):
            note = f" ({wp.note})" if wp.note else ""
            print(f"[{i}/{len(waypoints)}] go_xyz_speed"
                  f"({wp.x}, {wp.y}, {wp.z}, {wp.speed}){note}")
            tello.go_xyz_speed(wp.x, wp.y, wp.z, wp.speed)
            if wp.yaw > 0:
                tello.rotate_clockwise(wp.yaw)
            elif wp.yaw < 0:
                tello.rotate_counter_clockwise(-wp.yaw)

            if not _height_ok(tello, max_height_cm, f"after leg {i}"):
                tello.land()
                flying = False
                return

        print("Mission complete.")
    except TelloException as e:
        print(f"Tello SDK error mid-mission: {e} -- aborting and landing.")
    finally:
        if flying:
            print("Landing...")
            try:
                tello.land()
            except Exception as e:
                print(f"Landing failed ({e}) -- sending emergency stop.")
                tello.emergency()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--mission', default=DEFAULT_MISSION,
                         help=f'path to a waypoint CSV (default: {DEFAULT_MISSION})')
    parser.add_argument('--square', action='store_true',
                         help='fly a generated left/forward/right/back square '
                              'instead of loading --mission; leg distance comes '
                              'from --square-distance-cm, or is prompted for '
                              'interactively if that\'s not given')
    parser.add_argument('--square-distance-cm', type=int, default=None,
                         help='leg distance for --square, in cm (skips the '
                              'interactive prompt)')
    parser.add_argument('--real', action='store_true',
                         help='actually connect to a Tello and fly the mission '
                              '(default: dry run, just prints the planned moves)')
    parser.add_argument('--min-battery', type=int, default=20,
                         help='refuse takeoff below this battery percent (default: 20)')
    parser.add_argument('--max-height-cm', type=int, default=DEFAULT_MAX_HEIGHT_CM,
                         help='abort and land if altitude exceeds this, checked '
                              f'against the plan and live sensor data (default: '
                              f'{DEFAULT_MAX_HEIGHT_CM}cm -- lower this for a low-'
                              f'ceiling room)')
    parser.add_argument('--target-height-cm', type=int, default=None,
                         help='after takeoff, climb/descend to reach approximately '
                              'this height above the floor (measured live via the '
                              "Tello's own height sensor) before flying the "
                              "mission's waypoints -- more accurate than baking a "
                              "climb into the CSV, since the takeoff height itself "
                              "varies a bit run to run")
    args = parser.parse_args()

    if args.target_height_cm is not None and args.target_height_cm > args.max_height_cm:
        sys.exit(f"--target-height-cm {args.target_height_cm} is above "
                  f"--max-height-cm {args.max_height_cm}")

    if args.square:
        distance = args.square_distance_cm
        if distance is None:
            distance = prompt_square_distance()
        mission = build_square_mission(distance)
    else:
        mission = load_mission(args.mission)
    print_plan(mission)
    check_planned_height(mission, args.max_height_cm, args.target_height_cm)

    if args.real:
        fly_mission(mission, args.min_battery, args.max_height_cm, args.target_height_cm)
    else:
        print("\nDry run only -- pass --real to actually fly this on a connected Tello.")
