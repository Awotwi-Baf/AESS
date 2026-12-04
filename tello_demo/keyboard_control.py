# -*- coding: utf-8 -*-
"""
Manual keyboard control for a real DJI Tello -- a hardware sanity check to
actually fly it directly, before wiring it into the detection/mitigation
pipeline in realtime_demo_tello.py.

Requires:
    pip install djitellopy pygame opencv-python

Usage:
    python keyboard_control.py
    python keyboard_control.py --speed 30 --min-battery 30

Controls (the video window must have focus):
    T            takeoff
    L            land
    W / S        forward / backward
    A / D        strafe left / right
    UP / DOWN    ascend / descend
    LEFT / RIGHT yaw left / yaw right
    SPACE        EMERGENCY STOP -- cuts motors instantly, drone drops.
                 Only for a genuine emergency, never for a normal landing.
    ESC          land (if flying) and quit
"""
import argparse
import sys

import numpy as np
import pygame
from djitellopy import Tello

WINDOW_SIZE = (960, 720)
FPS = 30
HUD_COLOR = (60, 255, 120)


class KeyboardControl:
    def __init__(self, speed: int, min_battery: int):
        self.speed = speed
        self.min_battery = min_battery

        pygame.init()
        pygame.display.set_caption('Tello keyboard control -- ESC to land & quit')
        self.screen = pygame.display.set_mode(WINDOW_SIZE)
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont('consolas', 18)

        self.tello = Tello()
        self.tello.connect()
        battery = self.tello.get_battery()
        print(f"Connected. Battery: {battery}%")
        if battery < self.min_battery:
            raise SystemExit(
                f"Battery too low to fly ({battery}% < {self.min_battery}%). "
                f"Charge the drone or pass --min-battery to override."
            )

        self.tello.streamon()
        self.frame_read = self.tello.get_frame_read()

        self.left_right = 0
        self.for_back = 0
        self.up_down = 0
        self.yaw = 0
        self.flying = False
        self.should_stop = False

    def run(self):
        print(__doc__)
        try:
            while not self.should_stop:
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        self.should_stop = True
                    elif event.type == pygame.KEYDOWN:
                        self._on_key_down(event.key)
                    elif event.type == pygame.KEYUP:
                        self._on_key_up(event.key)

                if self.flying:
                    self.tello.send_rc_control(
                        self.left_right, self.for_back, self.up_down, self.yaw)

                self._render()
                self.clock.tick(FPS)
        finally:
            self._shutdown()

    def _on_key_down(self, key):
        if key == pygame.K_t:
            self._takeoff()
        elif key == pygame.K_l:
            self._land()
        elif key == pygame.K_SPACE:
            print("!!! EMERGENCY STOP -- cutting motors.")
            self.tello.emergency()
            self.flying = False
        elif key == pygame.K_ESCAPE:
            self.should_stop = True
        elif key == pygame.K_w:
            self.for_back = self.speed
        elif key == pygame.K_s:
            self.for_back = -self.speed
        elif key == pygame.K_a:
            self.left_right = -self.speed
        elif key == pygame.K_d:
            self.left_right = self.speed
        elif key == pygame.K_UP:
            self.up_down = self.speed
        elif key == pygame.K_DOWN:
            self.up_down = -self.speed
        elif key == pygame.K_LEFT:
            self.yaw = -self.speed
        elif key == pygame.K_RIGHT:
            self.yaw = self.speed

    def _on_key_up(self, key):
        if key in (pygame.K_w, pygame.K_s):
            self.for_back = 0
        elif key in (pygame.K_a, pygame.K_d):
            self.left_right = 0
        elif key in (pygame.K_UP, pygame.K_DOWN):
            self.up_down = 0
        elif key in (pygame.K_LEFT, pygame.K_RIGHT):
            self.yaw = 0

    def _takeoff(self):
        if self.flying:
            return
        battery = self.tello.get_battery()
        if battery < self.min_battery:
            print(f"Refusing takeoff: battery {battery}% < {self.min_battery}%")
            return
        print("Taking off...")
        self.tello.takeoff()
        self.flying = True

    def _land(self):
        if not self.flying:
            return
        print("Landing...")
        self.tello.land()
        self.flying = False

    def _render(self):
        frame = self.frame_read.frame
        if frame is not None:
            import cv2
            frame = cv2.resize(frame, WINDOW_SIZE)
            frame = np.rot90(frame)
            frame = np.flipud(frame)
            surface = pygame.surfarray.make_surface(frame)
            self.screen.blit(surface, (0, 0))

        state = 'FLYING' if self.flying else 'LANDED'
        hud = (f"battery={self.tello.get_battery()}%  state={state}  "
               f"h={self.tello.get_height()}cm  speed={self.speed}  "
               f"(T=takeoff L=land SPACE=emergency ESC=quit)")
        text = self.font.render(hud, True, HUD_COLOR)
        self.screen.blit(text, (10, 10))
        pygame.display.update()

    def _shutdown(self):
        if self.flying:
            print("Landing before exit...")
            try:
                self.tello.land()
            except Exception as e:
                print(f"Landing failed ({e}) -- sending emergency stop.")
                self.tello.emergency()
        try:
            self.tello.streamoff()
        except Exception:
            pass
        pygame.quit()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--speed', type=int, default=40,
                         help='RC control speed, 10-100 (default: 40)')
    parser.add_argument('--min-battery', type=int, default=20,
                         help='refuse takeoff below this battery percent (default: 20)')
    args = parser.parse_args()

    if not 10 <= args.speed <= 100:
        sys.exit('--speed must be between 10 and 100')

    KeyboardControl(args.speed, args.min_battery).run()
