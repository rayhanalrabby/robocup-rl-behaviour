"""Short scripted demo of the K1 world: a pass, a shot and a goalkeeper stepping across.

python sim/world_demo.py                    live viewer
python sim/world_demo.py --video demo.mp4   video file (needs ffmpeg)
python sim/world_demo.py --pictures folder  one picture of each view, no window

The robots move with the K1 walk model. There is no leg animation and the two kicks are set by hand:
the kick skill comes in a later step.
"""
import argparse
import os
import subprocess
import sys
import time
from math import atan2, pi
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--video", help="write a video instead of opening the viewer")
parser.add_argument("--plain", action="store_true", help="training look, without the K1 meshes")
parser.add_argument("--pictures", help="save a picture of every view in this folder instead of opening the viewer")
parser.add_argument("--time", type=float, default=1.2, help="moment of the demo for the pictures, in seconds")
args = parser.parse_args()
if (args.video or args.pictures) and sys.platform == "linux":
    os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mujoco

from figures import k1_model
from sim.views import NAMES, ViewKeys, set_view
from world.constants import MAX_SIDEWAYS, MAX_TURN
from world.world import World

START = [(-6.7, -0.15, 0.0), (-4.9, 0.9, 0.0), (-3.2, 1.15, -1.75), (-3.5, -1.0, 2.0)]  # goalkeeper, defender, passer, receiver
BALL = (-3.28, 0.82)
PASS_TIME, SHOT_TIME, DURATION = 0.8, 3.0, 6.0
PASS_SPEED, SHOT_SPEED = 1.17, 3.22  # m/s, two entries of the K1 kick table


def make_world():
    if args.plain or not k1_model.MESHES.exists():
        return World(2, 2)
    from figures.showcase import showcase
    xml, files = showcase(2, 2, centre=(0.5, -4.5), reach=11.0, shadows=8192)
    return World(2, 2, xml=xml, assets=files)


def face(world, i, target):
    """Turn request that points robot i at a field position."""
    position, heading = world.robot(i)
    error = (atan2(target[1] - position[1], target[0] - position[0]) - heading + pi) % (2 * pi) - pi
    return max(-1.0, min(1.0, 2.5 * error / MAX_TURN))


def sidestep(world, i, y):
    return max(-1.0, min(1.0, 3.0 * (y - world.robot(i)[0][1]) / MAX_SIDEWAYS))


def kick(world, target, speed):
    ball, _ = world.ball()
    way = (target[0] - ball[0], target[1] - ball[1])
    length = (way[0] ** 2 + way[1] ** 2) ** 0.5
    world.set_ball(ball, (speed * way[0] / length, speed * way[1] / length))


def requests(world):
    """What each robot asks its walk engine for."""
    ball, velocity = world.ball()
    keeper, _ = world.robot(0)
    crossing = 0.15 * ball[1]
    if velocity[0] < -0.5:  # shot: go to where the ball will cross
        crossing = ball[1] + velocity[1] * (keeper[0] - ball[0]) / velocity[0]
    goal = (-7.0, 0.7)
    aiming = world.data.time > 1.6
    return [(0.0, sidestep(world, 0, crossing), face(world, 0, ball) * 0.3), (0.0, sidestep(world, 1, 0.5 * ball[1] + 0.5), face(world, 1, ball)),
            (0.25 if world.data.time > 1.6 else 0.0, 0.0, face(world, 2, ball)), (0.0, 0.0, face(world, 3, goal if aiming else ball))]


def advance(world, done):
    """One 20 ms step, with the kicks at their fixed times."""
    if not done["pass"] and world.data.time >= PASS_TIME:
        kick(world, (-3.5, -0.65), PASS_SPEED)
        done["pass"] = True
    if not done["shot"] and world.data.time >= SHOT_TIME:
        kick(world, (-7.0, 0.75), SHOT_SPEED)
        done["shot"] = True
    world.step(requests(world))


def broadcast_camera(camera):
    camera.lookat[:] = [-4.9, -0.1, 0.35]
    camera.distance, camera.azimuth, camera.elevation = 5.6, 150, -17


def record(path):
    world, done, size, fps = make_world(), {"pass": False, "shot": False}, (1280, 720), 25
    world.model.vis.global_.offwidth, world.model.vis.global_.offheight = size
    world.reset(START, BALL)
    camera, options = mujoco.MjvCamera(), mujoco.MjvOption()
    broadcast_camera(camera)
    options.geomgroup[3] = 0
    command = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{size[0]}x{size[1]}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", path]
    encoder = subprocess.Popen(command, stdin=subprocess.PIPE)
    with mujoco.Renderer(world.model, size[1], size[0]) as renderer:
        for _ in range(round(DURATION * fps)):
            renderer.update_scene(world.data, camera, options)
            encoder.stdin.write(renderer.render().tobytes())
            for _ in range(2):
                advance(world, done)
    encoder.stdin.close()
    encoder.wait()
    ball, _ = world.ball()
    print(f"saved {path}; ball ends at x = {ball[0]:.2f} m, so it was", "a goal" if ball[0] < -7.0 and abs(ball[1]) < 1.2 else "saved")


def pictures(folder):
    """Every view from sim/views.py at one moment of the demo."""
    import matplotlib.pyplot as plt
    world, done, size = make_world(), {"pass": False, "shot": False}, (1600, 1000)
    world.model.vis.global_.offwidth, world.model.vis.global_.offheight = size
    world.reset(START, BALL)
    while world.data.time < args.time:
        advance(world, done)
    Path(folder).mkdir(parents=True, exist_ok=True)
    camera, options = mujoco.MjvCamera(), mujoco.MjvOption()
    options.geomgroup[3] = 0
    with mujoco.Renderer(world.model, size[1], size[0]) as renderer:
        for key, name in NAMES.items():
            set_view(camera, key, size[0] / size[1])
            renderer.update_scene(world.data, camera, options)
            path = Path(folder) / f"{'plain' if args.plain else 'k1'}_{key}_{name.replace(',', '').replace(' ', '_')}.png"
            plt.imsave(path, renderer.render())
            print("saved", path)


def watch():
    import mujoco.viewer
    world, keys = make_world(), ViewKeys()
    with mujoco.viewer.launch_passive(world.model, world.data, show_left_ui=False, show_right_ui=False, key_callback=keys) as viewer:
        broadcast_camera(viewer.cam)
        viewer.opt.geomgroup[3] = 0
        while viewer.is_running():
            world.reset(START, BALL)
            done = {"pass": False, "shot": False}
            while viewer.is_running() and world.data.time < DURATION:
                start = time.time()
                advance(world, done)
                keys.keep(viewer)
                viewer.sync()
                time.sleep(max(0.0, world.dt - (time.time() - start)))


if __name__ == "__main__":
    record(args.video) if args.video else pictures(args.pictures) if args.pictures else watch()
