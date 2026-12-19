"""Pictures of the K1 goalkeeper stopping the same shot, in the plain look and the K1 look.

python -m sim.goalie_pictures folder
"""
import os
import sys
from pathlib import Path

if sys.platform == "linux":
    os.environ.setdefault("MUJOCO_GL", "egl")

import matplotlib.pyplot as plt
import mujoco
import numpy as np

from behaviours.goalie_k1 import ENV, SCRIPTED
from sim.views import set_view

SIZE = (1600, 1000)
SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 10_004  # this shot is saved
VIEWS = {"5": "goal", "7": "close_up"}


def pictures(folder, look):
    """Play one episode and draw it when the ball is about 0.8 m from the goalkeeper."""
    env = ENV(look=look)
    env.model.vis.global_.offwidth, env.model.vis.global_.offheight = SIZE
    camera, options, saved = mujoco.MjvCamera(), mujoco.MjvOption(), []
    options.geomgroup[3] = 0
    with mujoco.Renderer(env.model, SIZE[1], SIZE[0]) as renderer:
        def frame():
            ball, _ = env._ball()
            if saved or env.phase != "shot" or np.linalg.norm(ball - env._keeper()[0]) > 0.8:
                return
            for key, name in VIEWS.items():
                set_view(camera, key)
                renderer.update_scene(env.data, camera, options)
                saved.append(Path(folder) / f"goalie_{look}_{name}.png")
                plt.imsave(saved[-1], renderer.render())
        env.on_frame = frame
        obs, _ = env.reset(seed=SEED)
        done = False
        while not done:
            obs, _, terminated, truncated, info = env.step(SCRIPTED["intercept"](obs))
            done = terminated or truncated
    print(look, info["outcome"], *saved)


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else "goalie_pictures"
    Path(target).mkdir(parents=True, exist_ok=True)
    for look in ("plain", "k1"):
        pictures(target, look)
