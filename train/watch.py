import argparse
import json
import sys
import time
from pathlib import Path

import mujoco
import mujoco.viewer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import behaviours
from sim.views import ViewKeys
from train.experiment import find_run, parse_env_config

p = argparse.ArgumentParser(description="Watch a policy in the viewer.")
p.add_argument("policy", help="a scripted policy name (e.g. intercept) or 'ppo'")
p.add_argument("--behaviour", default="keeper")
p.add_argument("--run", default="latest", help="which trained run to load for ppo")
p.add_argument("--episodes", type=int, default=20)
p.add_argument("--env-config", default=None, help="env settings, e.g. \"max_passes=3\"; ppo uses its run's settings unless this is given")
p.add_argument("--look", choices=["plain", "k1"], default="plain", help="k1 shows the K1 meshes, only for goalie_k1")
args = p.parse_args()

behaviour = behaviours.load(args.behaviour)
env_config = parse_env_config(args.env_config)
if args.policy == "ppo":
    from stable_baselines3 import PPO
    run_dir = find_run(args.run)
    print("Loading", run_dir.name)
    model = PPO.load(run_dir / "model.zip")
    env_config = env_config or json.loads((run_dir / "config.json").read_text()).get("env_config", {})
    policy = lambda obs: model.predict(obs, deterministic=True)[0]
else:
    policy = behaviour.SCRIPTED[args.policy]

if args.look == "k1":
    env_config = {**env_config, "look": "k1"}
env = behaviour.ENV(**env_config)
smooth = hasattr(env, "on_frame")  # draws every 20 ms even if the goalie decides less often
keys = ViewKeys()


class Frames:
    """Draws one 20 ms frame and keeps real speed."""
    last = 0.0

    def draw(self):
        keys.keep(viewer)
        viewer.sync()
        time.sleep(max(0.0, 0.02 - (time.time() - self.last)))
        self.last = time.time()


frames = Frames()
with mujoco.viewer.launch_passive(env.model, env.data, show_left_ui=False, show_right_ui=False, key_callback=keys) as viewer:
    # Look from the field towards the goal
    viewer.cam.lookat[:] = [-5.8, 0.0, 0.3]
    viewer.cam.distance = 6.0
    viewer.cam.azimuth = 180
    viewer.cam.elevation = -25
    viewer.opt.geomgroup[3] = 0
    if smooth:
        env.on_frame = frames.draw
    for episode in range(args.episodes):
        obs, _ = env.reset(seed=10_000 + episode)  # episodes not used in evaluation
        done = False
        while not done and viewer.is_running():
            obs, reward, terminated, truncated, info = env.step(policy(obs))
            done = terminated or truncated
            if not smooth:
                frames.draw()
        print(f"episode {episode + 1}: {info['outcome']}")
        time.sleep(0.5)
