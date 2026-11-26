import argparse
import sys
import time
from pathlib import Path

import mujoco
import mujoco.viewer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import behaviours
from train.experiment import find_run

p = argparse.ArgumentParser(description="Watch a policy in the viewer.")
p.add_argument("policy", help="a scripted policy name (e.g. intercept) or 'ppo'")
p.add_argument("--behaviour", default="keeper")
p.add_argument("--run", default="latest", help="which trained run to load for ppo")
p.add_argument("--episodes", type=int, default=20)
args = p.parse_args()

behaviour = behaviours.load(args.behaviour)
if args.policy == "ppo":
    from stable_baselines3 import PPO
    run_dir = find_run(args.run)
    print("Loading", run_dir.name)
    model = PPO.load(run_dir / "model.zip")
    policy = lambda obs: model.predict(obs, deterministic=True)[0]
else:
    policy = behaviour.SCRIPTED[args.policy]

env = behaviour.ENV()
with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
    mujoco.mjv_defaultFreeCamera(env.model, viewer.cam)
    for episode in range(args.episodes):
        obs, _ = env.reset(seed=10_000 + episode)  # episodes not used in evaluation
        done = False
        while not done and viewer.is_running():
            step_start = time.time()
            obs, reward, terminated, truncated, info = env.step(policy(obs))
            done = terminated or truncated
            viewer.sync()
            time.sleep(max(0.0, 0.02 - (time.time() - step_start)))  # real speed: 20 ms per decision
        print(f"episode {episode + 1}: {info['outcome']}")
        time.sleep(0.5)
