import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import SubprocVecEnv

import behaviours
from train.experiment import find_run, new_run, parse_env_config, record


def parse_args():
    p = argparse.ArgumentParser(description="Train a behaviour with PPO and record the run.")
    p.add_argument("--behaviour", default="keeper", help="which behaviour to train, see behaviours/__init__.py")
    p.add_argument("--name", default="run", help="short name for this run, e.g. baseline or ent_coef_test")
    p.add_argument("--notes", default="", help="one line on why you are running this")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=1_000_000, help="total decisions to train for")
    p.add_argument("--n-envs", type=int, default=8, help="environment copies running in parallel")
    p.add_argument("--n-steps", type=int, default=256, help="decisions per copy before each update")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--learning-rate", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.98)
    p.add_argument("--ent-coef", type=float, default=0.0, help="exploration bonus")
    p.add_argument("--log-std-init", type=float, default=-1.0, help="starting randomness of actions")
    p.add_argument("--init-from", default=None, help="continue training an earlier run, e.g. latest or part of its name")
    p.add_argument("--env-config", default="{}", help="env settings, e.g. \"max_passes=3 view_range=null\" or JSON")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    behaviour = behaviours.load(args.behaviour)
    env_config = parse_env_config(args.env_config)
    settings = {k: v for k, v in vars(args).items() if k not in ("behaviour", "name", "seed", "notes", "env_config")}
    settings["env_config"] = env_config
    start_dir = find_run(args.init_from) if args.init_from else None  # find it before the new run folder exists
    if start_dir:
        settings["init_from"] = start_dir.name
    run_dir, info = new_run(args.behaviour, args.name, args.seed, settings, args.notes)
    print("Run folder:", run_dir)

    env = make_vec_env(behaviour.ENV, n_envs=args.n_envs, seed=args.seed, vec_env_cls=SubprocVecEnv, env_kwargs=env_config)
    if start_dir:
        print("Continuing from", start_dir.name)
        model = PPO.load(start_dir / "model.zip", env=env, ent_coef=args.ent_coef, learning_rate=args.learning_rate)
    else:
        model = PPO("MlpPolicy", env, n_steps=args.n_steps, batch_size=args.batch_size, learning_rate=args.learning_rate,
                    gamma=args.gamma, ent_coef=args.ent_coef, policy_kwargs={"log_std_init": args.log_std_init}, seed=args.seed, verbose=1)
    model.set_logger(configure(str(run_dir), ["stdout", "csv"]))  # training table also saved as progress.csv

    start = time.time()
    model.learn(total_timesteps=args.steps)
    train_time = time.time() - start
    model.save(run_dir / "model")
    env.close()

    print("Evaluating...")
    policy = lambda obs: model.predict(obs, deterministic=True)[0]
    results = behaviour.evaluate(policy, env_config=env_config) if env_config else behaviour.evaluate(policy)
    results["train_time_s"] = round(train_time)
    results["fps"] = round(args.steps / train_time)
    (run_dir / "eval.json").write_text(json.dumps(results, indent=2))
    record({**info, "policy": "ppo", **results})
    print(json.dumps(results, indent=2))
    print("Recorded in results/experiments.csv")
