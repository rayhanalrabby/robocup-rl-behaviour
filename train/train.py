import argparse
import inspect
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import SubprocVecEnv

import behaviours
from train.experiment import find_run, new_run, parse_env_config, record
from train.policy import ScaleInputs

PRACTICE_SEED = 1_000_000  # shots used to pick the best version during training, never the 1,000 test shots
PRACTICE_EPISODES = 500


class KeepBest(BaseCallback):
    """Every so often, measure the save rate on the practice shots and keep the best version."""

    def __init__(self, behaviour, env_config, every, run_dir):
        super().__init__()
        self.behaviour, self.env_config, self.every, self.run_dir = behaviour, env_config, every, run_dir
        self.best, self.best_step, self.last = -1.0, 0, 0

    def check(self):
        policy = lambda obs: self.model.predict(obs, deterministic=True)[0]
        rate = self.behaviour.evaluate(policy, PRACTICE_EPISODES, self.env_config, first_seed=PRACTICE_SEED)["save_rate"]
        self.last = self.num_timesteps
        if rate > self.best:
            self.best, self.best_step = rate, self.num_timesteps
            self.model.save(self.run_dir / "model")
        with (self.run_dir / "practice.csv").open("a") as f:
            f.write(f"{self.num_timesteps},{rate}\n")
        print(f"PRACTICE after {self.num_timesteps:,} decisions: {rate:.1%} saved (best {self.best:.1%} at {self.best_step:,})", flush=True)

    def _on_training_start(self):
        for name, policy in getattr(self.behaviour, "SCRIPTED", {}).items():  # what the practice numbers should beat
            rate = self.behaviour.evaluate(policy, PRACTICE_EPISODES, self.env_config, first_seed=PRACTICE_SEED)["save_rate"]
            print(f"TO BEAT on the practice shots: {name} {rate:.1%}", flush=True)

    def _on_step(self):
        return True

    def _on_rollout_start(self):
        if self.num_timesteps - self.last >= self.every:
            self.check()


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
    p.add_argument("--lr-end", type=float, default=1.0, help="learning rate at the end, as a share of the start (1 = constant)")
    p.add_argument("--check-every", type=int, default=250_000, help="decisions between practice tests that pick the best version, 0 = off")
    p.add_argument("--device", default="cpu", help="cpu is faster than the graphics card for networks this small")
    behaviour = p.parse_known_args()[0].behaviour
    p.set_defaults(**getattr(behaviours.load(behaviour), "TRAINING", {}))
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    behaviour = behaviours.load(args.behaviour)
    env_config = parse_env_config(args.env_config)
    settings = {k: v for k, v in vars(args).items() if k not in ("behaviour", "name", "seed", "notes", "env_config")}
    settings["env_config"] = env_config
    hint_gamma = {**getattr(sys.modules[behaviour.ENV.__module__], "DEFAULTS", {}), **env_config}.get("shaping_gamma", args.gamma)
    if hint_gamma != args.gamma:
        raise SystemExit(f"--gamma is {args.gamma} but the env's shaping_gamma is {hint_gamma}: they must be the same")
    start_dir = find_run(args.init_from) if args.init_from else None  # find it before the new run folder exists
    if start_dir:
        settings["init_from"] = start_dir.name
    run_dir, info = new_run(args.behaviour, args.name, args.seed, settings, args.notes)
    print("Run folder:", run_dir)

    env = make_vec_env(behaviour.ENV, n_envs=args.n_envs, seed=args.seed, vec_env_cls=SubprocVecEnv, env_kwargs=env_config)
    rate = args.learning_rate
    learning_rate = rate if args.lr_end == 1.0 else lambda left: rate * (args.lr_end + (1.0 - args.lr_end) * left)
    if start_dir:
        print("Continuing from", start_dir.name)
        model = PPO.load(start_dir / "model.zip", env=env, device=args.device, seed=args.seed, ent_coef=args.ent_coef, learning_rate=learning_rate,
                         gamma=args.gamma, n_steps=args.n_steps, batch_size=args.batch_size)
    else:
        network = {"log_std_init": args.log_std_init}
        if hasattr(behaviour, "INPUT_SCALE"):
            network.update(features_extractor_class=ScaleInputs, features_extractor_kwargs={"scale": behaviour.INPUT_SCALE})
        model = PPO("MlpPolicy", env, n_steps=args.n_steps, batch_size=args.batch_size, learning_rate=learning_rate,
                    gamma=args.gamma, ent_coef=args.ent_coef, policy_kwargs=network, seed=args.seed, device=args.device, verbose=1)
    model.set_logger(configure(str(run_dir), ["stdout", "csv"]))  # training table also saved as progress.csv

    start = time.time()
    can_check = args.check_every > 0 and "first_seed" in inspect.signature(behaviour.evaluate).parameters
    keeper = KeepBest(behaviour, env_config, args.check_every, run_dir) if can_check else None
    stopped = False
    try:
        model.learn(total_timesteps=args.steps, callback=keeper)
    except KeyboardInterrupt:
        stopped = True
        print("Stopped early, saving what there is")
    train_time, steps_done = time.time() - start, model.num_timesteps
    if keeper:
        keeper.check()
        model.save(run_dir / "last_model")
        model = PPO.load(run_dir / "model.zip", device=args.device)  # test the best version
    else:
        model.save(run_dir / "model")
    try:
        env.close()
    except (BrokenPipeError, EOFError, ConnectionResetError):
        pass  # the copies also stop on Ctrl + C

    print("Evaluating...")
    policy = lambda obs: model.predict(obs, deterministic=True)[0]
    results = behaviour.evaluate(policy, env_config=env_config) if env_config else behaviour.evaluate(policy)
    results["train_time_s"] = round(train_time)
    results["fps"] = round(steps_done / train_time)
    if keeper:
        results["best_step"], results["practice_save_rate"] = keeper.best_step, keeper.best
    if stopped:
        results["stopped_at"] = steps_done
    (run_dir / "eval.json").write_text(json.dumps(results, indent=2))
    record({**info, "policy": "ppo", **results})
    print(json.dumps(results, indent=2))
    print("Recorded in results/experiments.csv")
