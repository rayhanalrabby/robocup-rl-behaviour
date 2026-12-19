import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import behaviours
from train.experiment import find_run, git_info, parse_env_config, record

p = argparse.ArgumentParser(description="Evaluate scripted policies or a trained run and record the results.")
p.add_argument("--behaviour", default="keeper")
p.add_argument("--scripted", action="store_true", help="evaluate all scripted policies for this behaviour")
p.add_argument("--run", help="trained run to evaluate: 'latest' or part of the run folder name")
p.add_argument("--record", action="store_true", help="also add the results to experiments.csv")
p.add_argument("--env-config", default=None, help="env settings, e.g. \"max_passes=3\"; a trained run uses its own settings unless this is given")
p.add_argument("--episodes", type=int, default=None, help="fewer episodes for a quick test, the default is the full set")
args = p.parse_args()

behaviour = behaviours.load(args.behaviour)
env_config = parse_env_config(args.env_config)


def run_eval(policy, config):
    """Evaluate with env settings only if there are any (older behaviours take none)."""
    options = {"env_config": config} if config else {}
    if args.episodes:
        options["episodes"] = args.episodes
    return behaviour.evaluate(policy, **options)


commit, dirty = git_info()
stamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")

if args.scripted:
    for name, policy in behaviour.SCRIPTED.items():
        results = run_eval(policy, env_config)
        print(f"{name:<10}", json.dumps(results))
        if args.record:
            record({"run_id": f"{stamp}_{args.behaviour}_scripted_{name}", "date": stamp, "behaviour": args.behaviour,
                    "policy": f"scripted_{name}", "name": name, "seed": "", "git_commit": commit, "git_dirty": dirty,
                    "env_config": json.dumps(env_config), **results})

if args.run:
    from stable_baselines3 import PPO
    run_dir = find_run(args.run)
    model = PPO.load(run_dir / "model.zip")
    config = env_config or json.loads((run_dir / "config.json").read_text()).get("env_config", {})
    results = run_eval(lambda obs: model.predict(obs, deterministic=True)[0], config)
    print(f"{run_dir.name}", json.dumps(results))
    if args.record:
        record({"run_id": f"{stamp}_{args.behaviour}_eval_{run_dir.name}", "date": stamp, "behaviour": args.behaviour,
                "policy": "ppo", "name": f"re-evaluation of {run_dir.name}", "seed": "", "git_commit": commit, "git_dirty": dirty,
                "env_config": json.dumps(config), **results})

if not args.scripted and not args.run:
    print("Nothing to do: add --scripted and/or --run latest")
