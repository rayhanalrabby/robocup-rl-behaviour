import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import behaviours
from train.experiment import find_run, git_info, record

p = argparse.ArgumentParser(description="Evaluate scripted policies or a trained run and record the results.")
p.add_argument("--behaviour", default="keeper")
p.add_argument("--scripted", action="store_true", help="evaluate all scripted policies for this behaviour")
p.add_argument("--run", help="trained run to evaluate: 'latest' or part of the run folder name")
p.add_argument("--record", action="store_true", help="also add the results to experiments.csv")
args = p.parse_args()

behaviour = behaviours.load(args.behaviour)
commit, dirty = git_info()
stamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")

if args.scripted:
    for name, policy in behaviour.SCRIPTED.items():
        results = behaviour.evaluate(policy)
        print(f"{name:<10}", json.dumps(results))
        if args.record:
            record({"run_id": f"{stamp}_{args.behaviour}_scripted_{name}", "date": stamp, "behaviour": args.behaviour,
                    "policy": f"scripted_{name}", "name": name, "seed": "", "git_commit": commit, "git_dirty": dirty, **results})

if args.run:
    from stable_baselines3 import PPO
    run_dir = find_run(args.run)
    model = PPO.load(run_dir / "model.zip")
    results = behaviour.evaluate(lambda obs: model.predict(obs, deterministic=True)[0])
    print(f"{run_dir.name}", json.dumps(results))

if not args.scripted and not args.run:
    print("Nothing to do: add --scripted and/or --run latest")
