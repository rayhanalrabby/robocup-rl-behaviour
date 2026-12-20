"""Train the K1 goalkeeper from start to finish: easy stage, then the full task, for several seeds.

python -m train.goalie_plan                  3 seeds, 1M easy + 6M full decisions each
python -m train.goalie_plan --seeds 0        one seed
python -m train.goalie_plan --summary        only print the results so far

Safe to stop with Ctrl + C and start again: finished runs are skipped.
"""
import argparse
import json
import subprocess
import sys

import numpy as np

from behaviours import goalie_k1
from train.experiment import ROOT, RUNS, git_info


def finished(name, seed):
    """Folder of a completed run with this name and seed, or None."""
    for folder in sorted(RUNS.glob(f"*_goalie_k1_{name}_seed{seed}"), reverse=True):
        result = folder / "eval.json"
        if result.exists() and "stopped_at" not in json.loads(result.read_text()):
            return folder
    return None


def train(name, seed, *options):
    done = finished(name, seed)
    if done:
        print("Already done:", done.name)
        return done
    print(f"\n===== {name}, seed {seed} =====", flush=True)
    run = subprocess.Popen([sys.executable, "-m", "train.train", "--behaviour", "goalie_k1", "--name", name, "--seed", str(seed), *options], cwd=ROOT)
    while True:
        try:
            run.wait()
            break
        except KeyboardInterrupt:
            print("Stopping: give it a minute to save and test the best version", flush=True)
    done = finished(name, seed)
    if not done:
        raise SystemExit("Stopped. Run the same command again to carry on.")
    return done


def summary(names, seeds):
    print("\n===== Save rate on the same 1,000 test shots, full task =====")
    for name, policy in goalie_k1.SCRIPTED.items():
        result = goalie_k1.evaluate(policy, env_config={"stage": "full"})
        print(f"scripted {name:10s} {result['save_rate']:.1%} +- {result['save_rate_ci95']:.1%}  ({result['saves']} of {result['saves'] + result['goals']})")
    rates = []
    for seed in seeds:
        folder = finished(names[1], seed)
        if folder:
            result = json.loads((folder / "eval.json").read_text())
            rates.append(result["save_rate"])
            print(f"learned, seed {seed}    {result['save_rate']:.1%} +- {result['save_rate_ci95']:.1%}  ({result['saves']} of {result['saves'] + result['goals']})  {folder.name}")
    if rates:
        print(f"learned, mean of {len(rates)} seed(s): {np.mean(rates):.1%}, lowest {min(rates):.1%}, highest {max(rates):.1%}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--easy-steps", type=int, default=1_000_000)
    p.add_argument("--full-steps", type=int, default=6_000_000)
    p.add_argument("--tag", default="plan", help="name of this set of runs, change it if you change the settings")
    p.add_argument("--summary", action="store_true")
    args = p.parse_args()
    names = (f"{args.tag}_easy", f"{args.tag}_full")
    if not args.summary:
        if git_info()[1]:
            print("Note: the code has uncommitted changes")
        for seed in args.seeds:
            easy = train(names[0], seed, "--steps", str(args.easy_steps), "--env-config", "stage=easy", "--lr-end", "0.1")
            train(names[1], seed, "--steps", str(args.full_steps), "--env-config", "stage=full", "--lr-end", "0.1", "--init-from", easy.name)
    summary(names, args.seeds)
