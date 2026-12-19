import csv
import json
import subprocess
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
RUNS = RESULTS / "runs"
TABLE = RESULTS / "experiments.csv"

# Columns that always come first in experiments.csv. Any other keys are added after them automatically.
FIRST_COLUMNS = ["run_id", "date", "behaviour", "policy", "name", "seed", "git_commit", "git_dirty", "notes"]


def git_info():
    """Current commit and whether the code has uncommitted changes (new results do not count)."""
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "--", ".", ":!results"], cwd=ROOT, capture_output=True, text=True).stdout.strip())
        return commit or "none", dirty
    except FileNotFoundError:
        return "none", False


def new_run(behaviour, name, seed, settings, notes=""):
    """Create a folder for a training run and save its settings. Returns (run_dir, info)."""
    stamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    run_id = f"{stamp}_{behaviour}_{name}_seed{seed}"
    run_dir = RUNS / run_id
    run_dir.mkdir(parents=True)
    commit, dirty = git_info()
    info = {"run_id": run_id, "date": stamp, "behaviour": behaviour, "name": name, "seed": seed,
            "git_commit": commit, "git_dirty": dirty, "notes": notes, **settings}
    (run_dir / "config.json").write_text(json.dumps(info, indent=2))
    return run_dir, info


def record(row):
    """Add one row to results/experiments.csv. New columns are added without losing old rows."""
    row = {k: json.dumps(v) if isinstance(v, (dict, list)) else v for k, v in row.items()}
    RESULTS.mkdir(exist_ok=True)
    rows = []
    if TABLE.exists():
        with TABLE.open(newline="") as f:
            rows = list(csv.DictReader(f))
    rows.append({k: v for k, v in row.items()})
    columns = list(FIRST_COLUMNS)
    for r in rows:
        for key in r:
            if key not in columns:
                columns.append(key)
    with TABLE.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def find_run(run):
    """Find a run folder by id, part of its name, or 'latest'."""
    folders = sorted(p for p in RUNS.glob("*") if p.is_dir()) if RUNS.exists() else []
    if not folders:
        raise SystemExit("No runs yet: train one first")
    if run == "latest":
        return folders[-1]
    matches = [p for p in folders if run in p.name]
    if not matches:
        raise SystemExit(f"No run matching '{run}'")
    return matches[-1]


def parse_env_config(text):
    """Env settings from the command line: JSON, or key=value pairs like max_passes=3,view_range=null."""
    if not text:
        return {}
    text = text.strip()
    if text.startswith("{"):
        return json.loads(text)
    config = {}
    for item in text.split():
        key, value = item.split("=", 1)
        try:
            config[key] = json.loads(value)
        except json.JSONDecodeError:
            config[key] = value  # plain words, e.g. stage=easy
    return config
