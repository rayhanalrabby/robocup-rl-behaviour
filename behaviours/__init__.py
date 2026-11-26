import importlib

# Add new behaviours here: name -> module in this folder
BEHAVIOURS = ["keeper"]


def load(name):
    """Return the module for a behaviour, e.g. load("keeper")."""
    if name not in BEHAVIOURS:
        raise SystemExit(f"Unknown behaviour '{name}'. Known: {', '.join(BEHAVIOURS)}")
    return importlib.import_module(f"behaviours.{name}")
