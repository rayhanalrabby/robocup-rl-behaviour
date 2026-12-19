import sys
import time
from pathlib import Path

import mujoco

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from world.world import World


def steps_per_second(model, steps=100_000):
    """Physics steps per second without the viewer, best of three."""
    data, best = mujoco.MjData(model), 0.0
    for _ in range(3):
        mujoco.mj_resetData(model, data)
        start = time.perf_counter()
        mujoco.mj_step(model, data, steps)
        best = max(best, steps / (time.perf_counter() - start))
    return best


if __name__ == "__main__":
    folder = Path(__file__).parent
    for file, robots in (("goalie_scene.xml", 1), ("scene.xml", 2)):
        old = steps_per_second(mujoco.MjModel.from_xml_string((folder / file).read_text()))
        new = steps_per_second(World(1, robots - 1).model)
        print(f"{robots} robot(s): {file} {old:,.0f}, K1 world {new:,.0f} steps per second ({100 * (new / old - 1):+.0f}%)")
    print(f"6 robots: K1 world {steps_per_second(World(3, 3).model):,.0f} steps per second")
