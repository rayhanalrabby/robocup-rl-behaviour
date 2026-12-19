"""Every policy must get the same shots for the same seed (code batch item 1)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from behaviours.goalie import SCRIPTED
from envs.goalie_env import GoalieEnv

EPISODES = 20


class RecordingEnv(GoalieEnv):
    """Same env, but remembers how each shot was taken."""

    def _kick_shot(self):
        before, _ = self._ball()
        super()._kick_shot()
        _, vel = self._ball()
        self.shot = [*before, np.linalg.norm(vel), np.arctan2(vel[1], vel[0]), self.shot_cross_y, self.shot_time]


def shots(policy_name, **config):
    """Goalie start, ball start, speed limit and shot for the first episodes."""
    env, policy, rows = RecordingEnv(**config), SCRIPTED[policy_name], []
    for seed in range(EPISODES):
        obs, _ = env.reset(seed=seed)
        pos, yaw, _ = env._keeper()
        ball, _ = env._ball()
        env.shot = None
        while env.shot is None:
            obs, _, terminated, truncated, _ = env.step(policy(obs))
            assert not (terminated or truncated), f"episode {seed} ended before the shot"
        rows.append([*pos, yaw, *ball, env.top_speed, *env.shot])
    return np.array(rows)


@pytest.mark.parametrize("stage", ["full", "easy", "perfect_vision"])
def test_same_shots_for_every_policy(stage):
    static = shots("static", stage=stage)
    for name in ("angle", "intercept"):
        np.testing.assert_allclose(shots(name, stage=stage), static, atol=1e-6, err_msg=f"{name} saw different shots")


def test_same_shots_with_and_without_perfect_vision():
    np.testing.assert_allclose(shots("intercept", stage="perfect_vision"), shots("static", stage="full"), atol=1e-6)


def test_noise_is_repeatable():
    runs = []
    for _ in range(2):
        env = GoalieEnv()
        env.reset(seed=3)
        runs.append([env.step(np.array([0.2, 0.1, 0.0, -1.0]))[0] for _ in range(100)])
    np.testing.assert_array_equal(runs[0], runs[1])
