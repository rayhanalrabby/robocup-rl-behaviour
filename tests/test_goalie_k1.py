import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from behaviours import goalie_k1
from envs.goalie_k1_env import GoalieK1Env


def play(policy, seed, **config):
    env = GoalieK1Env(**config)
    obs, _ = env.reset(seed=seed)
    shot, done = None, False
    while not done:
        obs, _, terminated, truncated, info = env.step(policy(obs))
        if shot is None and env.shot_time is not None:
            shot = (round(env.shot_time, 6), env.shot_cross_y, info["on_target"])
        done = terminated or truncated
    return shot, info["outcome"]


def test_gym_interface():
    check_env(GoalieK1Env(), skip_render_check=True)


def test_same_shots_for_every_policy():
    for seed in range(15):
        assert len({play(policy, seed)[0] for policy in goalie_k1.SCRIPTED.values()}) == 1


def test_perfect_vision_has_the_same_shots():
    policy = goalie_k1.SCRIPTED["intercept"]
    assert all(play(policy, seed)[0] == play(policy, seed, stage="perfect_vision")[0] for seed in range(10))


@pytest.mark.parametrize("y, outcome", [(0.0, "save"), (0.9, "goal")])
def test_body_stops_the_ball_and_a_gap_does_not(y, outcome):
    env = GoalieK1Env(on_target=1.0)
    env.reset(seed=0)
    env.world.reset([(-6.6, 0.0, 0.0)], (-4.0, y))
    env._set_ball((-4.0, y), (-3.0, 0.0))
    env.phase, env.shot_on_target, env.shot_cross_y, env.shot_time = "shot", True, y, 0.0
    done = False
    while not done:
        _, _, done, _, info = env.step(np.zeros(3))
    assert info["outcome"] == outcome
