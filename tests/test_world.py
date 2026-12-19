"""Checks that the world behaves like the K1 values in world/constants.py."""
import sys
from math import degrees, pi, radians
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from world import constants as K
from world.ball import roll_distance, speed_for, time_to_roll
from world.walk import Walk, turn_limit
from world.world import World

STAND = (0.0, 0.0, 0.0)


def run(world, requests, seconds):
    for _ in range(round(seconds / world.dt)):
        world.step(requests)


# ---------- ball ----------

@pytest.mark.parametrize("speed", [0.5, 1.23, 2.0, 3.22, 4.61])
def test_ball_rolls_like_the_team_model(speed):
    world = World(1, 0)
    world.reset([(-8, 5, 0)], (0, 0), (speed, 0))
    seconds = min(speed / K.BALL_DECEL, 1.0)
    run(world, [STAND], seconds)
    position, velocity = world.ball()
    assert velocity[0] == pytest.approx(speed - K.BALL_DECEL * seconds, abs=0.02)
    assert position[0] == pytest.approx(speed * seconds - K.BALL_DECEL * seconds**2 / 2, abs=0.02)


def test_ball_stops_where_the_team_model_says():
    world = World(1, 0)
    world.reset([(-8, 5, 0)], (0, 0), (1.5, 0))
    run(world, [STAND], 6.0)
    assert world.ball()[0][0] == pytest.approx(roll_distance(1.5), rel=0.01)


def test_ball_formulas():
    assert roll_distance(speed_for(8.0)) == pytest.approx(8.0)
    assert time_to_roll(1.23, 3.0) is None  # stops after 2.5 m
    t = time_to_roll(3.22, 4.0)
    assert 3.22 * t - K.BALL_DECEL * t**2 / 2 == pytest.approx(4.0)


# ---------- walking ----------

def top_speed(*request):
    world = World(1, 0)
    world.reset([(0, 0, 0)], (6, 4))
    run(world, [request], 2.0)
    return world.data.qvel[world.robot_v[0] : world.robot_v[0] + 3]


def test_top_speeds_and_signs():
    assert top_speed(1, 0, 0)[0] == pytest.approx(K.MAX_FORWARD, rel=0.01)
    assert top_speed(-1, 0, 0)[0] == pytest.approx(-K.MAX_FORWARD, rel=0.01)
    assert top_speed(0, 1, 0)[1] == pytest.approx(K.MAX_SIDEWAYS, rel=0.01)  # + is left
    assert degrees(top_speed(0, 0, 1)[2]) == pytest.approx(57, rel=0.01)  # + is left


def test_forward_follows_the_heading():
    world = World(1, 0)
    world.reset([(0, 0, pi / 2)], (6, 4))
    run(world, [(1, 0, 0)], 1.0)
    position, _ = world.robot(0)
    assert position[1] > 0.8 and abs(position[0]) < 0.01


@pytest.mark.parametrize("rate, forward, sideways", [(20, 1.0, 1.0), (30, 0.889, 0.96), (40, 0.556, 0.84), (50, 0.0, 0.64), (57, 0.0, 0.452)])
def test_turn_coupling(rate, forward, sideways):
    assert turn_limit(radians(rate), K.NO_FORWARD_FROM_TURN) == pytest.approx(forward, abs=0.001)
    assert turn_limit(radians(rate), K.NO_SIDEWAYS_FROM_TURN) == pytest.approx(sideways, abs=0.001)


def test_no_forward_speed_at_full_turn():
    walk = Walk(0.02)
    for _ in range(200):
        x, _, w = walk.step(1, 0, 1)
    assert x == 0.0 and degrees(w) == pytest.approx(57)


def test_acceleration():
    walk = Walk(0.02)
    assert walk.step(1, 0, 0)[0] == pytest.approx(0.1002, abs=0.0002)  # raised to the minimum command
    speeds = [walk.step(1, 0, 0)[0] for _ in range(30)]
    assert speeds[1] - speeds[0] == pytest.approx(3.0 * 0.02) and speeds[-1] == pytest.approx(1.2)
    slowing = [walk.step(0, 0, 0)[0] for _ in range(5)]
    assert slowing[1] - slowing[0] == pytest.approx(-1.5 * 0.02)


def test_small_commands_are_raised_and_zero_is_not():
    walk = Walk(0.02)
    for _ in range(50):
        small = walk.step(0.04, 0, 0)[0]
    assert small == pytest.approx(0.1001)
    assert Walk(0.02).step(0, 0, 0) == (0.0, 0.0, 0.0)


# ---------- collisions ----------

@pytest.mark.parametrize("offset, touched", [(0.0, True), (0.21, True), (-0.21, True), (0.25, False), (-0.25, False)])
def test_reach_to_each_side(offset, touched):
    """The ball touches the robot up to half the width of the legs plus the ball radius, 0.23 m."""
    world = World(1, 0)
    world.reset([(-6.5, 0, 0)], (-4.5, offset), (-2.5, 0))
    run(world, [STAND], 1.2)
    assert (abs(world.ball()[0][1] - offset) > 0.01 or world.ball()[0][0] > -6.5) == touched


def test_ball_cannot_pass_between_the_feet():
    for offset in (-0.12, -0.05, 0.0, 0.05, 0.12):
        world = World(1, 0)
        world.reset([(-6.5, 0, 0)], (-4.5, offset), (-4.6, 0))
        run(world, [STAND], 1.0)
        assert world.ball()[0][0] > -6.5


def test_goal_lets_the_ball_in_and_the_net_stops_it():
    for side in (-1, 1):
        world = World(1, 0)
        world.reset([(0, 4, 0)], (side * 6, 1.0), (side * 4.0, 0))
        run(world, [STAND], 2.0)
        assert K.HALF_LENGTH < side * world.ball()[0][0] < K.GOAL_BACK_X


def test_post_stops_the_ball():
    world = World(1, 0)
    world.reset([(0, 4, 0)], (-6, K.GOAL_POST_Y), (-3.0, 0))
    run(world, [STAND], 1.0)
    assert world.ball()[0][0] > -K.GOAL_POST_X


def test_robots_cannot_walk_through_each_other():
    world = World(1, 1)
    world.reset([(-1, 0, 0), (1, 0, pi)], (6, 4))
    run(world, [(1, 0, 0), (1, 0, 0)], 4.0)
    assert world.robot(1)[0][0] - world.robot(0)[0][0] > 0.12


def test_six_robots():
    world = World(3, 3)
    world.reset([(-3 + i, 2, 0) for i in range(6)], (0, 0))
    run(world, [(0, -1, 0)] * 6, 1.0)
    assert all(world.robot(i)[0][1] < 1.6 for i in range(6))
    with pytest.raises(ValueError):
        World(4, 3)


def test_showcase_look_does_not_change_the_physics():
    from figures import k1_model
    from figures.showcase import showcase
    if not k1_model.MESHES.exists():
        pytest.skip("K1 meshes not converted yet, run figures/make_figures.py first")
    xml, files = showcase(1, 1, shadows=1024)
    plain, pretty = World(1, 1), World(1, 1, xml=xml, assets=files)
    for world in (plain, pretty):
        world.reset([(-6.5, 0.1, 0.2), (-3, 1, 3)], (-4, 0.15), (-3.0, 0.0))
        run(world, [(0.4, 0.5, 0.3), (1, -0.2, -0.6)], 2.0)
    np.testing.assert_allclose(pretty.data.qpos, plain.data.qpos, atol=1e-9)
