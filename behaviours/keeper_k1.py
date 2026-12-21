import numpy as np

from behaviours import keeper
from envs.keeper_k1_env import KeeperK1Env

# Keeper with K1 limits from the team code. Same four names as keeper.py.

ENV = KeeperK1Env
EVAL_EPISODES = 1000

TEAM_POSE = np.array([-6.85, 0.0])  # centre of the goal, just in front of the line
REACH = 0.52  # m, wide stance reach from the keeper's centre (genuflectRange max in goalieSaveTask.cfg, widened for the K1; the pose itself was made for the Nao)


def no_save(move):
    """Turn a 2-value movement policy from keeper.py into a 3-value K1 policy that never uses the stance."""
    return lambda obs: np.append(move(obs[:10]), -1.0)


def crossing(obs):
    """Where (y relative to the keeper) and when the ball crosses the keeper's line, or None."""
    keeper_pos, ball_pos, ball_vel = obs[0:2] * 7.0, obs[4:6] * 7.0, obs[6:8] * 7.0
    if ball_vel[0] > -0.05:
        return None
    time_to_line = (keeper_pos[0] - ball_pos[0]) / ball_vel[0]
    return ball_pos[1] + ball_vel[1] * time_to_line - keeper_pos[1], time_to_line


def team_keeper(obs):
    """Port of the team's goalie (Goalie.h, K1 settings).

    Stands at the centre of the goal. Uses the wide stance when the ball will pass
    0.08 to 0.52 m from it, 0.5 to 3 s from now, and the ball is within 2.5 m.
    Stays down while the save still applies. Leaves out the clearance kick, which this env does not have.
    """
    keeper_pos, ball_pos, in_stance = obs[0:2] * 7.0, obs[4:6] * 7.0, obs[10] > 0.5
    cross = crossing(obs)
    if cross is not None:
        y, t = cross
        if in_stance and abs(y) <= REACH and 0.1 <= t <= 3.0:
            return np.array([0.0, 0.0, 1.0])  # save still applies, stay down (waitForSave)
        if 0.08 <= abs(y) <= REACH and 0.5 <= t <= 3.0 and np.linalg.norm(ball_pos - keeper_pos) < 2.5:
            return np.array([0.0, 0.0, 1.0])
    return np.append(keeper.drive_to(keeper_pos, TEAM_POSE), -1.0)


def intercept_stance_keeper(obs):
    """Intercept keeper that also uses the wide stance just before the ball arrives."""
    action = np.append(keeper.intercept_keeper(obs[:10]), -1.0)
    cross = crossing(obs)
    if cross is not None:
        y, t = cross
        if abs(y) <= REACH and t <= 0.5:
            action[2] = 1.0
    return action


SCRIPTED = {
    "static": no_save(keeper.static_keeper),
    "team": team_keeper,
    "intercept": no_save(keeper.intercept_keeper),
    "intercept_stance": intercept_stance_keeper,
}


def evaluate(policy, episodes=EVAL_EPISODES):
    return keeper.evaluate(policy, episodes, ENV)
