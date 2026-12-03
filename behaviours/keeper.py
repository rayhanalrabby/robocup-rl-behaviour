import numpy as np

from envs.keeper_env import KeeperEnv

# Everything specific to the keeper behaviour lives here.
# A new behaviour (e.g. keeper_defender) gets its own file with the same four names.

ENV = KeeperEnv
EVAL_EPISODES = 1000  # same shots for every policy (seeds 0 to 999)

LEFT_POST = np.array([-7.0, 1.25])
RIGHT_POST = np.array([-7.0, -1.25])


def drive_to(keeper_pos, target):
    """Speed command towards a target point, slowing down near it."""
    return np.clip(3.0 * (target - keeper_pos), -1.0, 1.0)


def static_keeper(obs):
    """Stays where it starts, in the centre of the goal."""
    return np.zeros(2)


def angle_keeper(obs):
    """Stands on the line that splits the angle between the ball and the two posts."""
    keeper_pos, ball_pos = obs[0:2] * 7.0, obs[4:6] * 7.0
    to_left = (LEFT_POST - ball_pos) / np.linalg.norm(LEFT_POST - ball_pos)
    to_right = (RIGHT_POST - ball_pos) / np.linalg.norm(RIGHT_POST - ball_pos)
    middle = (to_left + to_right) / np.linalg.norm(to_left + to_right)
    distance = max(0.0, (ball_pos[0] - (-6.4)) / max(1e-6, -middle[0]))
    target = ball_pos + distance * middle
    target[1] = np.clip(target[1], -1.2, 1.2)
    return drive_to(keeper_pos, target)


def intercept_keeper(obs):
    """Predicts where the ball will cross the keeper's line and moves there."""
    keeper_pos, ball_pos, ball_vel = obs[0:2] * 7.0, obs[4:6] * 7.0, obs[6:8] * 7.0
    target = np.array([-6.6, 0.0])
    if ball_vel[0] < -0.1:
        time_to_line = (-6.6 - ball_pos[0]) / ball_vel[0]
        target[1] = np.clip(ball_pos[1] + ball_vel[1] * time_to_line, -1.2, 1.2)
    return drive_to(keeper_pos, target)


SCRIPTED = {"static": static_keeper, "angle": angle_keeper, "intercept": intercept_keeper}


def evaluate(policy, episodes=EVAL_EPISODES, env_cls=ENV):
    """Run the policy on the fixed set of shots and return the results as a dict."""
    env = env_cls()
    counts = {"save": 0, "goal": 0, "miss": 0, "timeout": 0}
    for seed in range(episodes):
        obs, _ = env.reset(seed=seed)
        done = False
        while not done:
            obs, reward, terminated, truncated, info = env.step(policy(obs))
            done = terminated or truncated
        counts[info["outcome"]] += 1

    on_target = counts["save"] + counts["goal"]
    rate = counts["save"] / on_target if on_target else 0.0
    ci = 1.96 * np.sqrt(rate * (1 - rate) / on_target) if on_target else 0.0
    return {"episodes": episodes, "save_rate": round(rate, 4), "save_rate_ci95": round(float(ci), 4), "saves": counts["save"],
            "goals": counts["goal"], "misses": counts["miss"], "timeouts": counts["timeout"]}
