import numpy as np

from envs.goalie_env import GOAL_X, GoalieEnv, rotate

# Step 1 goalie (and step 2 with max_passes > 0). Same four names as keeper.py.

ENV = GoalieEnv
EVAL_EPISODES = 1000  # same episodes for every policy (seeds 0 to 999)

ASSUMED_SPEED = 1.0  # m/s the scripted goalies assume they can walk
REACH = 0.52  # m, wide stance reach from the goalie's centre (genuflectRange max in goalieSaveTask.cfg, widened for the K1; the pose itself was made for the Nao)


def read(obs):
    """Turn the inputs back into field values for the scripted goalies."""
    pos = np.array([obs[0] * 7.0, obs[1] * 4.5])
    yaw = np.arctan2(obs[3], obs[2])
    ball = pos + rotate(obs[7:9] * 7.0, yaw)
    ball_vel = rotate(obs[9:11] * 3.5, yaw)
    seen_recently = obs[12] < 0.5  # seen in the last second
    return pos, yaw, ball, ball_vel, seen_recently, obs[13] > 0.5


def command(pos, yaw, target, face):
    """Outputs that walk towards a field point while turning to face another point."""
    world = np.clip(3.0 * (target - pos), -ASSUMED_SPEED, ASSUMED_SPEED)
    own = rotate(world, -yaw) / ASSUMED_SPEED
    turn_to = np.arctan2(face[1] - pos[1], face[0] - pos[0]) - yaw
    turn_to = (turn_to + np.pi) % (2 * np.pi) - np.pi
    return np.array([own[0], own[1], np.clip(2.0 * turn_to, -1, 1), -1.0])


def angle_spot(ball):
    """On the line splitting the angle between the ball and the two posts, just off the goal line."""
    to_left = np.array([GOAL_X, 1.3]) - ball
    to_right = np.array([GOAL_X, -1.3]) - ball
    middle = to_left / np.linalg.norm(to_left) + to_right / np.linalg.norm(to_right)
    middle /= np.linalg.norm(middle)
    spot = ball + max(0.0, (ball[0] - (-6.5)) / max(1e-6, -middle[0])) * middle
    return np.array([spot[0], np.clip(spot[1], -1.2, 1.2)])


def crossing(pos, ball, ball_vel):
    """Where (field y) and when the ball crosses the goalie's x, or None."""
    if ball_vel[0] > -0.3:
        return None
    t = (pos[0] - ball[0]) / ball_vel[0]
    return ball[1] + ball_vel[1] * t, t


def static_goalie(obs):
    """Does nothing."""
    return np.array([0.0, 0.0, 0.0, -1.0])


def angle_goalie(obs):
    """Narrows the angle to the last seen ball and faces it. Turns to search if the ball is lost."""
    pos, yaw, ball, ball_vel, seen, in_stance = read(obs)
    if not seen:
        return np.array([0.0, 0.0, 1.0, -1.0])  # turn on the spot to find the ball
    return command(pos, yaw, angle_spot(ball), ball)


def intercept_goalie(obs):
    """Narrows the angle, steps into the ball's path once it is shot, and uses the stance if the ball is close."""
    pos, yaw, ball, ball_vel, seen, in_stance = read(obs)
    if not seen:
        return np.array([0.0, 0.0, 1.0, -1.0])
    action = command(pos, yaw, angle_spot(ball), ball)
    cross = crossing(pos, ball, ball_vel)
    if cross is not None and abs(cross[0]) < 1.4:  # heading for the goal
        y, t = cross
        action = command(pos, yaw, np.array([pos[0], np.clip(y, -1.2, 1.2)]), ball)
        if abs(y - pos[1]) <= REACH and t < 0.6:
            action[3] = 1.0
    elif in_stance:
        action[3] = -1.0
    return action


SCRIPTED = {"static": static_goalie, "angle": angle_goalie, "intercept": intercept_goalie}


def evaluate(policy, episodes=EVAL_EPISODES, env_config=None, env_class=ENV, first_seed=0):
    """Run the policy on the fixed set of episodes and return the results as a dict."""
    env = env_class(**(env_config or {}))
    counts = {"save": 0, "goal": 0, "wide": 0, "short": 0, "timeout": 0}
    wasted = 0
    for seed in range(first_seed, first_seed + episodes):
        obs, _ = env.reset(seed=seed)
        done = False
        while not done:
            obs, reward, terminated, truncated, info = env.step(policy(obs))
            done = terminated or truncated
        counts[info["outcome"]] += 1
        wasted += info["wasted_stances"]

    on_target = counts["save"] + counts["goal"]
    rate = counts["save"] / on_target if on_target else 0.0
    ci = 1.96 * np.sqrt(rate * (1 - rate) / on_target) if on_target else 0.0
    return {"episodes": episodes, "save_rate": round(rate, 4), "save_rate_ci95": round(float(ci), 4),
            "saves": counts["save"], "goals": counts["goal"], "wide": counts["wide"], "short": counts["short"],
            "timeouts": counts["timeout"], "wasted_stances": int(wasted)}
