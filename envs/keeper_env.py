from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np

SCENE = Path(__file__).resolve().parent.parent / "sim" / "keeper_scene.xml"

GOAL_X = -7.0  # goal line
GOAL_HALF_WIDTH = 1.25  # goal mouth is y = -1.25 to 1.25
MAX_SPEED = 1.0  # keeper speed limit (m/s), placeholder until the real K1 value
PHYSICS_STEPS = 4  # 4 x 5 ms = keeper decides every 20 ms (50 Hz)
MAX_TIME = 4.0  # seconds before an episode times out


class KeeperEnv(gym.Env):
    """One shot on goal. The keeper tries to stop it.

    Observation: keeper x, y, vx, vy, ball x, y, vx, vy and ball position relative to the keeper (scaled).
    Action: keeper target speed in x and y, from -1 to 1.
    Reward: +1 save (keeper touched the ball and it did not go in), -1 goal,
    plus a small penalty each step for standing away from the ball's path.
    """

    def __init__(self):
        self.model = mujoco.MjModel.from_xml_string(SCENE.read_text())
        self.data = mujoco.MjData(self.model)
        self.observation_space = gym.spaces.Box(
            -np.inf, np.inf, shape=(10,), dtype=np.float32
        )
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        self.ball_q = self.model.joint("ball_joint").qposadr[0]
        self.ball_v = self.model.joint("ball_joint").dofadr[0]
        self.ball_geom = self.model.geom("ball_geom").id
        self.keeper_geoms = {self.model.geom("keeper_body").id}  # subclasses can add more (e.g. a save stance)
        self.max_time = MAX_TIME

    def _obs(self):
        keeper = self.data.body("keeper")
        ball = self.data.body("ball")
        kv = self.data.qvel[self.model.joint("keeper_x").dofadr[0] :][:2]
        bv = self.data.qvel[self.ball_v : self.ball_v + 2]
        ball_from_keeper = ball.xpos[:2] - keeper.xpos[:2]
        obs = np.concatenate(
            [
                keeper.xpos[:2] / 7.0,
                kv / 7.0,
                ball.xpos[:2] / 7.0,
                bv / 7.0,
                ball_from_keeper / 7.0,
            ]
        )
        return obs.astype(np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        start, velocity = self._shot(self.np_random)
        self.touched = False

        self.data.qpos[self.ball_q : self.ball_q + 2] = start
        self.data.qvel[self.ball_v : self.ball_v + 2] = velocity
        mujoco.mj_forward(self.model, self.data)
        return self._obs(), {}

    def _shot(self, rng):
        """Random shot: start somewhere in front of the goal, aim at a random point in the goal mouth."""
        start = np.array([rng.uniform(-4.5, -1.0), rng.uniform(-3.0, 3.0)])
        target = np.array([GOAL_X, rng.uniform(-1.1, 1.1)])
        direction = (target - start) / np.linalg.norm(target - start)
        return start, rng.uniform(4.0, 7.0) * direction

    def _keeper_touching_ball(self):
        for c in self.data.contact[: self.data.ncon]:
            if (c.geom1 == self.ball_geom and c.geom2 in self.keeper_geoms) or (c.geom2 == self.ball_geom and c.geom1 in self.keeper_geoms):
                return True
        return False

    def _apply_action(self, action):
        self.data.ctrl[:] = np.clip(action, -1.0, 1.0) * MAX_SPEED

    def step(self, action):
        self._apply_action(action)
        for _ in range(PHYSICS_STEPS):
            mujoco.mj_step(self.model, self.data)
            self.touched = self.touched or self._keeper_touching_ball()

        ball_x, ball_y = self.data.body("ball").xpos[:2]
        ball_vx, ball_vy = self.data.qvel[self.ball_v : self.ball_v + 2]
        ball_speed = np.hypot(ball_vx, ball_vy)

        # Small hint every step: stay close to the ball's path (line of travel)
        reward = 0.0
        if ball_vx < 0 and ball_speed > 0.1:
            keeper_pos = self.data.body("keeper").xpos[:2]
            to_keeper = keeper_pos - np.array([ball_x, ball_y])
            path = np.array([ball_vx, ball_vy]) / ball_speed
            off_path = abs(to_keeper[0] * path[1] - to_keeper[1] * path[0])
            reward -= 0.01 * min(off_path, 2.0)

        terminated, outcome = False, None
        ball_out = ball_x < GOAL_X or abs(ball_y) > 4.5
        if ball_x < GOAL_X and abs(ball_y) < GOAL_HALF_WIDTH:
            reward, terminated, outcome = reward - 1.0, True, "goal"
        elif self.touched and (ball_vx > 0.2 or ball_out or ball_speed < 0.1):
            reward, terminated, outcome = (
                reward + 1.0,
                True,
                "save",
            )  # keeper touched it and it did not go in
        elif ball_out or ball_speed < 0.1:
            terminated, outcome = True, "miss"  # shot went wide or stopped by itself
        truncated = self.data.time > self.max_time and not terminated
        if truncated:
            outcome = "timeout"

        return self._obs(), reward, terminated, truncated, {"outcome": outcome}
