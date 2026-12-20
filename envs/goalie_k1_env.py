from collections import deque

import gymnasium as gym
import mujoco
import numpy as np

from envs.goalie_env import DEFAULTS as V1_DEFAULTS
from envs.goalie_env import GOAL_X, OTHER_SLOTS, STAGES, GoalieEnv
from world.constants import BALL_DECEL, BALL_RADIUS, GRAVITY, GOAL_HALF_WIDTH, MAX_FORWARD, MAX_TURN
from world.world import World

DEFAULTS = {
    **{k: v for k, v in V1_DEFAULTS.items() if k not in ("side_ratio", "turn_speed", "accel", "decel", "stance", "stance_delay", "wasted_stance_penalty")},
    "decide_every": 5,  # walk steps of 20 ms per decision, so the goalie decides every 0.1 s
    "shaping_gamma": 0.99,  # train with --gamma 0.99 as well
    "hint": "path",  # what the positioning hint rewards once a shot is on target: "path" = being in the ball's way, "spot" = the angle spot as before
    "reaction_delay": [0.0, 0.2],  # s between a decision and the walk following it, drawn each episode (assumed, to measure)
    "ball_decel": [0.22, 0.40],  # m/s^2 the ball slows down by, drawn each episode. The team's model uses 0.30 (range assumed)
    "look": "plain",  # "k1" shows the K1 meshes for pictures. It never changes the physics, do not use it for training
}
K1_STAGES = {"easy": {"reaction_delay": [0.0, 0.0], "ball_decel": [BALL_DECEL, BALL_DECEL]}}  # extra settings for the K1 task
ON_TARGET_Y = GOAL_HALF_WIDTH - BALL_RADIUS  # ball centre passes between the posts without touching them


class GoalieK1Env(GoalieEnv):
    """The same goalie task in the K1 world: K1 shapes, K1 walk model and the team's ball model.

    There is no wide stance, because its pose goes past the K1 joint limits. The goalie saves with its body.
    Inputs (21): same as GoalieEnv, the stance input is always 0. Outputs (3): forward, sideways, turn.
    """

    def __init__(self, **config):
        unknown = set(config) - set(DEFAULTS)
        if unknown:
            raise ValueError(f"Unknown env settings: {unknown}")
        stage = config.get("stage", DEFAULTS["stage"])
        self.cfg = {**DEFAULTS, **STAGES[stage], **K1_STAGES.get(stage, {}), **config, "turn_speed": MAX_TURN}
        if self.cfg["look"] == "k1":
            from figures.showcase import showcase
            xml, files = showcase(1, 0, centre=(0.5, -4.5), reach=11.0, shadows=8192)
            self.world = World(1, 0, xml=xml, assets=files)
        else:
            self.world = World(1, 0)
        self.model, self.data = self.world.model, self.world.data
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(17 + OTHER_SLOTS,), dtype=np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(3,), dtype=np.float32)
        self.ball_geom = self.model.geom("ball").id
        self.rolling_geoms = [self.ball_geom, self.model.geom("floor").id]
        self.keeper_geoms = {self.model.geom("own1_legs").id, self.model.geom("own1_arms").id}
        self.kv = [self.world.robot_v[0] + i for i in range(3)]
        self.dt = self.world.dt * self.cfg["decide_every"]
        self.on_frame = None  # the viewer sets this to draw every 20 ms

    def _keeper(self):
        pos, yaw = self.world.robot(0)
        return pos, yaw, self.data.qvel[self.kv[:2]].copy()

    def _ball(self):
        return self.world.ball()

    def _set_ball(self, pos, vel):
        self.world.set_ball(pos, vel)

    def reset(self, seed=None, options=None):
        gym.Env.reset(self, seed=seed)
        rng = self.np_random
        self.noise_rng = np.random.default_rng(int(rng.integers(2**63)))
        # Drawn from the noise generator so the test shots stay the same as before these two were added
        self._set_ball_decel(self.noise_rng.uniform(*self.cfg["ball_decel"]))
        ticks = round(self.noise_rng.uniform(*self.cfg["reaction_delay"]) / self.world.dt)
        self.waiting_requests = deque([(0.0, 0.0, 0.0)] * ticks)
        start = np.array([rng.uniform(-6.9, -5.6), rng.uniform(-1.5, 1.5)])
        heading = rng.uniform(-1.0, 1.0)
        self.world.walks[0].speed_factor = rng.uniform(*self.cfg["speed_range"]) / MAX_FORWARD
        self.world.reset([(*start, heading)], self._random_spot(rng, start, 1.5))
        self.passes_left = int(rng.integers(0, self.cfg["max_passes"] + 1))
        self.phase, self.phase_end = "wait", rng.uniform(*self.cfg["kick_delay"])
        self.pass_target = None
        self.shot_time, self.shot_on_target, self.shot_cross_y = None, False, None
        self.stance_start, self.touched = None, False
        self.seen_pos, self.seen_vel, self.seen_time = None, np.zeros(2), -1.0
        self._look()
        self.prev_potential = self._potential()
        return self._obs(), {}

    def _set_ball_decel(self, decel):
        self.ball_decel = decel
        self.model.geom_friction[self.rolling_geoms, 2] = decel * 1.4 * BALL_RADIUS / GRAVITY  # same formula as world/ball.py

    def _speed_for(self, distance):
        """Start speed that makes this episode's ball roll this far."""
        return np.sqrt(2 * self.ball_decel * distance)

    def _kick_shot(self):
        rng = self.np_random
        ball, _ = self._ball()
        on_target = rng.uniform() < self.cfg["on_target"]
        aim_y = rng.uniform(-ON_TARGET_Y, ON_TARGET_Y) if on_target else rng.choice([-1, 1]) * rng.uniform(1.5, 3.5)
        to_aim = np.array([GOAL_X, aim_y]) - ball
        distance = np.linalg.norm(to_aim)
        speed = np.clip(self._speed_for(distance * rng.uniform(*self.cfg["shot_strength"])), *self.cfg["shot_speed"])
        self._set_ball(ball, speed * to_aim / distance)
        self.shot_on_target = bool(on_target and speed**2 / (2 * self.ball_decel) > distance)
        self.shot_cross_y = aim_y
        self.phase, self.shot_time, self.touched = "shot", self.data.time, False

    def _kick_pass(self):
        ball, _ = self._ball()
        self.pass_target = self._random_spot(self.np_random, ball, 2.0)
        to_target = self.pass_target - ball
        distance = np.linalg.norm(to_target)
        self._set_ball(ball, self._speed_for(distance + 0.3) * to_target / distance)
        self.passes_left -= 1
        self.phase = "pass"

    def _check_touch(self):
        if self.phase == "shot" and not self.touched and self.data.ncon:
            geoms = self.data.contact.geom.tolist()  # reading all pairs at once is much faster than one contact at a time
            self.touched = any(self.ball_geom in pair and not self.keeper_geoms.isdisjoint(pair) for pair in geoms)

    def _potential(self):
        """Closer to 0 when the goalie is well placed: on the angle spot before a shot, in the ball's way after one on target."""
        if self.cfg["hint"] == "spot" or self.phase != "shot" or not self.shot_on_target:
            return super()._potential()
        ball, _ = self._ball()
        pos, _, _ = self._keeper()
        path = np.array([GOAL_X, self.shot_cross_y]) - ball
        along = np.clip((pos - ball) @ path / max(path @ path, 1e-6), 0.0, 1.0)
        return -self.cfg["shaping"] * min(np.linalg.norm(ball + along * path - pos), 2.0)

    def _result(self):
        """How the episode ended, or None. Same save and goal rules as GoalieEnv."""
        if self.phase != "shot":
            return None
        ball, vel = self._ball()
        if ball[0] < GOAL_X and abs(ball[1]) < GOAL_HALF_WIDTH:
            return "goal"
        gone = ball[0] < GOAL_X or abs(ball[1]) > 4.5 or ball[0] > 7.0
        if not (gone or np.linalg.norm(vel) < 0.05 or (self.touched and vel[0] > 0.2)):
            return None
        if self.touched and self.shot_on_target:
            return "save"
        return "wide" if abs(self.shot_cross_y) >= GOAL_HALF_WIDTH else "short"

    def step(self, action):
        request = tuple(np.clip(np.asarray(action, dtype=float)[:3], -1.0, 1.0))
        outcome = None
        for _ in range(self.cfg["decide_every"]):
            self.waiting_requests.append(request)
            self.world.step([self.waiting_requests.popleft()], self._check_touch)
            self._update_ball_plan()
            self._look()
            if self.on_frame:
                self.on_frame()
            outcome = self._result()
            if outcome:
                break
        potential = self._potential()
        reward = self.cfg["shaping_gamma"] * (0.0 if outcome else potential) - self.prev_potential
        self.prev_potential = potential
        reward += {"save": 1.0, "goal": -1.0}.get(outcome, 0.0)
        terminated = outcome is not None
        truncated = not terminated and (self.data.time > 25.0 or (self.shot_time is not None and self.data.time - self.shot_time > 10.0))
        if truncated:
            outcome = "timeout"
        return self._obs(), float(reward), terminated, truncated, {"outcome": outcome, "on_target": self.shot_on_target, "wasted_stances": 0}
