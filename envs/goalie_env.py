from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np

SCENE = Path(__file__).resolve().parent.parent / "sim" / "goalie_scene.xml"

GOAL_X = -7.0  # goal line
GOAL_HALF_WIDTH = 1.25  # ball centre must pass inside this to score
KEEPER_HOME_X = -6.6  # keeper body position in the scene, joints move it from here
PHYSICS_STEPS = 4  # 4 x 5 ms = goalie decides every 20 ms (50 Hz)
STANCE_TIME = 2.0  # s the wide stance is held at least, goalieSaveTask.cfg waitForGenuflectMs
OTHER_SLOTS = 4  # spare inputs, zero for now, for attacker positions in later steps

# How far a ball rolls in this scene for a given start speed (measured)
ROLL_SPEEDS = [0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0, 3.25, 3.5, 3.75, 4.0]
ROLL_DISTANCES = [0.5, 0.86, 1.24, 1.67, 2.19, 2.79, 3.49, 4.28, 5.16, 6.14, 7.21, 8.38, 9.64, 10.99, 12.41]

# Every setting can be changed with --env-config when training
DEFAULTS = {
    "speed_range": [0.5, 1.2],  # m/s top walking speed, drawn each episode (real K1 value still to measure)
    "side_ratio": 0.625,  # sideways top speed as a share of forward (0.75 / 1.2 in rerlWalkingEngine.cfg)
    "turn_speed": 1.0,  # rad/s (57 deg/s in rerlWalkingEngine.cfg)
    "accel": 3.0,  # m/s^2 speeding up (rerlWalkingEngine.cfg commandRampParameters)
    "decel": 1.5,  # m/s^2 slowing down
    "view_range": 5.0,  # m the goalie can see the ball, null = no limit (ballMaxVisibleDistance in reboost's oracledPerceptsProvider.cfg, a SimRobot setting; to measure on the K1)
    "view_angle": 105.0,  # deg camera width, cameraIntrinsics.cfg openingAngleWidth
    "ball_noise": 0.03,  # m of position noise per m of distance when the ball is seen
    "kick_delay": [0.0, 3.0],  # s the ball waits before each kick or pass
    "shot_strength": [0.6, 2.5],  # how far the ball would roll, as a multiple of the distance to the goal (below 1 stops short)
    "shot_speed": [0.5, 3.5],  # m/s limits on any shot
    "on_target": 0.6,  # share of shots aimed between the posts, the rest go wide
    "max_passes": 0,  # step 2: up to this many passes before the shot
    "stance": True,  # wide stance save available
    "stance_delay": 0.3,  # s before the stance blocks the ball (my guess, to measure)
    "wasted_stance_penalty": 0.05,  # reward lost for starting the stance when nothing is going in
    "shaping": 0.5,  # weight of the positioning hint (potential-based)
    "shaping_gamma": 0.98,  # must match the trainer's gamma for the hint to be potential-based
    "stage": "full",  # starting point for the settings, see STAGES
}

# Named sets of settings, applied before any single settings you give
STAGES = {
    "full": {},  # everything randomised, K1 vision
    "easy": {"view_range": None, "view_angle": 360.0, "ball_noise": 0.0, "speed_range": [1.0, 1.0],
             "on_target": 1.0, "shot_strength": [1.2, 2.5], "kick_delay": [0.5, 2.0]},  # first curriculum stage
    "perfect_vision": {"view_range": None, "view_angle": 360.0, "ball_noise": 0.0},  # for the best-case goalie
}


def rotate(vec, angle):
    """Rotate a 2D vector by an angle (radians)."""
    c, s = np.cos(angle), np.sin(angle)
    return np.array([c * vec[0] - s * vec[1], s * vec[0] + c * vec[1]])


def roll_distance(speed):
    return np.interp(speed, ROLL_SPEEDS, ROLL_DISTANCES)


def speed_for(distance):
    return np.interp(distance, ROLL_DISTANCES, ROLL_SPEEDS)


class GoalieEnv(gym.Env):
    """Step 1 goalie: one shot per episode, with the things that vary in a real game randomised.

    Randomised each episode: goalie start and facing, goalie top speed, ball start, kick delay,
    shot speed and direction (some wide, some too slow to reach the goal). The goalie only sees
    the ball inside its camera view and range, with noise. max_passes > 0 gives step 2: the ball
    is passed around before the shot, as if there were several attackers.

    Inputs (21): goalie x, y, cos and sin of facing, forward and sideways speed, turn speed,
    last seen ball position and velocity relative to the goalie, ball seen now, time since seen,
    stance on, predicted crossing (coming at us, where relative to the goalie, how soon), 4 spare zeros.
    Outputs (4): forward speed, sideways speed, turn speed, save (above 0 = wide stance).
    """

    def __init__(self, **config):
        unknown = set(config) - set(DEFAULTS)
        if unknown:
            raise ValueError(f"Unknown env settings: {unknown}")
        stage = config.get("stage", DEFAULTS["stage"])
        self.cfg = {**DEFAULTS, **STAGES[stage], **config}
        self.model = mujoco.MjModel.from_xml_string(SCENE.read_text())
        self.data = mujoco.MjData(self.model)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(17 + OTHER_SLOTS,), dtype=np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(4,), dtype=np.float32)
        self.ball_q = self.model.joint("ball_joint").qposadr[0]
        self.ball_v = self.model.joint("ball_joint").dofadr[0]
        self.kq = [self.model.joint(n).qposadr[0] for n in ("keeper_x", "keeper_y", "keeper_yaw")]
        self.kv = [self.model.joint(n).dofadr[0] for n in ("keeper_x", "keeper_y", "keeper_yaw")]
        self.ball_geom = self.model.geom("ball_geom").id
        self.stance_geom = self.model.geom("keeper_stance").id
        self.keeper_geoms = {self.model.geom("keeper_body").id, self.stance_geom}
        self.dt = PHYSICS_STEPS * self.model.opt.timestep

    # ---------- state helpers ----------

    def _keeper(self):
        """Goalie position (field), facing angle, and field velocity."""
        pos = np.array([KEEPER_HOME_X + self.data.qpos[self.kq[0]], self.data.qpos[self.kq[1]]])
        yaw = self.data.qpos[self.kq[2]]
        vel = np.array([self.data.qvel[self.kv[0]], self.data.qvel[self.kv[1]]])
        return pos, yaw, vel

    def _ball(self):
        pos = self.data.qpos[self.ball_q : self.ball_q + 2].copy()
        vel = self.data.qvel[self.ball_v : self.ball_v + 2].copy()
        return pos, vel

    def _set_ball(self, pos, vel):
        self.data.qpos[self.ball_q : self.ball_q + 3] = [pos[0], pos[1], 0.095]
        self.data.qpos[self.ball_q + 3 : self.ball_q + 7] = [1, 0, 0, 0]
        self.data.qvel[self.ball_v : self.ball_v + 6] = [vel[0], vel[1], 0, 0, 0, 0]

    def _random_spot(self, rng, away_from, min_gap):
        """Random ball position in our half, not too close to a given point."""
        while True:
            spot = np.array([rng.uniform(-6.0, -0.5), rng.uniform(-4.0, 4.0)])
            if np.linalg.norm(spot - away_from) >= min_gap:
                return spot

    # ---------- episode ----------

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        rng = self.np_random
        # Vision noise has its own generator: how often the ball is seen depends on the policy,
        # so sharing one generator would give every policy different shots for the same seed
        self.noise_rng = np.random.default_rng(int(rng.integers(2**63)))
        mujoco.mj_resetData(self.model, self.data)

        # Goalie: random start in front of the goal, roughly facing the field
        start = np.array([rng.uniform(-6.9, -5.6), rng.uniform(-1.5, 1.5)])
        self.data.qpos[self.kq[0]] = start[0] - KEEPER_HOME_X
        self.data.qpos[self.kq[1]] = start[1]
        self.data.qpos[self.kq[2]] = rng.uniform(-1.0, 1.0)
        self.top_speed = rng.uniform(*self.cfg["speed_range"])

        # Ball: random start, then wait, (passes,) shot
        self._set_ball(self._random_spot(rng, start, 1.5), np.zeros(2))
        self.passes_left = int(rng.integers(0, self.cfg["max_passes"] + 1))
        self.phase, self.phase_end = "wait", rng.uniform(*self.cfg["kick_delay"])
        self.pass_target = None
        self.shot_time, self.shot_on_target, self.shot_cross_y = None, False, None

        self.command = np.zeros(3)  # forward, sideways, turn
        self.stance_start = None
        self._set_stance(False)
        self.touched, self.wasted = False, 0
        self.seen_pos, self.seen_vel, self.seen_time = None, np.zeros(2), -1.0
        mujoco.mj_forward(self.model, self.data)
        self._look()
        self.prev_potential = self._potential()
        return self._obs(), {}

    def _kick_shot(self):
        rng = self.np_random
        ball, _ = self._ball()
        if rng.uniform() < self.cfg["on_target"]:
            aim_y = rng.uniform(-1.2, 1.2)
        else:
            aim_y = rng.choice([-1, 1]) * rng.uniform(1.5, 3.5)
        to_aim = np.array([GOAL_X, aim_y]) - ball
        roll = np.linalg.norm(to_aim) * rng.uniform(*self.cfg["shot_strength"])
        speed = np.clip(speed_for(roll), *self.cfg["shot_speed"])
        self._set_ball(ball, speed * to_aim / np.linalg.norm(to_aim))
        # On target = aimed inside the posts and strong enough to roll past the goal line
        self.shot_on_target = abs(aim_y) < GOAL_HALF_WIDTH and roll_distance(speed) > np.linalg.norm(to_aim)
        self.shot_cross_y = aim_y
        self.phase, self.shot_time, self.touched = "shot", self.data.time, False

    def _kick_pass(self):
        rng = self.np_random
        ball, _ = self._ball()
        self.pass_target = self._random_spot(rng, ball, 2.0)
        to_target = self.pass_target - ball
        speed = speed_for(np.linalg.norm(to_target) + 0.3)  # just enough to reach the target
        self._set_ball(ball, speed * to_target / np.linalg.norm(to_target))
        self.passes_left -= 1
        self.phase = "pass"

    def _update_ball_plan(self):
        ball, vel = self._ball()
        if self.phase == "wait" and self.data.time >= self.phase_end:
            self._kick_pass() if self.passes_left > 0 else self._kick_shot()
        elif self.phase == "pass":
            arrived = np.linalg.norm(ball - self.pass_target) < 0.3 or np.linalg.norm(vel) < 0.2
            if arrived:  # receiving attacker stops the ball, then waits
                self._set_ball(ball, np.zeros(2))
                self.phase, self.phase_end = "wait", self.data.time + self.np_random.uniform(*self.cfg["kick_delay"])

    # ---------- goalie ----------

    def _set_stance(self, on):
        self.model.geom_contype[self.stance_geom] = 1 if on else 2  # 2 = collides with nothing in this scene
        self.model.geom_conaffinity[self.stance_geom] = 1 if on else 2
        self.model.geom_rgba[self.stance_geom, 3] = 1.0 if on else 0.0

    def _apply_action(self, action):
        """Returns extra reward: a penalty for starting the stance when no shot is coming at the goal."""
        action = np.clip(action, -1.0, 1.0)
        now, penalty = self.data.time, 0.0
        if self.cfg["stance"] and self.stance_start is None and action[3] > 0:
            self.stance_start = now
            if not (self.phase == "shot" and self.shot_on_target):
                penalty = -self.cfg["wasted_stance_penalty"]  # wasted save: nothing is going in
                self.wasted += 1
        if self.stance_start is not None and now - self.stance_start > STANCE_TIME and action[3] <= 0:
            self.stance_start = None
        self._set_stance(self.stance_start is not None and now - self.stance_start >= self.cfg["stance_delay"])

        # K1 walk: speeds in the goalie's own frame, ramped like the walking engine
        if self.stance_start is None:
            target = np.array([action[0] * self.top_speed, action[1] * self.top_speed * self.cfg["side_ratio"],
                               action[2] * self.cfg["turn_speed"]])
        else:
            target = np.zeros(3)  # cannot walk in the stance
        accel = [self.cfg["accel"], self.cfg["accel"], 6.0]
        decel = [self.cfg["decel"], self.cfg["decel"], 9.0]
        for i in range(3):
            speeding_up = abs(target[i]) > abs(self.command[i]) and target[i] * self.command[i] >= 0
            limit = (accel[i] if speeding_up else decel[i]) * self.dt
            self.command[i] += np.clip(target[i] - self.command[i], -limit, limit)

        _, yaw, _ = self._keeper()
        world = rotate(self.command[:2], yaw)
        self.data.ctrl[:] = [world[0], world[1], self.command[2]]
        return penalty

    def _touching_ball(self):
        for c in self.data.contact[: self.data.ncon]:
            if (c.geom1 == self.ball_geom and c.geom2 in self.keeper_geoms) or (c.geom2 == self.ball_geom and c.geom1 in self.keeper_geoms):
                return True
        return False

    # ---------- vision and inputs ----------

    def _look(self):
        """Update what the goalie knows about the ball: only if it is in view, with noise."""
        pos, yaw, _ = self._keeper()
        ball, vel = self._ball()
        rel = ball - pos
        dist = np.linalg.norm(rel)
        bearing = np.arctan2(rel[1], rel[0]) - yaw
        bearing = (bearing + np.pi) % (2 * np.pi) - np.pi
        in_range = self.cfg["view_range"] is None or dist <= self.cfg["view_range"]
        in_view = abs(np.degrees(bearing)) <= self.cfg["view_angle"] / 2
        self.seen_now = in_range and in_view
        if self.seen_now:
            noise = self.cfg["ball_noise"] * dist
            self.seen_pos = ball + self.noise_rng.normal(0, noise, 2)
            self.seen_vel = vel + self.noise_rng.normal(0, noise, 2)
            self.seen_time = self.data.time

    def _ball_estimate(self):
        """Where the goalie thinks the ball is now: last seen position moved on by its last seen velocity."""
        if self.seen_pos is None:
            return None
        return self.seen_pos + self.seen_vel * (self.data.time - self.seen_time)

    def _crossing(self):
        """Predicted crossing of the goalie's x line, like the team's FieldInterceptBall: [coming, y offset, time]."""
        pos, _, _ = self._keeper()
        ball = self._ball_estimate()
        if ball is None or self.seen_vel[0] > -0.3:
            return np.array([0.0, 0.0, 1.0])
        t = (pos[0] - ball[0]) / self.seen_vel[0]
        if t < 0:
            return np.array([0.0, 0.0, 1.0])
        offset = ball[1] + self.seen_vel[1] * t - pos[1]
        return np.array([1.0, np.clip(offset / 2.0, -1, 1), min(t, 3.0) / 3.0])

    def _obs(self):
        pos, yaw, vel = self._keeper()
        own_vel = rotate(vel, -yaw)
        if self.seen_pos is None:
            ball_rel, ball_vel, since = np.zeros(2), np.zeros(2), 1.0
        else:
            ball_rel = rotate(self.seen_pos - pos, -yaw)
            ball_vel = rotate(self.seen_vel, -yaw)
            since = min(self.data.time - self.seen_time, 2.0) / 2.0
        obs = np.concatenate([
            [pos[0] / 7.0, pos[1] / 4.5, np.cos(yaw), np.sin(yaw)],
            [own_vel[0] / 1.2, own_vel[1] / 1.2, self.data.qvel[self.kv[2]] / self.cfg["turn_speed"]],
            ball_rel / 7.0, ball_vel / 3.5,
            [float(self.seen_now), since, float(self.stance_start is not None)],
            self._crossing(),
            np.zeros(OTHER_SLOTS),
        ])
        return obs.astype(np.float32)

    # ---------- reward ----------

    def _good_spot(self, ball):
        """Where a goalie should stand: on the line splitting the angle to the posts, just off the line."""
        to_left = np.array([GOAL_X, 1.3]) - ball
        to_right = np.array([GOAL_X, -1.3]) - ball
        middle = to_left / np.linalg.norm(to_left) + to_right / np.linalg.norm(to_right)
        middle /= np.linalg.norm(middle)
        spot = ball + max(0.0, (ball[0] - (-6.5)) / max(1e-6, -middle[0])) * middle
        return np.array([spot[0], np.clip(spot[1], -1.2, 1.2)])

    def _potential(self):
        """Higher (closer to 0) when the goalie stands near the spot that narrows the angle."""
        ball, _ = self._ball()
        pos, _, _ = self._keeper()
        return -self.cfg["shaping"] * min(np.linalg.norm(pos - self._good_spot(ball)), 2.0)

    def step(self, action):
        reward = self._apply_action(action)
        for _ in range(PHYSICS_STEPS):
            mujoco.mj_step(self.model, self.data)
            if self.phase == "shot":
                self.touched = self.touched or self._touching_ball()
        self._update_ball_plan()
        self._look()

        ball, vel = self._ball()
        pos, _, _ = self._keeper()

        # Positioning hint, potential-based: gamma * potential(new) - potential(old)
        potential = self._potential()
        reward += self.cfg["shaping_gamma"] * potential - self.prev_potential
        self.prev_potential = potential

        terminated, outcome = False, None
        if self.phase == "shot":
            speed = np.linalg.norm(vel)
            gone = ball[0] < GOAL_X or abs(ball[1]) > 4.5 or ball[0] > 7.0
            settled = gone or speed < 0.05 or (self.touched and vel[0] > 0.2)
            if ball[0] < GOAL_X and abs(ball[1]) < GOAL_HALF_WIDTH:
                reward, terminated, outcome = reward - 1.0, True, "goal"
            elif settled and self.touched and self.shot_on_target:
                reward, terminated, outcome = reward + 1.0, True, "save"
            elif settled:
                terminated = True
                outcome = "wide" if abs(self.shot_cross_y) >= GOAL_HALF_WIDTH else "short"
        truncated = not terminated and (self.data.time > 25.0 or (self.shot_time is not None and self.data.time - self.shot_time > 8.0))
        if truncated:
            outcome = "timeout"
        return self._obs(), reward, terminated, truncated, {"outcome": outcome, "on_target": self.shot_on_target, "wasted_stances": self.wasted}
