import numpy as np

from envs.keeper_env import GOAL_X, KeeperEnv

# K1 values taken from the team code (reboost)
MAX_FORWARD = 1.2  # m/s out of the goal, rerlWalkingEngine.cfg maxSpeed x
MAX_BACKWARD = 1.2  # m/s, rerlWalkingEngine.cfg maxSpeedBackwards
MAX_SIDE = 0.75  # m/s, rerlWalkingEngine.cfg maxSpeed y
ACCEL = 3.0  # m/s^2 speeding up, rerlWalkingEngine.cfg commandRampParameters
DECEL = 1.5  # m/s^2 slowing down, same place
STANCE_TIME = 2.0  # s the wide stance is held at least, goalieSaveTask.cfg waitForGenuflectMs
STANCE_DELAY = 0.3  # s before the stance blocks the ball, my guess until measured in SimRobot
KICK_RANGE = (1.6, 5.4)  # m the K1 kicks roll, kickInfo.cfg

# How far a ball rolls in this scene for a given start speed (measured with the keeper scene)
ROLL_SPEEDS = [0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0]
ROLL_DISTANCES = [0.5, 0.86, 1.24, 1.67, 2.19, 2.79, 3.49, 4.28, 5.16, 6.14, 7.21]


class KeeperK1Env(KeeperEnv):
    """Same task as KeeperEnv but closer to the real K1.

    Changes: K1 walk speed limits and acceleration, K1 kick speeds,
    and a wide stance save skill (reach 0.52 m from the keeper's centre).
    Observation: the 10 KeeperEnv values plus 1 if the stance is active.
    Action: speed in x, speed in y, save (above 0 starts or keeps the wide stance).
    """

    def __init__(self):
        super().__init__()
        self.observation_space = type(self.observation_space)(-np.inf, np.inf, shape=(11,), dtype=np.float32)
        self.action_space = type(self.action_space)(-1.0, 1.0, shape=(3,), dtype=np.float32)
        self.model.actuator_ctrlrange[:] = [[-MAX_BACKWARD, MAX_FORWARD], [-MAX_SIDE, MAX_SIDE]]
        self.stance_geom = self.model.geom("keeper_stance").id
        self.keeper_geoms.add(self.stance_geom)
        self.max_time = 8.0  # K1 shots are slower
        self.dt = 4 * self.model.opt.timestep  # time per decision

    def _obs(self):
        return np.append(super()._obs(), float(self.stance_start is not None)).astype(np.float32)

    def reset(self, seed=None, options=None):
        self.command = np.zeros(2)
        self.stance_start = None
        self._set_stance(False)
        return super().reset(seed=seed, options=options)

    def _shot(self, rng):
        """K1 kick: strong enough to reach the goal line, but no stronger than the K1 can kick."""
        start = np.array([rng.uniform(-5.5, -2.5), rng.uniform(-2.5, 2.5)])
        target = np.array([GOAL_X, rng.uniform(-1.1, 1.1)])
        distance = np.linalg.norm(target - start)
        low = min(max(KICK_RANGE[0], distance + 0.5), KICK_RANGE[1])
        speed = np.interp(rng.uniform(low, KICK_RANGE[1]), ROLL_DISTANCES, ROLL_SPEEDS)
        return start, speed * (target - start) / distance

    def _set_stance(self, on):
        self.model.geom_contype[self.stance_geom] = 1 if on else 2  # 2 = collides with nothing in this scene
        self.model.geom_conaffinity[self.stance_geom] = 1 if on else 2
        self.model.geom_rgba[self.stance_geom, 3] = 1.0 if on else 0.0

    def _apply_action(self, action):
        action = np.clip(action, -1.0, 1.0)
        now = self.data.time
        if self.stance_start is None and action[2] > 0:
            self.stance_start = now
        if self.stance_start is not None and now - self.stance_start > STANCE_TIME and action[2] <= 0:
            self.stance_start = None  # held for at least STANCE_TIME, then up once save is no longer asked for
        self._set_stance(self.stance_start is not None and now - self.stance_start >= STANCE_DELAY)

        # The keeper cannot walk while in the stance
        if self.stance_start is None:
            target = np.array([action[0] * (MAX_FORWARD if action[0] > 0 else MAX_BACKWARD), action[1] * MAX_SIDE])
        else:
            target = np.zeros(2)

        # Ramp the command like the K1 walk does: faster speeding up than slowing down
        for i in range(2):
            change = target[i] - self.command[i]
            speeding_up = abs(target[i]) > abs(self.command[i]) and target[i] * self.command[i] >= 0
            limit = (ACCEL if speeding_up else DECEL) * self.dt
            self.command[i] += np.clip(change, -limit, limit)
        self.data.ctrl[:] = self.command
