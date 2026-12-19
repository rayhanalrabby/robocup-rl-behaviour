"""The shared world: field, ball and robots. It knows what a K1 can do, but nothing about tasks or rewards."""
from math import cos, sin

import mujoco
import numpy as np

from world.constants import BALL_RADIUS, PHYSICS_DT, PHYSICS_STEPS
from world.scene import build_xml, robot_names
from world.walk import Walk


class World:
    def __init__(self, own=1, opponents=0, xml=None, assets=None):
        self.model = mujoco.MjModel.from_xml_string(xml or build_xml(own, opponents), assets or {})
        self.data = mujoco.MjData(self.model)
        self.robots = [name for name, _ in robot_names(own, opponents)]
        self.dt = PHYSICS_DT * PHYSICS_STEPS  # time per call of step()
        self.walks = [Walk(self.dt) for _ in self.robots]
        self.ball_q, self.ball_v = self.model.joint("ball").qposadr[0], self.model.joint("ball").dofadr[0]
        self.robot_q = [self.model.joint(f"{name}_x").qposadr[0] for name in self.robots]  # x, y, yaw follow each other
        self.robot_v = [self.model.joint(f"{name}_x").dofadr[0] for name in self.robots]

    def reset(self, robots, ball, ball_velocity=(0.0, 0.0)):
        """robots: one (x, y, heading) each. ball: (x, y)."""
        mujoco.mj_resetData(self.model, self.data)
        for q, walk, pose in zip(self.robot_q, self.walks, robots, strict=True):
            self.data.qpos[q : q + 3] = pose
            walk.stop()
        self.set_ball(ball, ball_velocity)
        mujoco.mj_forward(self.model, self.data)

    def set_ball(self, position, velocity=(0.0, 0.0)):
        """Place the ball, already rolling at the given velocity."""
        q, v = self.ball_q, self.ball_v
        self.data.qpos[q : q + 7] = [*position, BALL_RADIUS, 1, 0, 0, 0]
        self.data.qvel[v : v + 6] = [*velocity, 0, -velocity[1] / BALL_RADIUS, velocity[0] / BALL_RADIUS, 0]

    def step(self, requests, check=None):
        """Advance 20 ms. requests: one (forward, sideways, turn) per robot, -1 to 1. check runs after every physics step."""
        ctrl = self.data.ctrl
        for i, (walk, request) in enumerate(zip(self.walks, requests, strict=True)):
            forward, sideways, turn = walk.step(*request)
            heading = self.data.qpos[self.robot_q[i] + 2]
            c, s = cos(heading), sin(heading)
            ctrl[3 * i : 3 * i + 3] = (c * forward - s * sideways, s * forward + c * sideways, turn)
        if check is None:
            mujoco.mj_step(self.model, self.data, PHYSICS_STEPS)
            return
        for _ in range(PHYSICS_STEPS):
            mujoco.mj_step(self.model, self.data)
            check()

    def robot(self, i):
        """Position and heading of robot i."""
        x, y, heading = self.data.qpos[self.robot_q[i] : self.robot_q[i] + 3]
        return np.array([x, y]), heading

    def ball(self):
        """Position and velocity of the ball on the field."""
        return self.data.qpos[self.ball_q : self.ball_q + 2].copy(), self.data.qvel[self.ball_v : self.ball_v + 2].copy()
