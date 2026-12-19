"""K1 walk model: turns a walk request into the speed the robot really walks at.

Same steps and order as the team's walking engine: limit, turn coupling, acceleration, minimum command.
"""
from math import sqrt

from world.constants import ACCEL, DECEL, MAX_FORWARD, MAX_SIDEWAYS, MAX_TURN, MIN_COMMAND, NO_FORWARD_FROM_TURN, NO_SIDEWAYS_FROM_TURN, REDUCE_FROM_TURN, TURN_ACCEL, TURN_DECEL


def turn_limit(turn, no_speed_from):
    """Largest share of top speed allowed while turning at this rate."""
    over = max(0.0, (abs(turn) - REDUCE_FROM_TURN) / (no_speed_from - REDUCE_FROM_TURN))
    return max(0.0, 1.0 - over * over)


def ramp(now, target, up, down):
    """Move towards the target. Slowing down and reversing use the second limit."""
    change = target - now
    limit = up if now == 0.0 or change * now > 0.0 else down
    return target if abs(change) <= limit else now + (limit if change > 0 else -limit)


def clip(value, limit):
    return max(-limit, min(limit, value))


class Walk:
    """Walk state of one robot."""

    def __init__(self, dt, speed_factor=1.0):
        self.dt = dt
        self.speed_factor = speed_factor  # achieved speed as a share of the command, 1.0 until measured on the robot
        self.stop()

    def stop(self):
        self.command = (0.0, 0.0, 0.0)  # forward, sideways, turn after the acceleration limits

    def step(self, forward, sideways, turn):
        """Request as shares of top speed, -1 to 1. Returns forward and sideways speed (m/s) and turn rate (rad/s)."""
        scale = max(1.0, abs(forward), abs(sideways), abs(turn))
        forward, sideways, turn = forward / scale, sideways / scale, turn / scale * MAX_TURN
        forward = clip(forward, turn_limit(turn, NO_FORWARD_FROM_TURN)) * MAX_FORWARD
        sideways = clip(sideways, turn_limit(turn, NO_SIDEWAYS_FROM_TURN)) * MAX_SIDEWAYS

        x, y, w = self.command
        x = ramp(x, forward, ACCEL * self.dt, DECEL * self.dt)
        y = ramp(y, sideways, ACCEL * self.dt, DECEL * self.dt)
        w = ramp(w, turn, TURN_ACCEL * self.dt, TURN_DECEL * self.dt)
        self.command = (x, y, w)

        size = sqrt(x * x + y * y + w * w)
        boost = 1.001 * MIN_COMMAND / size if 0.0 < size < MIN_COMMAND else 1.0
        gain = boost * self.speed_factor
        return x * gain, y * gain, w * gain
