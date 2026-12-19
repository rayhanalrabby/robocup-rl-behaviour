"""The team's ball model (BallPhysics.cpp): a rolling ball slows down at a constant rate."""
from math import sqrt

from world.constants import BALL_DECEL, BALL_RADIUS, GRAVITY

# MuJoCo rolling friction that gives exactly this deceleration for a solid ball (inertia 2/5 m r^2)
ROLLING_FRICTION = BALL_DECEL * 1.4 * BALL_RADIUS / GRAVITY


def roll_distance(speed):
    """How far a ball rolls before it stops."""
    return speed**2 / (2 * BALL_DECEL)


def speed_for(distance):
    """Start speed that makes a ball roll this far."""
    return sqrt(2 * BALL_DECEL * distance)


def time_to_roll(speed, distance):
    """Time to roll this far, or None if the ball stops first."""
    left = speed**2 - 2 * BALL_DECEL * distance
    return (speed - sqrt(left)) / BALL_DECEL if left >= 0 else None
