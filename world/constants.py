"""Every number the simulator uses, in metres, seconds, radians and kg.

Single source for the environments, the scene and the figures. The comment gives the reboost
file the value comes from. Frame: origin at the centre, +x to the opponent goal, +y left.
"""
from math import radians

# Field (Field2026-M/fieldDimensions.cfg), distances to the middle of the line
HALF_LENGTH = 7.0  # goal line
HALF_WIDTH = 4.5  # touchline
BORDER_X, BORDER_Y = 8.5, 5.5  # edge of the turf
GOAL_AREA_X, GOAL_AREA_Y = 6.0, 2.0
PENALTY_AREA_X, PENALTY_AREA_Y = 4.0, 3.0
PENALTY_MARK_X = 5.0
CENTRE_CIRCLE = 1.5  # radius
CORNER_ARC = 0.5  # radius, from the HSL rules
MARK_SIZE = 0.1
LINE_WIDTH = 0.05

# Goals (same file)
GOAL_POST_X = 7.05  # middle of the posts
GOAL_POST_Y = 1.25
GOAL_BACK_X = 7.71
POST_RADIUS = 0.05
GOAL_HEIGHT = 1.6  # middle of the crossbar
GOAL_HALF_WIDTH = GOAL_POST_Y - POST_RADIUS  # opening between the posts

# Ball (Field2026-M/ballSpecification.cfg, mass from BallFifa3.rsi3)
BALL_RADIUS = 0.0955
BALL_MASS = 0.33
BALL_DECEL = 0.30  # m/s^2, constant while rolling

# K1 body, measured from the K1 meshes in a standing pose
ROBOT_MASS = 19.7  # sum of the parts in K1_new.rsi3
ROBOT_TURN_INERTIA = 0.25  # kg m^2 about the vertical axis, rough sum of the same parts
ROBOT_HEIGHT = 0.94
LEGS_DEPTH = 0.165  # foot length
LEGS_WIDTH = 0.27  # across both feet; the gap between them is narrower than the ball
LEGS_TOP = 0.34  # the arms start here
ARMS_WIDTH = 0.56  # widest part, arms hanging
ARMS_RADIUS = 0.08  # half the depth of the trunk
ARMS_HEIGHT = 0.52  # middle of the arms

# K1 walk (rerlWalkingEngine.cfg)
MAX_FORWARD = 1.2  # m/s, same backwards
MAX_SIDEWAYS = 0.75
MAX_TURN = radians(57)
ACCEL, DECEL = 3.0, 1.5  # m/s^2, speeding up and slowing down
TURN_ACCEL, TURN_DECEL = radians(360), radians(540)
REDUCE_FROM_TURN = radians(20)  # walking gets slower above this turn rate
NO_FORWARD_FROM_TURN = radians(50)  # no forward speed left
NO_SIDEWAYS_FROM_TURN = radians(70)
MIN_COMMAND = 0.1  # length of (m/s, m/s, rad/s)

# K1 camera (cameraIntrinsics.cfg); the range is ballMaxVisibleDistance in oracledPerceptsProvider.cfg (SimRobot setting, not measured on the K1)
VIEW_ANGLE = radians(105)
VIEW_RANGE = 5.0

# Simulation
PHYSICS_DT = 0.005
PHYSICS_STEPS = 4  # physics steps per walk command (20 ms)
GRAVITY = 9.81
MAX_ROBOTS = 6
