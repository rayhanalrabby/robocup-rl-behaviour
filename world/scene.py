"""Builds the MuJoCo scene from the constants: field, goals, ball and up to 6 K1 robots.

The plain scene is for training. Showcase visuals are passed in as extra text (see showcase.py),
so geometry and physics are always the same.
"""
from math import cos, pi, sin

from world.ball import ROLLING_FRICTION
from world.constants import *

# Collision bits: what each kind of object is. The ball hits everything, robots ignore the floor.
BALL, LEGS, ARMS = 1, 2, 4
TEAM_COLOURS = {"own": "0 0.216 0.443 1", "opponent": "0.902 0.49 0.133 1"}  # navy #003771 and orange


def fmt(values):
    return " ".join(f"{v:.5g}" for v in values)


def strip(points, width):
    """Flat strip of the given width along a list of points: vertices and faces, facing up."""
    vertices, faces = [], []
    for i, (x, y) in enumerate(points):
        x0, y0 = points[max(0, i - 1)]
        x1, y1 = points[min(len(points) - 1, i + 1)]
        length = ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5
        nx, ny = -(y1 - y0) / length * width / 2, (x1 - x0) / length * width / 2
        vertices += [(x + nx, y + ny), (x - nx, y - ny)]
        if i:
            a = 2 * i
            faces += [(a - 2, a - 1, a + 1), (a - 2, a + 1, a)]
    return vertices, faces


def arc(x, y, radius, start, end, parts):
    return [(x + radius * cos(start + (end - start) * i / parts), y + radius * sin(start + (end - start) * i / parts)) for i in range(parts + 1)]


def field_lines():
    """All field lines as one mesh, so they cannot flicker against each other."""
    half, strips = LINE_WIDTH / 2, []
    for side in (-1, 1):
        strips.append([(-HALF_LENGTH - half, side * HALF_WIDTH), (HALF_LENGTH + half, side * HALF_WIDTH)])
        strips.append([(side * HALF_LENGTH, -HALF_WIDTH), (side * HALF_LENGTH, HALF_WIDTH)])
        for x, y in ((GOAL_AREA_X, GOAL_AREA_Y), (PENALTY_AREA_X, PENALTY_AREA_Y)):
            strips.append([(side * x, -y - half), (side * x, y + half)])
            strips += [[(side * x, s * y), (side * HALF_LENGTH, s * y)] for s in (-1, 1)]
        strips.append([(side * PENALTY_MARK_X - MARK_SIZE / 2, 0), (side * PENALTY_MARK_X + MARK_SIZE / 2, 0)])
        strips.append([(side * PENALTY_MARK_X, -MARK_SIZE / 2), (side * PENALTY_MARK_X, MARK_SIZE / 2)])
    strips.append([(0, -HALF_WIDTH), (0, HALF_WIDTH)])
    strips.append([(-MARK_SIZE / 2, 0), (MARK_SIZE / 2, 0)])
    strips.append(arc(0, 0, CENTRE_CIRCLE, 0, 2 * pi, 128))
    for x, y, start in ((-1, -1, 0), (1, -1, pi / 2), (1, 1, pi), (-1, 1, 1.5 * pi)):
        strips.append(arc(x * HALF_LENGTH, y * HALF_WIDTH, CORNER_ARC, start, start + pi / 2, 24))
    vertices, faces = [], []
    for points in strips:
        v, f = strip(points, LINE_WIDTH)
        faces += [tuple(len(vertices) + k for k in face) for face in f]
        vertices += v
    return vertices, faces


def goal_xml(side, name, look):
    """Posts, crossbar and solid (invisible in the showcase) net walls."""
    x, back, depth = side * GOAL_POST_X, side * GOAL_BACK_X, GOAL_BACK_X - GOAL_POST_X
    middle, hit = (x + back) / 2, f'contype="0" conaffinity="{BALL | LEGS | ARMS}"'
    out = [f'<geom name="{name}_post_{s}" type="cylinder" fromto="{x} {y} 0 {x} {y} {GOAL_HEIGHT}" size="{POST_RADIUS}" {hit} {look["post"]}/>' for s, y in (("left", GOAL_POST_Y), ("right", -GOAL_POST_Y))]
    out.append(f'<geom name="{name}_crossbar" type="capsule" fromto="{x} {-GOAL_POST_Y} {GOAL_HEIGHT} {x} {GOAL_POST_Y} {GOAL_HEIGHT}" size="{POST_RADIUS}" {hit} {look["post"]}/>')
    out.append(f'<geom name="{name}_net_back" type="box" pos="{back} 0 {GOAL_HEIGHT / 2}" size="0.01 {GOAL_POST_Y} {GOAL_HEIGHT / 2}" {hit} {look["net"]}/>')
    out += [f'<geom name="{name}_net_{s}" type="box" pos="{middle:.4f} {y} {GOAL_HEIGHT / 2}" size="{depth / 2:.4f} 0.01 {GOAL_HEIGHT / 2}" {hit} {look["net"]}/>' for s, y in (("left", GOAL_POST_Y), ("right", -GOAL_POST_Y))]
    return out


def robot_xml(name, team, look, visual):
    """One K1: slides in x and y and turns. Feet and shins stop the ball, the arms keep robots apart."""
    legs = LEGS_TOP / 2
    return [
        f'<body name="{name}">',
        f'<joint name="{name}_x" type="slide" axis="1 0 0"/><joint name="{name}_y" type="slide" axis="0 1 0"/><joint name="{name}_yaw" type="hinge" axis="0 0 1"/>',
        f'<inertial pos="0 0 0" mass="{ROBOT_MASS}" diaginertia="1 1 {ROBOT_TURN_INERTIA}"/>',
        f'<geom name="{name}_legs" type="box" pos="0 0 {legs + 0.0025}" size="{LEGS_DEPTH / 2} {LEGS_WIDTH / 2} {legs - 0.0025}" contype="{LEGS}" conaffinity="{BALL | LEGS}" {look["robot"](team)}/>',
        f'<geom name="{name}_arms" type="capsule" fromto="0 {ARMS_RADIUS - ARMS_WIDTH / 2:.4f} {ARMS_HEIGHT} 0 {ARMS_WIDTH / 2 - ARMS_RADIUS:.4f} {ARMS_HEIGHT}" size="{ARMS_RADIUS}" contype="{ARMS}" conaffinity="{BALL | ARMS}" {look["robot"](team)}/>',
        *visual(name, team), '</body>']


def plain_robot(name, team):
    """Simple head and nose so you can see which way the robot faces."""
    return [f'<geom type="capsule" fromto="0 0 0.55 0 0 0.86" size="0.08" contype="0" conaffinity="0" mass="0" rgba="{TEAM_COLOURS[team]}"/>',
            '<geom type="box" pos="0.09 0 0.86" size="0.03 0.03 0.02" contype="0" conaffinity="0" mass="0" rgba="1 1 0 1"/>']


PLAIN = {"post": 'rgba="1 1 1 1"', "net": 'rgba="0.9 0.9 0.9 0.25"', "robot": lambda team: f'rgba="{TEAM_COLOURS[team]}"',
         "ball": 'rgba="1 1 1 1"', "floor": 'rgba="0.2 0.5 0.2 1"', "lines": 'rgba="1 1 1 1"'}


def robot_names(own, opponents):
    return [(f"own{i + 1}", "own") for i in range(own)] + [(f"opponent{i + 1}", "opponent") for i in range(opponents)]


def build_xml(own=1, opponents=0, look=PLAIN, robot_visual=plain_robot, head="", assets="", extras="", ball_extras=""):
    """The whole scene as MuJoCo XML."""
    if own + opponents > MAX_ROBOTS:
        raise ValueError(f"At most {MAX_ROBOTS} robots")
    robots = robot_names(own, opponents)
    vertices, faces = field_lines()
    lines = " ".join(fmt((x, y, 0)) for x, y in vertices)
    body = [
        f'<geom name="floor" type="plane" size="{BORDER_X} {BORDER_Y} 0.1" contype="0" conaffinity="{BALL}" friction="0.8 0.005 {ROLLING_FRICTION:.8f}" {look["floor"]}/>',
        f'<geom name="lines" type="mesh" mesh="lines" pos="0 0 0.002" contype="0" conaffinity="0" {look["lines"]}/>',
        *goal_xml(-1, "own_goal", look), *goal_xml(1, "opponent_goal", look),
        f'<body name="ball" pos="0 0 {BALL_RADIUS}"><freejoint name="ball"/><geom name="ball" type="sphere" size="{BALL_RADIUS}" mass="{BALL_MASS}" condim="6" contype="{BALL}" conaffinity="0" friction="0.8 0.005 {ROLLING_FRICTION:.8f}" {look["ball"]}/>{ball_extras}</body>']
    for name, team in robots:
        body += robot_xml(name, team, look, robot_visual)
    motors = [f'<velocity name="{name}_{axis}" joint="{name}_{axis}" kv="{kv}" forcerange="-{f} {f}"/>' for name, _ in robots for axis, kv, f in (("x", 1500, 250), ("y", 1500, 250), ("yaw", 20, 60))]
    return "\n".join([
        '<mujoco model="k1_world">',
        f'<option timestep="{PHYSICS_DT}" gravity="0 0 -{GRAVITY}" integrator="Euler" cone="elliptic" impratio="10"><flag island="disable"/></option>',
        '<statistic center="0 0 0" extent="9"/>', head,
        f'<asset><mesh name="lines" inertia="shell" vertex="{lines}" face="{" ".join(str(k) for f in faces for k in f)}"/>{assets}</asset>',
        '<worldbody>', extras or '<light directional="true" pos="0 0 10" dir="0 0.3 -1" diffuse="0.8 0.8 0.8"/>', *body, '</worldbody>',
        '<actuator>', *motors, '</actuator>', '</mujoco>'])
