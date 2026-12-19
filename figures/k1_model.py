"""K1 visual model for the figures: converts the team's SimRobot meshes and puts the parts in a standing pose.

The meshes belong to the team's private code. They are converted into figures/meshes/, which git ignores.
"""
from pathlib import Path

import numpy as np

MESHES = Path(__file__).parent / "meshes"
DARK, LIGHT = "k1_dark", "k1_light"

# Standing pose of the team's kick and walk policies (rad), left side; the right side is mirrored
HIP, KNEE, ANKLE = -0.15, 0.3, -0.15
SHOULDER_PITCH, SHOULDER_ROLL, ELBOW = 0.2, -1.25, -0.5


def rotation(axis, angle):
    c, s = np.cos(angle), np.sin(angle)
    return {"x": np.array([[1, 0, 0], [0, c, -s], [0, s, c]]), "y": np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]), "z": np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])}[axis]


class Frame:
    """Position and orientation of one body part."""

    def __init__(self, r=np.eye(3), p=np.zeros(3)):
        self.r, self.p = r, np.asarray(p, float)

    def move(self, x=0.0, y=0.0, z=0.0):
        return Frame(self.r, self.p + self.r @ np.array([x, y, z]))

    def turn(self, axis, angle):
        return Frame(self.r @ rotation(axis, angle), self.p)


def standing_parts():
    """(mesh file, frame, colour) for every part. Joint positions are from K1_new.rsi3."""
    trunk = Frame()
    neck = trunk.move(0.0056, 0, 0.2479)
    parts = [("Trunk_1", trunk, "jersey"), ("Head_1_2", neck.move(z=-0.033), DARK), ("Head_2_4", neck, DARK)]
    for s, names in ((1, ("Left", "12 13 14 15 16 17", "4 5 6 7")), (-1, ("Right", "18 19 20 21 22 23", "8 9 10 11"))):
        side, legs, arms = names[0], names[1].split(), names[2].split()
        hip = trunk.move(0, s * 0.096, -0.077).turn("y", HIP)
        thigh = hip.move(0.012, 0, -0.026)
        knee = thigh.move(-0.014, 0, -0.1655).turn("y", KNEE)
        foot = knee.move(0, 0, -0.24519).turn("y", ANKLE)
        parts += [(f"{side}_Hip_Pitch_{legs[0]}", hip, DARK), (f"{side}_Hip_Roll_{legs[1]}", thigh.move(-0.012), DARK), (f"{side}_Hip_Yaw_{legs[2]}", thigh.move(z=-0.0485), LIGHT),
                  (f"{side}_Shank_{legs[3]}", knee, LIGHT), (f"{side}_Ankle_Cross_{legs[4]}", foot, DARK), (f"{side}_Foot_{legs[5]}", foot, DARK)]
        shoulder = trunk.move(0, s * 0.145, 0.1845).turn("y", SHOULDER_PITCH)
        arm = shoulder.move(0.0025, 0, -0.0135).turn("x", s * SHOULDER_ROLL)
        elbow = arm.move(0, s * 0.165928).turn("z", s * ELBOW)
        parts += [(f"{side}_Arm_1_{arms[0]}", shoulder.move(0, -s * 0.068), "jersey"), (f"{side}_Arm_2_{arms[1]}", arm, "jersey"), (f"{side}_Arm_3_{arms[2]}", arm.move(0, s * 0.044428), LIGHT), (f"{side}_Arm_4_{arms[3]}", elbow, DARK)]
    return parts


def section(text, tag):
    start = text.index(">", text.index(f"<{tag}")) + 1
    return text[start : text.index(f"</{tag}>")].split()


def convert(reboost):
    """Read the .rsi3 meshes from a reboost folder (read only) and save them as .obj files."""
    source = Path(reboost) / "Config/Scenes/Includes/K1"
    MESHES.mkdir(exist_ok=True)
    for name, _, _ in standing_parts():
        target = MESHES / f"{name}.obj"
        if target.exists():
            continue
        text = (source / f"{name}.rsi3").read_text()
        vertices, normals = (np.array(section(text, tag), float).reshape(-1, 3) for tag in ("Vertices", "Normals"))
        corners = np.array(section(text, "Triangles"), int).reshape(-1, 3, 2) + 1  # vertex and normal number of each corner
        lines = [f"v {x:.6f} {y:.6f} {z:.6f}" for x, y, z in vertices] + [f"vn {x:.5f} {y:.5f} {z:.5f}" for x, y, z in normals]
        lines += ["f " + " ".join(f"{v}//{n}" for v, n in face) for face in corners]
        target.write_text("\n".join(lines))


def lowest_point():
    """Height of the lowest foot point below the trunk origin, so the feet can stand on the ground."""
    low = 0.0
    for name, frame, _ in standing_parts():
        if "Foot" in name:
            points = np.array([line.split()[1:] for line in (MESHES / f"{name}.obj").read_text().splitlines() if line.startswith("v ")], float)
            low = min(low, (points @ frame.r.T + frame.p)[:, 2].min())
    return -low


def assets():
    return "".join(f'<mesh name="{name}" file="{name}.obj" inertia="shell"/>' for name, _, _ in standing_parts())


def files():
    return {f"{name}.obj": (MESHES / f"{name}.obj").read_bytes() for name, _, _ in standing_parts()}


def visual(jersey):
    """Function that draws one K1. jersey: team name -> material name."""
    height, parts = lowest_point(), standing_parts()

    def draw(name, team):
        out = []
        for mesh, frame, colour in parts:
            x, y = frame.r[:, 0], frame.r[:, 1]
            material = jersey[team] if colour == "jersey" else colour
            out.append(f'<geom type="mesh" mesh="{mesh}" pos="{frame.p[0]:.5f} {frame.p[1]:.5f} {frame.p[2] + height:.5f}" xyaxes="{" ".join(f"{v:.6f}" for v in (*x, *y))}" material="{material}" contype="0" conaffinity="0" mass="0" group="2"/>')
        return out

    return draw
