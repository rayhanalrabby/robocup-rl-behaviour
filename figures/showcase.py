"""The showcase look for figures: turf, nets, a black and white ball, K1 meshes and soft light.

Only visuals are added. Geometry and physics come from world/scene.py unchanged. Never use this for training.
"""
import itertools
from io import BytesIO

import numpy as np
from PIL import Image

from figures import k1_model
from world.constants import *
from world.scene import build_xml, fmt

HIDDEN = 'group="3" rgba="0 0 0 0"'  # collision shapes, switched off when rendering
NAVY, ORANGE = "#003771", "#E67D22"
JERSEYS = {"own": "jersey_own", "opponent": "jersey_opponent"}


def rgb(colour):
    return " ".join(f"{int(colour[i : i + 2], 16) / 255:.3f}" for i in (1, 3, 5))


def turf_image():
    """Artificial turf: subtle two-tone mowing stripes, one metre wide, with a fine grass grain."""
    rng, scale = np.random.default_rng(0), 400  # pixels per metre
    width, height = int(2 * BORDER_X * scale), int(2 * BORDER_Y * scale)
    noise = rng.standard_normal((height, width), np.float32)
    noise += np.roll(noise, 1, axis=1)
    grain = sum(np.roll(noise, k, axis=0) for k in range(9)) * 34 / 18  # blades: longer than they are wide
    patches = Image.fromarray(rng.normal(0, 3.5, (height // 40, width // 40)).astype(np.float32)).resize((width, height), Image.BICUBIC)
    grain += np.asarray(patches)
    stripe = ((np.arange(width) / scale - BORDER_X) // 1 % 2).astype(int)
    colours = np.array([[66, 109, 60], [77, 122, 70]], np.float32)  # dark and light stripe
    return np.clip(colours[stripe][None, :, :] + grain[:, :, None], 0, 255).astype(np.uint8)


def png(image):
    file = BytesIO()
    Image.fromarray(image).save(file, "PNG", compress_level=1)
    return file.getvalue()


def mesh(name, vertices, faces):
    return f'<mesh name="{name}" inertia="shell" vertex="{" ".join(fmt(v) for v in vertices)}" face="{" ".join(str(k) for f in faces for k in f)}"/>'


def ball_panels():
    """Classic ball: 12 black pentagons and the seams between the 20 white hexagons."""
    g = (1 + 5**0.5) / 2
    corners = [np.array(p, float) / np.sqrt(1 + g * g) for a, b in itertools.product((-1, 1), (-g, g)) for p in ((0, a, b), (a, b, 0), (b, 0, a))]
    near = min(np.linalg.norm(corners[0] - c) for c in corners[1:]) + 1e-6
    unit = lambda p: p / np.linalg.norm(p)
    patches, patch_faces, seams, seam_faces = [], [], [], []
    for centre in corners:
        around = [c for c in corners if 1e-6 < np.linalg.norm(c - centre) < near]
        side = unit(np.cross(centre, [0.3, 0.5, 0.8]))
        around.sort(key=lambda c: np.arctan2(np.dot(np.cross(side, c - centre), centre), np.dot(side, c - centre)))
        ring = [centre + (c - centre) / 3 for c in around]
        for a, b in zip(ring, ring[1:] + ring[:1]):  # each of the 5 triangles is split finely so it follows the sphere
            n, start, index = 8, len(patches), {}
            for i in range(n + 1):
                for j in range(n + 1 - i):
                    index[i, j] = start + len(index)
                    patches.append(unit(centre + (a - centre) * i / n + (b - centre) * j / n) * BALL_RADIUS * 1.003)
            for i in range(n):
                for j in range(n - i):
                    patch_faces.append((index[i, j], index[i + 1, j], index[i, j + 1]))
                    if i + j < n - 1:
                        patch_faces.append((index[i + 1, j], index[i + 1, j + 1], index[i, j + 1]))
        for c in around:
            if tuple(c) > tuple(centre):
                a, b, start = centre + (c - centre) / 3, c + (centre - c) / 3, len(seams)
                across = unit(np.cross(a, b)) * 0.009
                for i in range(9):
                    p = unit(a + (b - a) * i / 8)
                    seams += [unit(p + across) * BALL_RADIUS * 1.002, unit(p - across) * BALL_RADIUS * 1.002]
                    if i:
                        k = start + 2 * i
                        seam_faces += [(k - 2, k - 1, k + 1), (k - 2, k + 1, k)]
    return mesh("ball_black", patches, patch_faces) + mesh("ball_seams", seams, seam_faces)


def net_mesh(spacing=0.1, size=0.004):
    """Goal net as thin square cords, for the goal at +x. The other goal uses the same mesh turned around."""
    front, back, half, top = GOAL_POST_X, GOAL_BACK_X, GOAL_POST_Y, GOAL_HEIGHT
    ys, zs, xs = (np.linspace(a, b, round((b - a) / spacing) + 1) for a, b in ((-half, half), (0.0, top), (front, back)))
    cords = [((back, y, 0), (back, y, top)) for y in ys] + [((back, -half, z), (back, half, z)) for z in zs]
    for y in (-half, half):
        cords += [((front, y, z), (back, y, z)) for z in zs] + [((x, y, 0), (x, y, top)) for x in xs]
    cords += [((front, y, top), (back, y, top)) for y in ys] + [((x, -half, top), (x, half, top)) for x in xs]
    vertices, faces = [], []
    for a, b in cords:
        a, b = np.array(a, float), np.array(b, float)
        axis = np.argmax(np.abs(b - a))
        u, v = np.eye(3)[(axis + 1) % 3] * size / 2, np.eye(3)[(axis + 2) % 3] * size / 2
        k = len(vertices)
        vertices += [p + s * u + t * v for p in (a, b) for s, t in ((1, 1), (-1, 1), (-1, -1), (1, -1))]
        for i in range(4):
            j = (i + 1) % 4
            faces += [(k + i, k + j, k + 4 + j), (k + i, k + 4 + j, k + 4 + i)]
    return mesh("net", vertices, faces)


def goal_frames():
    """White bars that hold the net, and the net itself."""
    out = []
    for side, turn in ((1, "1 0 0 0"), (-1, "0 0 0 1")):
        front, back = side * GOAL_POST_X, side * GOAL_BACK_X
        bars = [((back, y, 0), (back, y, GOAL_HEIGHT)) for y in (-GOAL_POST_Y, GOAL_POST_Y)]
        for z in (0.02, GOAL_HEIGHT):
            bars += [((front, y, z), (back, y, z)) for y in (-GOAL_POST_Y, GOAL_POST_Y)] + [((back, -GOAL_POST_Y, z), (back, GOAL_POST_Y, z))]
        out += [f'<geom type="capsule" fromto="{fmt(a)} {fmt(b)}" size="0.014" material="post" contype="0" conaffinity="0" group="2"/>' for a, b in bars]
        out.append(f'<geom type="mesh" mesh="net" quat="{turn}" material="net" contype="0" conaffinity="0" group="2"/>')
    return out


def showcase(own, opponents, cameras="", centre=(8.6, -5.0), reach=19.0, shadows=16384):
    """Scene text and files for World(own, opponents, xml=..., assets=...).

    Shadows cover `reach` metres around `centre`. Keep the centre at the corner nearest the light (+x, -y):
    the flat turf shades itself on the other side of it.
    """
    look = {"post": 'material="post"', "net": HIDDEN, "robot": lambda team: HIDDEN, "ball": 'material="ball_white"', "floor": 'material="turf"', "lines": 'material="line"'}
    head = f"""
<visual>
<global offwidth="4800" offheight="2700"/>
<quality shadowsize="{shadows}" offsamples="8"/>
<headlight ambient="0.34 0.34 0.35" diffuse="0.12 0.12 0.12" specular="0 0 0"/>
<map znear="0.02" zfar="3.5" shadowclip="{reach / 9:.3f}"/>
</visual>"""
    materials = f"""
<texture name="sky" type="skybox" builtin="flat" rgb1="0.72 0.735 0.755" width="64" height="384"/>
<texture name="turf" type="2d" file="turf.png"/>
<material name="turf" texture="turf" texrepeat="1 1" specular="0" shininess="0"/>
<material name="line" rgba="0.97 0.97 0.97 1" specular="0" shininess="0"/>
<material name="post" rgba="0.97 0.97 0.97 1" specular="0.2" shininess="0.5" emission="0.28"/>
<material name="net" rgba="0.97 0.97 0.97 1" specular="0" shininess="0" emission="0.35"/>
<material name="ball_white" rgba="0.97 0.97 0.97 1" specular="0.25" shininess="0.5"/>
<material name="ball_black" rgba="0.06 0.06 0.07 1" specular="0.25" shininess="0.5"/>
<material name="k1_dark" rgba="0.17 0.18 0.20 1" specular="0.35" shininess="0.45"/>
<material name="k1_light" rgba="0.70 0.71 0.73 1" specular="0.3" shininess="0.45"/>
<material name="jersey_own" rgba="{rgb(NAVY)} 1" specular="0.15" shininess="0.3"/>
<material name="jersey_opponent" rgba="{rgb(ORANGE)} 1" specular="0.15" shininess="0.3"/>"""
    extras = f"""
<light name="key" type="directional" pos="{centre[0] + 5.6} {centre[1] - 5.6} 16" dir="-0.35 0.35 -1" diffuse="0.62 0.61 0.58" specular="0.35 0.35 0.35" castshadow="true"/>
<light name="fill" type="directional" pos="-4 -6 10" dir="0.5 0.5 -0.8" diffuse="0.20 0.21 0.23" specular="0 0 0" castshadow="false"/>
{"".join(goal_frames())}{cameras}"""
    ball = "".join(f'<geom type="mesh" mesh="{m}" material="ball_black" contype="0" conaffinity="0" mass="0" group="2"/>' for m in ("ball_black", "ball_seams"))
    xml = build_xml(own, opponents, look=look, robot_visual=k1_model.visual(JERSEYS), head=head, assets=materials + ball_panels() + net_mesh() + k1_model.assets(), extras=extras, ball_extras=ball)
    return xml, {"turf.png": png(turf_image()), **k1_model.files()}
