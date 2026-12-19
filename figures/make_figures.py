"""Makes every report figure: python figures/make_figures.py

Needs a local copy of reboost for the K1 meshes (read only, only the first time). Pictures go to figures/.
"""
import argparse
import os
import sys
from math import cos, degrees, pi, sin
from pathlib import Path

if sys.platform == "linux":
    os.environ.setdefault("MUJOCO_GL", "egl")  # off-screen rendering; use MUJOCO_GL=osmesa if this fails
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Wedge

from figures import k1_model
from figures.showcase import NAVY, ORANGE, showcase
from world.constants import VIEW_ANGLE, VIEW_RANGE
from world.world import World

OUT = Path(__file__).parent
TEAL = "#006778"
MM = 1 / 25.4
WIDTH, DPI = 160, 400  # mm text width; 400 dpi gives 2520 pixels
WIDE, HIGH = 4800, 2700  # rendered at twice the final size, then reduced for smooth edges
METRES_HIGH = 9.6  # height of the top-down view

# The moment shown in Figure 2.1: x, y, heading. Own team (navy) defends, opponents (orange) attack.
GOALKEEPER, DEFENDER = (-6.70, 0.15, 0.0), (-4.75, 0.35, -0.35)
PASSER, RECEIVER = (-3.25, 1.65, -1.70), (-3.60, -1.65, 1.48)
BALL_AT = (-3.46, -0.35)


def set_font():
    """Caladea has the same letter widths as Cambria."""
    names = {f.name for f in font_manager.fontManager.ttflist}
    found = next((n for n in ("Caladea", "Cambria", "DejaVu Serif") if n in names), "serif")
    if found not in ("Caladea", "Cambria"):
        print("Caladea is not installed (package fonts-crosextra-caladea), using", found)
    plt.rcParams.update({"font.family": found, "font.size": 9})


def render(world, camera, cut_out=False):
    """Picture of the scene without the collision shapes. cut_out: only the robots and the ball, the rest see-through."""
    options = mujoco.MjvOption()
    options.geomgroup[3] = 0
    renderer = mujoco.Renderer(world.model, HIGH, WIDE)
    renderer.update_scene(world.data, camera, options)
    image = renderer.render()
    if cut_out:
        renderer.enable_segmentation_rendering()
        ids = renderer.render()
        moving = np.append(world.model.geom_bodyid > 0, False)  # everything that is not fixed to the field
        geom = np.where(ids[:, :, 1] == mujoco.mjtObj.mjOBJ_GEOM, ids[:, :, 0], -1)
        image = np.dstack([image, 255 * moving[geom].astype(np.uint8)])
    renderer.close()
    return image


def team_situation(**options):
    xml, files = showcase(2, 2, **options)
    world = World(2, 2, xml=xml, assets=files)
    world.reset([GOALKEEPER, DEFENDER, PASSER, RECEIVER], BALL_AT)
    return world


def environment_view():
    camera = mujoco.MjvCamera()
    camera.lookat[:] = [-4.78, -0.12, 0.33]
    camera.distance, camera.azimuth, camera.elevation = 5.25, 150, -16.5
    return render(team_situation(centre=(0.5, -4.5), reach=11.0), camera)


def top_view(empty=False, cut_out=False):
    """Straight down, without perspective."""
    camera = f'<camera name="top" pos="0 0 12" xyaxes="1 0 0 0 1 0" fovy="{METRES_HIGH}" projection="orthographic"/>'
    if empty:
        xml, files = showcase(0, 0, cameras=camera)
        world = World(0, 0, xml=xml, assets=files)
        world.reset([], (20, 20))  # ball out of sight
    else:
        world = team_situation(cameras=camera)
    return render(world, "top", cut_out)


def field_axes(fig, box, image, x_range, y_range=(-METRES_HIGH / 2, METRES_HIGH / 2)):
    """Axes in metres with the top-down picture behind them."""
    half = METRES_HIGH * WIDE / HIGH / 2
    ax = fig.add_axes(box)
    ax.imshow(image, extent=(-half, half, -METRES_HIGH / 2, METRES_HIGH / 2), interpolation="antialiased")
    ax.set(xlim=x_range, ylim=y_range, xticks=[], yticks=[])
    for spine in ax.spines.values():
        spine.set(linewidth=0.5, color="0.4")
    return ax


def note(ax, x, y, text, size=8, colour="0.1", align="center"):
    ax.text(x, y, text, fontsize=size, color=colour, ha=align, va="center", zorder=6, bbox={"boxstyle": "round,pad=0.22", "facecolor": "white", "alpha": 0.9, "linewidth": 0})


def draw_situation(ax, players, size=8):
    """The goalkeeper's view, the pass and the labels. players: cut-out of the robots and ball, drawn on top of the view."""
    half_width = METRES_HIGH * WIDE / HIGH / 2
    limits = ax.get_xlim(), ax.get_ylim()
    ax.imshow(players, extent=(-half_width, half_width, -METRES_HIGH / 2, METRES_HIGH / 2), interpolation="antialiased", zorder=3.5)
    ax.set(xlim=limits[0], ylim=limits[1])
    x, y, heading = GOALKEEPER
    half = degrees(VIEW_ANGLE) / 2
    ax.add_patch(Wedge((x, y), VIEW_RANGE, degrees(heading) - half, degrees(heading) + half, facecolor=TEAL, alpha=0.38, linewidth=0, zorder=2))
    ax.add_patch(Wedge((x, y), VIEW_RANGE, degrees(heading) - half, degrees(heading) + half, facecolor="none", edgecolor=TEAL, linewidth=1.3, zorder=3))
    ball, passer, receiver = np.array(BALL_AT), np.array(PASSER[:2]), np.array(RECEIVER[:2])
    way = (receiver - passer) / np.linalg.norm(receiver - passer)
    ax.plot(*zip(passer + 0.25 * way, ball - 0.16 * way), color="white", linewidth=1.3, linestyle=(0, (2.5, 2)), zorder=4)
    ax.add_patch(FancyArrowPatch(ball + 0.16 * way, receiver - 0.22 * way, arrowstyle="-|>", mutation_scale=9, color="white", linewidth=1.6, shrinkA=0, shrinkB=0, zorder=4))
    ax.plot([x - 0.02, x + 0.1], [y - 0.36, -1.5], color=NAVY, linewidth=1.0, zorder=5)
    note(ax, -7.1, -1.66, "Goalkeeper", size, NAVY)
    note(ax, DEFENDER[0] - 0.05, DEFENDER[1] - 0.82, "Defender", size, NAVY)
    note(ax, PASSER[0] + 0.25, PASSER[1] + 0.5, "Attacker 1", size, "#A3500B")
    note(ax, RECEIVER[0] + 0.5, RECEIVER[1] - 0.5, "Attacker 2", size, "#A3500B")
    note(ax, ball[0] + 0.72, ball[1] - 0.1, "Pass", size)
    note(ax, -1.32, 3.78, "Goalkeeper's view\n105°, 5 m", size, TEAL)


def save(fig, name):
    fig.savefig(OUT / name, dpi=DPI)
    plt.close(fig)
    print("saved", OUT / name)


def make_environment(image):
    height = WIDTH * HIGH / WIDE
    fig = plt.figure(figsize=(WIDTH * MM, height * MM))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.imshow(image, interpolation="antialiased", aspect="auto")
    ax.axis("off")
    save(fig, "fig_2_1a_environment.png")


def make_view(image, players):
    height, half = WIDTH * HIGH / WIDE, METRES_HIGH * WIDE / HIGH / 2
    fig = plt.figure(figsize=(WIDTH * MM, height * MM))
    draw_situation(field_axes(fig, (0, 0, 1, 1), image, (-half, half)), players)
    save(fig, "fig_2_1b_view.png")


def make_combined(perspective, top, players):
    """Both pictures side by side: (a) cut to 3:2, (b) the defending half."""
    edge, gap, caption = 0.2, 3.0, 6.0  # mm
    picture = (WIDTH - gap - 2 * edge) / 2.5  # height, so that 1.5 x height + gap + height fills the width
    total = picture + caption + edge
    fig = plt.figure(figsize=(WIDTH * MM, total * MM))
    cut = round(HIGH * 1.5)
    left = round((WIDE - cut) * 0.52)
    ax = fig.add_axes((edge / WIDTH, caption / total, 1.5 * picture / WIDTH, picture / total))
    ax.imshow(perspective[:, left : left + cut], interpolation="antialiased", aspect="auto")
    ax.set(xticks=[], yticks=[])
    for spine in ax.spines.values():
        spine.set(linewidth=0.5, color="0.4")
    box = ((edge + 1.5 * picture + gap) / WIDTH, caption / total, picture / WIDTH, picture / total)
    draw_situation(field_axes(fig, box, top, (-8.3, -8.3 + METRES_HIGH)), players, size=7)
    fig.text(0.75 * picture / WIDTH, 1.2 / total, "(a)", ha="center", va="bottom", fontsize=9)
    fig.text((1.5 * picture + gap + picture / 2) / WIDTH, 1.2 / total, "(b)", ha="center", va="bottom", fontsize=9)
    save(fig, "fig_2_1_combined.png")


def goalkeeper_episodes(count=50):
    """Start conditions of the first episodes of the version 1 goalkeeper environment, full stage."""
    from envs.goalie_env import GOAL_X, GoalieEnv, roll_distance
    env, rows = GoalieEnv(stage="full"), []
    for seed in range(count):
        env.reset(seed=seed)
        (gx, gy), heading, _ = env._keeper()
        while env.shot_time is None:
            env.step(np.array([0.0, 0.0, 0.0, -1.0]))
        ball, velocity = env._ball()
        speed = np.linalg.norm(velocity)
        direction = velocity / speed
        length = min(roll_distance(speed), (GOAL_X - ball[0]) / direction[0])
        rows.append((gx, gy, heading, ball, ball + direction * length, env.shot_on_target))
    return rows


def make_randomisation(image):
    rows, side = goalkeeper_episodes(), 104  # mm
    fig = plt.figure(figsize=(WIDTH * MM, side * MM))
    ax = field_axes(fig, (0, 0, side / WIDTH, 1), image, (-8.3, -8.3 + METRES_HIGH))
    for gx, gy, heading, ball, end, on_target in rows:
        ax.plot(*zip(ball, end), color=ORANGE if on_target else "white", linewidth=0.9, linestyle="-" if on_target else (0, (3, 2)), alpha=0.95, zorder=3)
    ax.plot(*zip(*(row[3] for row in rows)), "o", markersize=3.6, markerfacecolor="white", markeredgecolor="black", markeredgewidth=0.7, zorder=7)
    for gx, gy, heading, *_ in rows:
        tip, back = np.array([cos(heading), sin(heading)]), 2.5
        corners = [np.array([gx, gy]) + 0.15 * np.array([cos(heading + a), sin(heading + a)]) for a in (0, back, -back)]
        ax.add_patch(plt.Polygon(corners, facecolor=NAVY, edgecolor="white", linewidth=0.4, zorder=6))
    on = sum(row[5] for row in rows)
    keys = [Line2D([], [], marker=(3, 0, -90), linestyle="", markersize=10, markerfacecolor=NAVY, markeredgecolor="white", label="Goalkeeper start,\npointing where it faces"),
            Line2D([], [], marker="o", linestyle="", markersize=4.5, markerfacecolor="white", markeredgecolor="black", label="Ball start"),
            Line2D([], [], color=ORANGE, linewidth=1.6, label=f"Shot on target ({on})"),
            Line2D([], [], color="0.55", linewidth=1.6, linestyle=(0, (3, 2)), label=f"Shot wide or too short ({len(rows) - on}),\nwhite on the field")]
    fig.legend(handles=keys, loc="center left", bbox_to_anchor=(side / WIDTH + 0.01, 0.5), frameon=False, fontsize=9, labelspacing=1.3, handlelength=1.8, title=f"{len(rows)} random episodes", title_fontsize=10, alignment="left")
    save(fig, "fig_2_2_randomisation.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reboost", default=str(Path.home() / "robocup/reboost"), help="reboost folder, only read, for the K1 meshes")
    args = parser.parse_args()
    k1_model.convert(args.reboost)
    set_font()
    perspective, players = environment_view(), top_view(cut_out=True)
    top = players[:, :, :3]
    make_environment(perspective)
    make_view(top, players)
    make_combined(perspective, top, players)
    make_randomisation(top_view(empty=True))
