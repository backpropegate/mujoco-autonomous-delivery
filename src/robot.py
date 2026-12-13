"""Closed-loop control of a two-wheel cart in a known warehouse layout."""
import math
import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

if sys.platform.startswith("linux") and not os.getenv("DISPLAY"):
    os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco as mj
import numpy as np

FPS = 20
GOAL_RADIUS = 0.15


# Each box is (center x, center y, half-width, half-depth), in metres.
SHELVES = {
    "island": [(0, 0, .94, .36)],
    "aisle": [(-1.50, 0, .92, .53), (1.50, 0, .92, .53)],
    "slalom": [(.99, -.82, 1.34, .18), (-.99, .52, 1.34, .18)],
}
TITLES = {"island": "中央の棚を迂回", "aisle": "棚の間の狭い通路", "slalom": "千鳥配置の棚をＳ字走行"}


def add_shelf(world, number, x, y, w, h):
    """One solid collider per rack. The trim and boxes are visual details."""
    rack = ET.SubElement(world, "body", pos=f"{x} {y} 0")
    ET.SubElement(rack, "geom", name=f"shelf{number}", pos="0 0 .20",
                  size=f"{w} {h} .20", rgba=".12 .21 .30 1")

    def paint(pos, size, color):
        ET.SubElement(rack, "geom", {"class": "paint", "pos": pos, "size": size, "rgba": color})

    for edge in (-h, h):
        paint(f"0 {edge} .41", f"{w} .018 .012", "1 .65 .12 1")
    columns, rows = int(w / .38), max(1, int(h / .24))
    for i in range(columns):
        for j in range(rows):
            cx = -w + (2*i + 1)*w/columns
            cy = -h + (2*j + 1)*h/rows
            color = (".34 .51 .62 1", ".64 .43 .26 1", ".44 .59 .68 1")[(i+j+number) % 3]
            paint(f"{cx} {cy} .465", f"{w/columns-.045} {h/rows-.05} .065", color)
            paint(f"{cx} {cy} .532", f".034 {h/rows-.05} .002", ".91 .84 .69 1")


def warehouse(layout):
    scene = ET.parse(Path(__file__).with_name("robot.xml"))
    world = scene.find("worldbody")
    for i, box in enumerate(SHELVES[layout]):
        add_shelf(world, i, *box)
    return mj.MjModel.from_xml_string(ET.tostring(scene.getroot(), encoding="unicode"))


def route(model, layout, digit):
    if digit not in (1, 2, 3):
        raise ValueError(f"No dock for {digit}. Stop and check the label.")
    goal = model.geom(f"dock{digit}").pos[:2].copy()
    for n in (1, 2, 3):
        model.geom(f"dock{n}").rgba[:] = (.02, .68, .59, 1) if n == digit else (.46, .55, .63, 1)
    # Known clear corridors. The final destination always comes from the CNN.
    if layout == "island":
        side = 1.54 if goal[0] > 0 else -1.54
        points = [(side, -.94), (side, .98)]
    elif layout == "aisle":
        points = [(0, -1.13), (0, 1.10)]
    elif layout == "slalom":
        points = [(-.96, -1.42), (-.96, -.15), (.96, -.15), (.96, 1.14)]
    else:
        raise ValueError(layout)
    return np.array([*points, goal])


def wheels(cart, target):
    dx, dy = target - cart.xpos[:2]
    # Local +Y points forward. Signed angle from heading to waypoint.
    fx, fy = cart.xmat.reshape(3, 3)[:2, 1]
    error = math.atan2(fx * dy - fy * dx, fx * dx + fy * dy)
    v = min(.35, 1.6 * math.hypot(dx, dy)) if abs(error) < .35 else 0
    omega = np.clip(4 * error, -1.55, 1.55)
    return np.array([v - .24 * omega, v + .24 * omega]) / .1


def drive(model, layout, digit, start_x=0.0):
    """Record simulated states at video frequency, checking contacts every step."""
    targets = route(model, layout, digit)
    data = mj.MjData(model)
    data.qpos[0] = start_x
    mj.mj_forward(model, data)
    cart = data.body("cart")
    obstacles = {model.geom(f"shelf{i}").id for i in range(len(SHELVES[layout]))}
    states = []
    phase = 0
    stride = round(1 / (FPS * model.opt.timestep))
    for step in range(35 * FPS * stride):
        if step % stride == 0:
            states.append(data.qpos.copy())
        if phase < len(targets):
            if np.linalg.norm(cart.xpos[:2] - targets[phase]) < .10:
                phase += 1
        if phase == len(targets):
            data.ctrl[:] = 0
            if step % stride == 0 and np.linalg.norm(data.qvel[:6]) < .02:
                break
        elif step % 5 == 0:
            data.ctrl[:] = wheels(cart, targets[phase])
        mj.mj_step(model, data)
        if data.ncon and not obstacles.isdisjoint(data.contact.geom.flat):
            raise RuntimeError("Shelf collision")
    else:
        raise RuntimeError(f"Timeout at {cart.xpos}, phase {phase}")
    distance = float(np.linalg.norm(states[-1][:2] - targets[-1]))
    if not distance <= GOAL_RADIUS:
        raise RuntimeError("Stopped outside delivery zone")
    return np.array(states), distance
