"""Closed-loop control of a two-wheel cart in a known warehouse layout."""
import heapq
import math
import random
import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

if sys.platform.startswith("linux") and not os.getenv("DISPLAY"):
    os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco as mj
import numpy as np

SAMPLE_HZ = 10
GOAL_RADIUS = 0.15
BAYS = {code: ((i - 3.5) * .84, 1.92)
        for i, code in enumerate((11, 12, 13, 14, 21, 22, 23, 24))}
# Cart swept radius ~0.33 m, plus turning and waypoint tolerance.
CLEARANCE = .48
MAX_SEGMENT = 4.0  # metres between targets on the planned polyline


def random_shelves(seed):
    """Sample non-overlapping (x, y, half-width, half-depth) boxes in metres."""
    rng = random.Random(seed)
    count = rng.randint(4, 7)
    for _ in range(100):
        boxes = []
        for _ in range(150):
            w, h = rng.choice([(.28, .26), (.52, .22), (.25, .46), (.68, .23)])
            x = rng.uniform(-2.95 + w, 2.95 - w)
            y = rng.uniform(-1.31 + h, 1.17 - h)
            if any(abs(x-a) < w+u+.17 and abs(y-b) < h+v+.17 for a, b, u, v in boxes):
                continue
            boxes.append((x, y, w, h))
            if len(boxes) == count:
                # Start and dock rows are clear. One crossing connects all bays.
                if plan(boxes, (0, -1.98), BAYS[14]):
                    return boxes
                break
    raise RuntimeError(f"No traversable layout for seed {seed}")


def crosses(a, b, rect):
    """Does segment a + t*(b-a) enter the interior of a padded rectangle?"""
    lo, hi = 0., 1.
    for start, end, (lower, upper) in zip(a, b, rect):
        if start == end:
            if not lower < start < upper:
                return False
        else:
            t1, t2 = (lower-start)/(end-start), (upper-start)/(end-start)
            lo, hi = max(lo, min(t1, t2)), min(hi, max(t1, t2))
    return lo < hi


def padded_rectangles(boxes, margin):
    return [((x-w-margin, x+w+margin), (y-h-margin, y+h+margin))
            for x, y, w, h in boxes]


def plan(boxes, start, goal):
    """Dijkstra on visible pairs of expanded shelf corners, start and goal."""
    rects = padded_rectangles(boxes, CLEARANCE)
    corners = [(x, y) for xs, ys in rects for x in xs for y in ys if abs(x) <= 2.95]
    queue = [(0., start, [])]
    visited = set()
    while queue:
        length, point, path = heapq.heappop(queue)
        if point in visited:
            continue
        if point == goal:
            return path
        visited.add(point)
        for other in [goal, *corners]:
            if other in visited or any(crosses(point, other, r) for r in rects):
                continue
            heapq.heappush(queue, (length + math.dist(point, other), other, path + [other]))
    return []


def waypoints(start, path, max_segment=MAX_SEGMENT):
    """Subdivide each clear edge equally, preserving all corners and the final goal."""
    if max_segment is None:
        return path
    if not math.isfinite(max_segment) or max_segment <= 0:
        raise ValueError("Waypoint spacing must be positive and finite")
    targets = []
    for end in path:
        count = math.ceil(math.dist(start, end) / max_segment)
        for i in range(1, count):
            targets.append(tuple(a + (b-a)*i/count for a, b in zip(start, end)))
        targets.append(end)
        start = end
    return targets


def add_shelf(world, number, x, y, w, h):
    """One solid collider per rack. The trim and boxes are visual details."""
    rack = ET.SubElement(world, "body", pos=f"{x} {y} 0")
    ET.SubElement(rack, "geom", name=f"shelf{number}", pos="0 0 .20",
                  size=f"{w} {h} .20", rgba=".12 .21 .30 1")

    def paint(pos, size, color):
        ET.SubElement(rack, "geom", {"class": "paint", "pos": pos, "size": size, "rgba": color})

    for edge in (-h, h):
        paint(f"0 {edge} .41", f"{w} .018 .012", "1 .65 .12 1")
    columns, rows = max(1, round(w / .30)), max(1, round(h / .26))
    for i in range(columns):
        for j in range(rows):
            cx = -w + (2*i + 1)*w/columns
            cy = -h + (2*j + 1)*h/rows
            color = (".34 .51 .62 1", ".64 .43 .26 1", ".44 .59 .68 1")[(i+j+number) % 3]
            paint(f"{cx} {cy} .465", f"{w/columns-.045} {h/rows-.05} .065", color)
            paint(f"{cx} {cy} .532", f".034 {h/rows-.05} .002", ".91 .84 .69 1")


def add_docks(world, bays, active):
    for n, (x, y) in bays.items():
        color = ".02 .68 .59 1" if n in active else ".46 .55 .63 1"
        ET.SubElement(world, "geom", {"class": "paint", "name": f"dock{n}",
                      "pos": f"{x} {y} .002", "size": ".37 .37 .002", "rgba": color})


def warehouse(boxes, code, *, bays=BAYS):
    if code not in bays:
        raise ValueError(f"No dock for {code}. Stop and check the label.")
    scene = ET.parse(Path(__file__).with_name("robot.xml"))
    world = scene.find("worldbody")
    add_docks(world, bays, {code})
    for i, box in enumerate(boxes):
        add_shelf(world, i, *box)
    return mj.MjModel.from_xml_string(ET.tostring(scene.getroot(), encoding="unicode"))


def observation(cart, target):
    """Distance and signed direction to the next waypoint in the cart's frame."""
    dx, dy = target - cart.xpos[:2]
    fx, fy = cart.xmat.reshape(3, 3)[:2, 1]  # local +Y is forward
    angle = math.atan2(fx * dy - fy * dx, fx * dx + fy * dy)
    return math.hypot(dx, dy), math.sin(angle), math.cos(angle)


def wheels(v, omega):
    # Half-track 0.24 m and wheel radius 0.10 m.
    return np.array([v - .24 * omega, v + .24 * omega]) / .1


class ShelfCollision(RuntimeError):
    """Keep the final contact pose for replay without treating a collision as success."""

    def __init__(self, model, states, data):
        super().__init__("Shelf collision")
        self.model = model
        self.states = np.array([*states, data.qpos.copy()])
        self.seconds = data.time


def drive(boxes, code, start_x=0.0, *, policy, max_segment=MAX_SEGMENT,
          bays=BAYS, start_y=None, yaw_deg=0.):
    """Call the supplied steering policy at 100 Hz and log poses/commands at 10 Hz."""
    model = warehouse(boxes, code, bays=bays)
    start = (start_x, float(model.qpos0[1]) if start_y is None else start_y)
    targets = waypoints(start, plan(boxes, start, bays[code]), max_segment)
    if not targets:
        raise RuntimeError("No safe path to destination")
    data = mj.MjData(model)
    data.qpos[:2] = start
    angle = math.radians(yaw_deg)/2
    data.qpos[3:7] = [math.cos(angle), 0, 0, math.sin(angle)]
    mj.mj_forward(model, data)
    cart = data.body("cart")
    obstacles = {model.geom(f"shelf{i}").id for i in range(len(boxes))}
    states, commands = [], []
    phase = 0
    stride = round(1 / (SAMPLE_HZ * model.opt.timestep))
    for step in range(45 * SAMPLE_HZ * stride):
        while phase < len(targets) and np.linalg.norm(cart.xpos[:2] - targets[phase]) < .10:
            phase += 1
        arrived = phase == len(targets)
        if arrived:
            command = (0., 0.)
            data.ctrl[:] = 0
        elif step % 5 == 0:
            command = policy(observation(cart, targets[phase]))
            if not np.isfinite(command).all():
                raise ValueError("Invalid steering prediction")
            data.ctrl[:] = wheels(*command)
        if step % stride == 0:
            states.append(data.qpos.copy())
            commands.append(command)
            if arrived and np.linalg.norm(data.qvel[:6]) < .02:
                break
        mj.mj_step(model, data)
        if data.ncon and not obstacles.isdisjoint(data.contact.geom.flat):
            raise ShelfCollision(model, states, data)
    else:
        raise RuntimeError(f"Timeout at {cart.xpos}, phase {phase}")
    distance = float(np.linalg.norm(states[-1][:2] - targets[-1]))
    if not distance <= GOAL_RADIUS:
        raise RuntimeError("Stopped outside delivery zone")
    return model, np.array(states), np.array(commands), distance
