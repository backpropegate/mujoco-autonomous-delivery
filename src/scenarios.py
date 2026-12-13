"""Deterministic steering tests using the same MuJoCo loop as the delivery demo."""
import random

import numpy as np

from . import robot

GROUPS = ("Reverse", "Side crossing", "Narrow gate", "Posts", "Slalom", "U-turn", "Long aisle", "Blocked")


def make_case(group, i):
    seed = 30000 + 100*GROUPS.index(group) + i
    rng = random.Random(seed)
    u = rng.uniform
    yaw = [0, 90, -90, 180, u(-180, 180), u(-180, 180)][i % 6]
    start, goal = (u(-2.65, 2.65), -2.1), (u(-2.65, 2.65), 2.1)
    if group == "Reverse":
        start, goal = goal, start
        boxes = robot.random_shelves(seed)
    elif group == "Side crossing":
        start, goal = (-2.85, u(-1.9, 1.9)), (2.85, u(-1.9, 1.9))
        if i % 2:
            start, goal = goal, start
        boxes = [(x+u(-.14, .14), u(-.7, .7), u(.14, .3), u(.55, 1.05))
                 for x in (-1.75, -.58, .58, 1.75)]
    elif group in ("Narrow gate", "Blocked"):
        gap = .99 + .02*i if group == "Narrow gate" else 0.
        mid = u(-1.5, 1.5)
        left, right = mid-gap/2, mid+gap/2
        boxes = [((-3.2+left)/2, 0, (3.2+left)/2, .62),
                 ((3.2+right)/2, 0, (3.2-right)/2, .62)]
    elif group == "Posts":
        boxes = [(x+u(-.10, .10), y+u(-.08, .08), .14, .14)
                 for x in (-2.25, -.75, .75, 2.25) for y in (-1., 0., 1.)]
    elif group == "Slalom":
        reach = u(.25, 1.12)
        sign = (-1)**i
        boxes = [(side*(3.2-reach)/2, y, (3.2+reach)/2, .15)
                 for side, y in ((sign, -.75), (-sign, .75))]
    elif group == "U-turn":
        x = u(-.7, .7)
        start = (x+u(-.18, .18), u(-.1, .35))
        boxes = [(x, .96, 1.12, .15), (x-.97, -.17, .15, .98), (x+.97, -.17, .15, .98)]
    elif group == "Long aisle":
        length = 7 + i*.5
        start, goal = (0., -length/2), (0., length/2)
        # A straight 1.04 m corridor, well beyond typical training segment lengths.
        boxes = [(side*.72, 0, .20, length/2+.2) for side in (-1, 1)]
        yaw = 0
    return group, seed, start, goal, yaw, boxes


def warehouse_cases():
    rng = np.random.default_rng(2027)
    for i in range(40):
        code = list(robot.BAYS)[i % len(robot.BAYS)]
        start = (float(rng.uniform(-1.8, 1.8)), -1.98)
        yield "Warehouse", 20000+i, start, robot.BAYS[code], 0, robot.random_shelves(20000+i)


def aisle_cases():
    """Lengths 12.5 to 15 m in half-metre steps, including the 12.5 m reference."""
    return [make_case("Long aisle", i) for i in range(11, 17)]


def simulate(case, policy, max_segment):
    group, _, (x, y), goal, yaw, boxes = case
    if group == "Warehouse":
        code = next(key for key, bay in robot.BAYS.items() if bay == goal)
        return robot.drive(boxes, code, x, policy=policy, max_segment=max_segment)
    return robot.drive(boxes, 11, x, policy=policy, max_segment=max_segment,
                       bays={11: goal}, start_y=y, yaw_deg=yaw)
