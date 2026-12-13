"""Shared MuJoCo world for independently dispatched, MLP-steered carts."""
from copy import deepcopy
from dataclasses import dataclass
from itertools import combinations, pairwise
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from . import robot, steering
from .robot import mj

# World coordinates in metres. Each job is (start, destination).
RACKS = [(x, y, .44, .36) for x in (-2.1, 2.1) for y in (-1.74, 1.74)]
CASES = {
    "Crossing": [((-2.2, 0), (2.2, 0)), ((0, -2.2), (0, 2.2))],
    "Head-on": [((-2.6, 0), (2.6, 0)), ((2.6, 0), (-2.6, 0))],
    "Shuttle": [((-.85, -1.65), (-.85, 2.2)), ((.85, -2.2), (.85, 2.2))],
    "Junction": [((-2.8, -.62), (2.8, -.62)), ((2.8, .62), (-2.8, .62)),
                 ((-.62, -2.2), (-.62, 2.2)), ((.62, 2.2), (.62, -2.2))],
}
DT = .1  # coordination interval, seconds
SPEED = steering.LIMITS[0]
BUFFER = .82  # centre-to-centre spacing, including braking margin
# Existing leg only: 0.334 m swept cart radius plus ~10 cm tracking margin.
EXIT_CLEARANCE = .44
LOOKAHEAD = 3.0
LIMIT = 45.
COLOURS = ["#037f79", "#cc5922", "#6654bd", "#2563af"]


def world(jobs, shuttle, racks, codes):
    """Clone the original cart, including its wheel joints and motors, per job."""
    root = ET.parse(Path(__file__).with_name("robot.xml")).getroot()
    scene, motors = root.find("worldbody"), root.find("actuator")
    template = scene.find("body")
    scene.remove(template)
    actuators = list(motors)
    motors.clear()
    for i, (start, goal) in enumerate(jobs):
        cart = deepcopy(template)
        yaw = 0. if codes else math.atan2(start[0]-goal[0], goal[1]-start[1])
        cart.attrib.update(name=f"cart{i}", pos=f"{start[0]} {start[1]} .105",
                           quat=f"{math.cos(yaw/2)} 0 0 {math.sin(yaw/2)}")
        for joint in cart.iter("joint"):
            joint.set("name", joint.get("name") + str(i))
        scene.append(cart)
        for original in actuators:
            motor = deepcopy(original)
            motor.set("joint", motor.get("joint") + str(i))
            motors.append(motor)
    if codes:
        robot.add_docks(scene, robot.BAYS, codes)
    for i, box in enumerate(racks):
        robot.add_shelf(scene, i, *box)
    if shuttle:
        body = ET.SubElement(scene, "body", name="shuttle", mocap="true", pos="-3.15 0 .20")
        ET.SubElement(body, "geom", size=".28 .22 .20", rgba=".9 .3 .1 1")
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


def route(start, goal, boxes=RACKS):
    start = tuple(start)
    return robot.waypoints(start, robot.plan(boxes, start, goal))


def parked_cart(point):
    """Allow space for braking and waypoint tolerance after planner inflation."""
    half = BUFFER + .18 - robot.CLEARANCE
    return (*point, half, half)


def closest(delta, velocity, horizon=LOOKAHEAD):
    """Closest predicted centre separation under constant relative velocity."""
    t = max(0., min(horizon, -(delta @ velocity) / max(velocity @ velocity, 1e-9)))
    return math.hypot(*(delta + t*velocity))


def in_bounds(point):
    x, y = point
    return abs(x) <= 2.95 and abs(y) <= 2.3


def clear(point, racks):
    x, y = point
    return (in_bounds(point) and
            all(abs(x-a) >= w+robot.CLEARANCE or abs(y-b) >= h+robot.CLEARANCE
                for a, b, w, h in racks))


@dataclass
class Job:
    goal: tuple
    path: list
    held: bool = False
    waiting: bool = False
    detour: bool = False
    wait_s: float = 0.
    reroutes: int = 0

    @property
    def state(self):
        if self.held:
            return "Held"
        if not self.path:
            return "Arrived"
        if self.waiting:
            return "Yielding"
        return "Detour" if self.detour else "Driving"


class Fleet:
    def __init__(self, case, pilot, coordinated=True, *, jobs=None, shuttle_speed=.5,
                 racks=RACKS, codes=()):
        jobs = CASES[case] if jobs is None else jobs
        if not 2 <= len(jobs) <= 4:
            raise ValueError("Provide 2 to 4 jobs")
        self.case, self.pilot, self.coordinated = case, pilot, coordinated
        self.speed = shuttle_speed if case == "Shuttle" else 0.
        self.racks = racks
        self.delivery = bool(codes)
        self.model = world(jobs, case == "Shuttle", racks, codes)
        self.commands = np.zeros((len(jobs), 2))
        self.data = mj.MjData(self.model)
        mj.mj_forward(self.model, self.data)
        self.carts = [self.data.body(f"cart{i}") for i in range(len(jobs))]
        self.jobs = []
        for start, goal in jobs:
            path = route(start, tuple(goal), self.racks)
            if not clear(start, self.racks) or not clear(goal, self.racks) or not path:
                raise ValueError("Invalid start or destination")
            self.jobs.append(Job(tuple(goal), path))
        self.pairs = list(combinations(range(len(jobs)), 2))
        self.blocked_ticks = {}
        self.tick = 0
        self.result = "Running"
        self.minimum = math.inf
        # Root bodies identify wheel contacts too. World geom 0 is the floor.
        self.roots = self.model.body_rootid[self.model.geom_bodyid]
        self.floor = self.model.body_geomadr[0]
        self.interval = round(DT/self.model.opt.timestep)

    def positions(self):
        return np.array([c.xpos[:2] for c in self.carts])

    def dispatch(self, index, goal):
        goal = tuple(goal)
        if not clear(goal, self.racks):
            raise ValueError("Choose open floor outside the rack margins")
        if any(i != index and math.dist(j.goal, goal) < BUFFER for i, j in enumerate(self.jobs)):
            raise ValueError("Destinations must be at least 82 cm apart")
        job = self.jobs[index]
        start = self.carts[index].xpos[:2]
        path = route(start, goal, self.racks)
        if not path and job.path and in_bounds(start) and not clear(start, self.racks):
            # Tracking error can put the measured pose just inside the planning
            # margin. Keep the active target only if the entire leg clears the
            # cart footprint. Plan every new segment with full shelf padding.
            via = job.path[0]
            obstacles = robot.padded_rectangles(self.racks, EXIT_CLEARANCE)
            if not any(robot.crosses(start, via, rect) for rect in obstacles):
                onward = route(via, goal, self.racks)
                if onward or via == goal:
                    path = [via, *onward]
        if not path:
            raise ValueError("No clear path from the current position")
        if self.delivery and self.coordinated and goal != job.goal:
            self.avoid_new_dock(index, goal)
        job.goal, job.path = goal, path
        job.detour = job.waiting = False
        if self.result == "Complete":
            self.result = "Running"

    def avoid_new_dock(self, index, goal):
        """Try a detour before another cart enters a lane the new order will block."""
        dock = parked_cart(goal)
        region, = robot.padded_rectangles([dock], robot.CLEARANCE)
        for i, other in enumerate(self.jobs):
            if i == index or not other.path:
                continue
            start = self.carts[i].xpos[:2]
            if not any(robot.crosses(a, b, region) for a, b in pairwise([start, *other.path])):
                continue
            alternate = route(start, other.goal, self.racks + [dock])
            if alternate and all(in_bounds(point) for point in alternate):
                other.path = alternate
                other.detour = True
                other.reroutes += 1

    def pass_right(self, i, j, p):
        """Replace stale intermediate targets with a clear route via the passing lane."""
        mid = (p[i] + p[j])/2
        candidates = []
        for a, b in ((i, j), (j, i)):
            dx, dy = p[b]-p[a]
            side = np.array([dy, -dx])/math.hypot(dx, dy)
            via = tuple(mid + .68*side)
            onward = route(via, self.jobs[a].goal, self.racks)
            if (not clear(via, self.racks) or robot.plan(self.racks, tuple(p[a]), via) != [via]
                    or not onward):
                return False
            candidates.append((a, [via] + onward))
        for a, path in candidates:
            job = self.jobs[a]
            job.path = path
            job.detour = True
            job.reroutes += 1
        return True

    def coordinate(self, p):
        v = np.zeros_like(p)
        horizon = [LOOKAHEAD] * len(self.jobs)
        for i, job in enumerate(self.jobs):
            if job.path and not job.held:
                d = job.path[0] - p[i]
                v[i] = d * (SPEED / math.hypot(*d))
                # In densely shelved deliveries the next target can be a sharp
                # corner or a dock. Never extrapolate straight through it.
                if self.delivery:
                    horizon[i] = min(LOOKAHEAD, math.hypot(*d) / SPEED)
                if self.speed:
                    offset = self.data.mocap_pos[0, :2] - p[i]
                    # The shuttle cannot yield. Look further ahead before entering its lane.
                    if closest(offset, np.array([self.speed, 0])-v[i], 4.5) < BUFFER + .06:
                        job.waiting = True

        blocked = {}
        for i, j in self.pairs:
            delta = p[j]-p[i]
            vi = v[i] if not self.jobs[i].waiting else np.zeros(2)
            vj = v[j] if not self.jobs[j].waiting else np.zeros(2)
            # A small hysteresis band lets a separating pair clear the junction
            # even when the last braking step carried them inside the buffer.
            look = min(horizon[i] if vi.any() else LOOKAHEAD,
                       horizon[j] if vj.any() else LOOKAHEAD)
            if delta @ (vj-vi) >= 0 or closest(delta, vj-vi, look) >= BUFFER + .06:
                continue
            if not vi.any() or not vj.any():
                if not vi.any() and not vj.any():
                    continue
                a, b = (i, j) if vi.any() else (j, i)
                moving, stopped = self.jobs[a], self.jobs[b]
                # A temporary yield clears naturally. Route around parked carts.
                if not stopped.waiting and not moving.detour:
                    boxes = self.racks + [parked_cart(p[b])]
                    path = route(p[a], moving.goal, boxes)
                    if path:
                        moving.path, moving.detour = path, True
                        moving.reroutes += 1
                        continue
                moving.waiting = True
                continue
            if vi @ vj < -.8*SPEED**2 and not (self.jobs[i].detour or self.jobs[j].detour):
                if self.pass_right(i, j, p):
                    continue
                # A shelf can block the passing lane. After a sustained standoff,
                # try one cart at a time, rechecking clearance every tick.
                ticks = blocked[i, j] = self.blocked_ticks.get((i, j), 0) + 1
                if ticks * DT <= 1.:
                    self.jobs[i].waiting = self.jobs[j].waiting = True
                    continue
            if closest(delta, -vi, horizon[i]) >= BUFFER:
                self.jobs[j].waiting = True
            elif closest(delta, vj, horizon[j]) >= BUFFER:
                self.jobs[i].waiting = True
            else:
                self.jobs[i].waiting = self.jobs[j].waiting = True

        self.blocked_ticks = blocked

    def advance(self):
        if self.result != "Running":
            return
        p = self.positions()
        for pos, job in zip(p, self.jobs):
            job.waiting = False
            while job.path and math.dist(pos, job.path[0]) < .10:
                job.path.pop(0)
                job.detour = False
        if self.coordinated:
            self.coordinate(p)
        for job in self.jobs:
            job.wait_s += job.waiting * DT
        for step in range(self.interval):
            if self.speed:
                self.data.mocap_pos[0, 0] = -3.15 + self.speed*self.data.time
            if step % 5 == 0:  # 100 Hz per cart, 500 Hz physics
                for i, (cart, job) in enumerate(zip(self.carts, self.jobs)):
                    command = (0., 0.)
                    if job.path and not job.waiting and not job.held:
                        command = self.pilot(robot.observation(cart, job.path[0]))
                    self.commands[i] = command
                    self.data.ctrl[2*i:2*i+2] = robot.wheels(*command)
            mj.mj_step(self.model, self.data)
            for a, b in self.data.contact.geom:
                if a != self.floor and b != self.floor and self.roots[a] != self.roots[b]:
                    self.result = "Contact"
                    break
            if self.result == "Contact":
                break
        mj.mj_forward(self.model, self.data)
        self.tick += 1
        p = self.positions()
        self.minimum = min(self.minimum, *(math.dist(p[i], p[j]) for i, j in self.pairs))
        if self.speed:
            self.minimum = min(self.minimum, *(math.dist(x, self.data.mocap_pos[0, :2]) for x in p))
        if self.result == "Contact":
            return
        if all(not j.path and math.dist(x, j.goal) <= robot.GOAL_RADIUS
               and np.linalg.norm(self.data.qvel[8*i:8*i+6]) < .02
               for i, (x, j) in enumerate(zip(p, self.jobs))):
            self.result = "Complete"
        elif self.tick*DT >= LIMIT:
            self.result = "Timeout"
