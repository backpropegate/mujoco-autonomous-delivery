"""Closed-loop control of a two-wheel cart in a known warehouse layout."""
import math
import os
import sys
from pathlib import Path

if sys.platform.startswith("linux") and not os.getenv("DISPLAY"):
    os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco as mj
import numpy as np

FPS = 20
GOAL_RADIUS = 0.15


def warehouse():
    return mj.MjModel.from_xml_path(str(Path(__file__).with_name("robot.xml")))


def route(model, digit):
    if digit not in (1, 2, 3):
        raise ValueError(f"No dock for {digit}. Stop and check the label.")
    goal = model.geom(f"dock{digit}").pos[:2].copy()
    for n in (1, 2, 3):
        model.geom(f"dock{n}").rgba[:] = (.02, .68, .59, 1) if n == digit else (.46, .55, .63, 1)
    # Bypass the shelf on the destination side. Use the left aisle for the center.
    aisle = 1.54 if digit == 3 else -1.54
    return np.array([(aisle, -.94), (aisle, .98), goal])


def wheels(cart, target):
    dx, dy = target - cart.xpos[:2]
    # Local +Y points forward. Signed angle from heading to waypoint.
    fx, fy = cart.xmat.reshape(3, 3)[:2, 1]
    error = math.atan2(fx * dy - fy * dx, fx * dx + fy * dy)
    v = min(.35, 1.6 * math.hypot(dx, dy)) if abs(error) < .35 else 0
    omega = np.clip(4 * error, -1.55, 1.55)
    return np.array([v - .24 * omega, v + .24 * omega]) / .1


def drive(model, digit, start_x=0.0):
    """Record simulated states at video frequency, checking contacts every step."""
    targets = route(model, digit)
    data = mj.MjData(model)
    data.qpos[0] = start_x
    mj.mj_forward(model, data)
    cart = data.body("cart")
    obstacle = model.geom("shelf").id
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
        if data.ncon and obstacle in data.contact.geom:
            raise RuntimeError("Shelf collision")
    else:
        raise RuntimeError(f"Timeout at {cart.xpos}, phase {phase}")
    distance = float(np.linalg.norm(states[-1][:2] - targets[-1]))
    if not distance <= GOAL_RADIUS:
        raise RuntimeError("Stopped outside delivery zone")
    return np.array(states), distance
