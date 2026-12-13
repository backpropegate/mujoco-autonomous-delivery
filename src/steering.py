"""Behaviour cloning of local waypoint steering. No route or destination IDs as inputs."""
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import robot

LIMITS = (.35, 1.55)  # forward m/s, yaw rad/s
WEIGHTS = Path(__file__).resolve().parents[1] / "models" / "steering.pt"
TRAINED = Path("outputs/steering.pt")


def expert(obs):
    """Original controller, used only to generate examples and as a baseline."""
    distance, sine, cosine = obs
    angle = math.atan2(sine, cosine)
    v = min(LIMITS[0], 1.6 * distance) if abs(angle) < .35 else 0.
    return v, max(-LIMITS[1], min(LIMITS[1], 4 * angle))


def demonstrations():
    rows = []

    def record(obs):
        action = expert(obs)
        rows.append((*obs, *action))
        return action

    rng = np.random.default_rng(42)
    for i in range(16):
        boxes = robot.random_shelves(10000 + i)
        robot.drive(boxes, list(robot.BAYS)[i % 8], rng.uniform(-1.8, 1.8), policy=record,
                    max_segment=None)  # reproduce the original training trajectories
    print(f"Expert samples: {len(rows)}")

    # Include off-course inputs which rarely occur in successful expert runs.
    for distance, angle in zip(rng.uniform(.1, 5., 8192), rng.uniform(-math.pi, math.pi, 8192)):
        record((distance, math.sin(angle), math.cos(angle)))
    data = torch.tensor(rows, dtype=torch.float32)
    return data[:, :3], data[:, 3:] / torch.tensor(LIMITS)


def network():
    return nn.Sequential(nn.Linear(3, 32), nn.ReLU(), nn.Linear(32, 32),
                         nn.ReLU(), nn.Linear(32, 2))


class Steering:
    """Only the MLP determines forward speed and yaw rate while driving."""

    def __init__(self, net):
        self.net = net.eval()

    @torch.inference_mode()
    def __call__(self, obs):
        forward, turn = self.net(torch.tensor(obs, dtype=torch.float32)).tolist()
        return (LIMITS[0] * min(max(forward, 0.), 1.),
                LIMITS[1] * min(max(turn, -1.), 1.))


def train():
    torch.set_num_threads(1)
    torch.manual_seed(42)
    inputs, outputs = demonstrations()
    net = network()
    optimizer = torch.optim.Adam(net.parameters(), lr=.003)
    loss_fn = nn.MSELoss()
    for epoch in range(60):
        for ids in torch.randperm(len(inputs)).split(512):
            loss = loss_fn(net(inputs[ids]), outputs[ids])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    with torch.no_grad():
        mse = loss_fn(net(inputs), outputs).item()
    print(f"Training samples: {len(inputs)}, normalized MSE: {mse:.6f}")
    TRAINED.parent.mkdir(exist_ok=True)
    torch.save(net.state_dict(), TRAINED)
    return Steering(net)


def load(path=WEIGHTS):
    net = network()
    net.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    return Steering(net)
