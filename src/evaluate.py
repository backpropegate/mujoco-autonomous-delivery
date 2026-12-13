"""Paired closed-loop evaluation. Run with python -m src.evaluate."""
import csv
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import robot, scenarios, steering

OUT = Path("outputs")


@lru_cache(maxsize=1)
def learned():
    return steering.load()


def deviation(xy, route):
    """Peak distance from the closest planned edge at the 10 Hz log samples."""
    errors = []
    for a, b in zip(route, route[1:]):
        ab = b - a
        t = np.clip((xy-a) @ ab / (ab @ ab), 0, 1)
        errors.append(np.linalg.norm(xy-a-t[:, None]*ab, axis=1))
    return float(np.max(np.min(errors, axis=0)))


def run(case, pilot=None, replays=None):
    """Optionally retain MLP poses for the synchronized video comparison."""
    if pilot is None:
        pilot = learned()
    group, seed, start, goal, yaw, boxes = case
    path = robot.plan(boxes, start, goal)
    route = np.array([start] + path)
    length = np.linalg.norm(np.diff(route, axis=0), axis=1).sum()
    rows = []
    trace = dict(seed=seed, group=group, boxes=boxes, goal=goal, yaw_deg=yaw,
                 route=route.tolist(), targets=robot.waypoints(start, path), runs={})
    for mode, limit in (("direct", None), ("split", robot.MAX_SEGMENT)):
        for name, policy in (("expert", steering.expert), ("MLP", pilot)):
            row = dict(group=group, seed=seed, start_x=start[0], start_y=start[1],
                       goal_x=goal[0], goal_y=goal[1], yaw_deg=yaw, obstacles=len(boxes),
                       route_m=length, policy=name, spacing=mode, result="ok",
                       seconds=None, error_cm=None, peak_path_deviation_cm=None)
            key = f"{name}_{mode}"
            try:
                model, states, _, error = scenarios.simulate(case, policy, limit)
            except robot.ShelfCollision as exc:
                row["result"] = "collision"
                trace["runs"][key] = exc.states[:, :2].tolist()
                if replays is not None and name == "MLP":
                    replays[mode] = (exc.model, exc.states, "棚に接触")
            except RuntimeError as exc:
                if not path and str(exc) == "No safe path to destination":
                    row["result"] = "no route"
                elif str(exc).startswith("Timeout"):
                    row["result"] = "timeout"
                elif str(exc) == "Stopped outside delivery zone":
                    row["result"] = "miss"
                else:
                    raise
            else:
                xy = states[:, :2]
                row.update(seconds=(len(states)-1)/robot.SAMPLE_HZ, error_cm=100*error,
                           peak_path_deviation_cm=100*deviation(xy, route))
                trace["runs"][key] = xy.tolist()
                if replays is not None and name == "MLP":
                    replays[mode] = (model, states, "到着")
            rows.append(row)
    return rows, trace


def summarize(rows):
    summary = {}
    for mode in ("direct", "split"):
        for name in ("expert", "MLP"):
            runs = [r for r in rows if r["policy"] == name and r["spacing"] == mode]
            ok = [r for r in runs if r["result"] == "ok"]
            summary[f"{name}_{mode}"] = dict(
                trials=len(runs), success=len(ok),
                blocked=sum(r["result"] == "no route" for r in runs),
                collisions=sum(r["result"] == "collision" for r in runs),
                mean_seconds=round(np.mean([r["seconds"] for r in ok]), 3) if ok else None,
                mean_error_cm=round(np.mean([r["error_cm"] for r in ok]), 3) if ok else None)
    return summary


def compare():
    OUT.mkdir(exist_ok=True)
    digest = hashlib.sha256(steering.WEIGHTS.read_bytes()).hexdigest()
    suites = {
        "comparison": list(scenarios.warehouse_cases()),
        "generalization": [scenarios.make_case(g, i) for g in scenarios.GROUPS
                           for i in range(4 if g == "Blocked" else 12)],
        "aisle_probe": scenarios.aisle_cases(),
    }
    results = dict(weights=digest, max_segment_m=robot.MAX_SEGMENT)
    traces = {}
    unexpected = []
    with ProcessPoolExecutor(max_workers=3) as pool:
        for suite, cases in suites.items():
            rows = []
            print("Running", suite, flush=True)
            for pair, trace in pool.map(run, cases):
                rows.extend(pair)
                traces[trace["seed"]] = trace
            with (OUT/f"{suite}.csv").open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
            results[suite] = summarize([r for r in rows if r["group"] != "Blocked"])
            if suite == "generalization":
                results["blocked"] = summarize([r for r in rows if r["group"] == "Blocked"])
            for r in rows:
                expected = "no route" if r["group"] == "Blocked" else "ok"
                # The original MLP can hit a shelf in the extended aisle probe.
                probe_collision = (suite == "aisle_probe" and r["spacing"] == "direct"
                                   and r["policy"] == "MLP" and r["result"] == "collision")
                if r["result"] != expected and not probe_collision:
                    unexpected.append((r["seed"], r["policy"], r["result"]))
    if digest != hashlib.sha256(steering.WEIGHTS.read_bytes()).hexdigest():
        raise RuntimeError("Checkpoint changed during evaluation")
    (OUT/"routes.json").write_text(json.dumps(dict(weights=digest, trials=list(traces.values()))))
    report = json.dumps(results, indent=2)
    (OUT/"evaluation.json").write_text(report + "\n")
    print(report)
    if unexpected:
        raise RuntimeError(f"Unexpected results: {unexpected}")


if __name__ == "__main__":
    compare()
