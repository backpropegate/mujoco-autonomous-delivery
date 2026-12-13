"""Run paired closed-loop trials after training in main.ipynb."""
import csv

import numpy as np

from . import robot, steering


def compare():
    learned = steering.load()
    rng = np.random.default_rng(2027)
    results = []
    for i in range(40):
        seed = 20000 + i
        boxes = robot.random_shelves(seed)
        code = list(robot.BAYS)[i % 8]
        start = float(rng.uniform(-1.8, 1.8))
        for name, policy in [("expert", steering.expert), ("MLP", learned)]:
            row = dict(seed=seed, start_x=start, code=code, policy=name,
                       result="ok", seconds=None, error_cm=None)
            try:
                _, states, _, error = robot.drive(boxes, code, start, policy=policy)
                row.update(seconds=(len(states)-1) / robot.SAMPLE_HZ, error_cm=100*error)
            except RuntimeError as exc:
                row["result"] = str(exc)
                print(row)
            results.append(row)

    with open("outputs/comparison.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    for name in ("expert", "MLP"):
        runs = [r for r in results if r["policy"] == name]
        ok = [r for r in runs if r["result"] == "ok"]
        hits = sum(r["result"] == "Shelf collision" for r in runs)
        print(f"{name}: {len(ok)}/{len(runs)} success, {hits} collisions")
        if ok:
            print(f"  Mean time {np.mean([r['seconds'] for r in ok]):.3f} s, "
                  f"mean error {np.mean([r['error_cm'] for r in ok]):.3f} cm")
    if any(r["result"] != "ok" for r in results):
        raise RuntimeError("See outputs/comparison.csv for failed trials")


if __name__ == "__main__":
    compare()
