"""Compare the same preset orders and starts on ten shelf layouts per fleet size."""
import csv
from collections import Counter
from pathlib import Path

from . import steering
from .delivery import Delivery, PRESETS


def trial(pilot, count, seed, coordinated):
    fleet = Delivery(pilot, count, coordinated, seed=seed)
    while fleet.result == "Running":
        fleet.advance()
    return dict(robots=count, seed=seed, coordinated=coordinated, **fleet.evaluation(),
                seconds=round(fleet.data.time, 3), min_center_m=round(fleet.minimum, 3))


def main():
    pilot = steering.load()
    path = Path("outputs/delivery_sweep.csv")
    path.parent.mkdir(exist_ok=True)
    rows = []
    for count in PRESETS:
        for coordinated in (False, True):
            runs = [trial(pilot, count, seed, coordinated) for seed in range(10)]
            rows.extend(runs)
            totals = Counter(row["result"] for row in runs)
            deliveries = Counter(row["delivery_result"] for row in runs)
            print(count, "coordinated" if coordinated else "independent",
                  *(f"{key}={totals[key]}" for key in ("Complete", "Timeout", "Contact")),
                  *(f"{key}={deliveries[key]}" for key in ("Correct", "Misdelivery", "Incomplete")))
    with path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
