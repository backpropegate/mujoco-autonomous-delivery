"""Two handwritten MNIST cells per cart, using the single-cart CNN and warehouse."""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from . import digits, robot
from .fleet import Fleet

# Seed, starting x coordinates, pairs of MNIST test indices. No dock IDs.
PRESETS = {
    2: (10, (1., -1.6), ((2, 1), (35, 4))),
    3: (15, (-2.4, 0., 2.4), ((2, 1), (14, 6), (35, 4))),
    4: (16, (-2.65, -1., .6, 2.5), ((2, 5), (14, 18), (38, 5), (43, 30))),
}


@lru_cache(maxsize=1)
def reader():
    return digits.load()


@dataclass
class Order:
    indices: tuple
    image: np.ndarray
    code: int


def read_order(indices):
    session, images, _ = reader()
    if len(indices) != 2 or any(type(i) is not int or not 0 <= i < len(images) for i in indices):
        raise ValueError("Use two MNIST image indices between 0 and 9999.")
    image = np.hstack(images[list(indices)])
    code = digits.address(session, image)
    if code not in robot.BAYS:
        raise ValueError(f"CNN → {code:02d}. Choose a label for bays 11–14 or 21–24.")
    return Order(tuple(indices), image, code)


class Delivery(Fleet):
    def __init__(self, pilot, count=2, coordinated=True, *, seed=None, pairs=None):
        default_seed, starts, default_pairs = PRESETS[count]
        self.seed = default_seed if seed is None else seed
        self.orders = [read_order(pair) for pair in (default_pairs if pairs is None else pairs)]
        codes = [order.code for order in self.orders]
        if len(codes) != count or len(set(codes)) != count:
            raise ValueError("Each robot needs a different delivery bay.")
        jobs = [((x, -1.98), robot.BAYS[c]) for x, c in zip(starts, codes)]
        super().__init__("Delivery", pilot, coordinated, jobs=jobs,
                         racks=robot.random_shelves(self.seed), codes=codes)

    def evaluation(self):
        """Score the final orders after navigation, never during dispatch or control."""
        if self.result == "Running":
            raise ValueError("Delivery evaluation requires a finished run")
        _, _, labels = reader()
        expected = [10 * int(labels[a]) + int(labels[b]) for a, b in
                    (order.indices for order in self.orders)]
        mismatches = [name for name, order, target in zip("ABCD", self.orders, expected)
                      if order.code != target]
        delivery = "Incomplete"
        if self.result == "Complete":
            delivery = "Misdelivery" if mismatches else "Correct"
        return dict(result=self.result, delivery_result=delivery,
                    predictions=" ".join(str(order.code) for order in self.orders),
                    reference_bays=" ".join(f"{code:02d}" for code in expected),
                    misread_carts=" ".join(mismatches))

    def relabel(self, index, indices):
        """Commit a replacement order only after recognition and routing succeed."""
        order = read_order(indices)
        self.dispatch(index, robot.BAYS[order.code])
        old = self.orders[index].code
        self.orders[index] = order
        self.model.geom(f"dock{old}").rgba[:] = (.46, .55, .63, 1)
        self.model.geom(f"dock{order.code}").rgba[:] = (.02, .68, .59, 1)
