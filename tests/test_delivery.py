import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src import robot, steering
from src.delivery import Delivery, PRESETS
from src.fleet import BUFFER


class DeliveryTests(unittest.TestCase):
    def test_seed_two_recovers_from_mutual_yield(self):
        # Keep the real preset routes and physics without requiring an MNIST download.
        images = np.zeros((36, 28, 28), dtype=np.uint8)
        with patch("src.delivery.reader", return_value=(None, images)), \
                patch("src.digits.address", side_effect=[12, 24]):
            fleet = Delivery(steering.load(), count=2, coordinated=True, seed=2)
        start = fleet.positions()
        fleet.advance()
        self.assertTrue(all(job.waiting for job in fleet.jobs))
        for _ in range(29):
            fleet.advance()
        self.assertGreater(np.linalg.norm(fleet.positions() - start), .2)
        while fleet.result == "Running":
            fleet.advance()
        self.assertEqual(fleet.result, "Complete")
        self.assertGreaterEqual(fleet.minimum, BUFFER)

    def test_cnn_controls_actual_routes_and_docks(self):
        # Feed arbitrary cells and deliberately change the CNN result.
        images = np.arange(8*28*28, dtype=np.uint8).reshape(8, 28, 28)
        with patch("src.delivery.reader", return_value=(None, images)), \
                patch("src.digits.address", side_effect=[13, 22, 21, 13, 61]) as cnn:
            f = Delivery(steering.load(), pairs=((0, 3), (4, 7)))
            np.testing.assert_array_equal(cnn.call_args_list[0].args[1], np.hstack(images[[0, 3]]))
            self.assertEqual(f.racks, robot.random_shelves(10))
            self.assertEqual([j.path[-1] for j in f.jobs], [robot.BAYS[13], robot.BAYS[22]])
            f.relabel(1, (1, 2))
            self.assertEqual(f.jobs[1].path[-1], robot.BAYS[21])
            self.assertGreater(f.model.geom("dock21").rgba[1], f.model.geom("dock22").rgba[1])
            for pair in ((2, 1), (5, 7), (-1, 3)):
                with self.assertRaises(ValueError):
                    f.relabel(1, pair)
                self.assertEqual(f.jobs[1].goal, robot.BAYS[21])
                self.assertEqual(f.orders[1].code, 21)

    @unittest.skipUnless(all((Path(".cache") / name).exists() for name in
                             ("mnist.onnx", "t10k-images-idx3-ubyte.gz", "t10k-labels-idx1-ubyte.gz")),
                         "Run the delivery demo once to cache MNIST and the ONNX model")
    def test_real_labels_and_arrivals(self):
        pilot = steering.load()
        for count, expected in [(2, [12, 24]), (3, [12, 14, 24]), (4, [11, 13, 21, 23])]:
            with self.subTest(count=count):
                f = Delivery(pilot, count)
                self.assertEqual([o.code for o in f.orders], expected)
                self.assertEqual(len(f.racks), len(robot.random_shelves(PRESETS[count][0])))
                while f.result == "Running":
                    f.advance()
                self.assertEqual(f.result, "Complete")
                for pos, code in zip(f.positions(), expected):
                    self.assertLessEqual(np.linalg.norm(pos - robot.BAYS[code]), robot.GOAL_RADIUS)
