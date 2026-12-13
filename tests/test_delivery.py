import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

from src import robot, steering
from src.delivery import Delivery, PRESETS
from src.fleet import BUFFER, clear
from src.delivery_video import summary_lines


class DeliveryTests(unittest.TestCase):
    def test_relabel_keeps_current_leg_without_redirecting_independent_cart(self):
        images = np.zeros((40, 28, 28), dtype=np.uint8)
        with patch("src.delivery.reader", return_value=(None, images, None)), \
                patch("src.digits.address", side_effect=[12, 24, 21]):
            f = Delivery(steering.load(), coordinated=False)
            for _ in range(12):
                f.advance()
            self.assertFalse(clear(f.positions()[0], f.racks))
            active = f.jobs[0].path[0]
            other_path = list(f.jobs[1].path)
            f.relabel(0, (38, 5))
            self.assertEqual(f.jobs[0].path[0], active)
            self.assertEqual(f.jobs[0].path[-1], robot.BAYS[21])
            self.assertEqual(f.jobs[1].path, other_path)

    def test_rejected_change_preserves_orders_paths_and_docks(self):
        images = np.zeros((40, 28, 28), dtype=np.uint8)
        with patch("src.delivery.reader", return_value=(None, images, None)), \
                patch("src.digits.address", side_effect=[12, 24, 24, 21]):
            f = Delivery(steering.load())
            for _ in range(12):
                f.advance()
            order = f.orders[0]
            paths = [list(job.path) for job in f.jobs]
            colors = f.model.geom_rgba.copy()
            for duplicate in (True, False):
                if not duplicate:
                    # Pose too close to the first shelf to continue the active leg.
                    x, y, w, _ = f.racks[0]
                    f.carts[0].xpos[:2] = (x + w + .35, y)
                with self.assertRaises(ValueError):
                    f.relabel(0, (35, 4) if duplicate else (38, 5))
                self.assertIs(f.orders[0], order)
                self.assertEqual(f.jobs[0].goal, robot.BAYS[12])
                self.assertEqual([job.path for job in f.jobs], paths)
                np.testing.assert_array_equal(f.model.geom_rgba, colors)

    def test_seed_two_recovers_from_mutual_yield(self):
        # Keep the real preset routes and physics without requiring an MNIST download.
        images = np.zeros((36, 28, 28), dtype=np.uint8)
        with patch("src.delivery.reader", return_value=(None, images, None)), \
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
        with patch("src.delivery.reader", return_value=(None, images, None)), \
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

    def test_reference_labels_used_only_after_run_and_after_relabel(self):
        images = np.zeros((8, 28, 28), dtype=np.uint8)
        labels = MagicMock()
        with patch("src.delivery.reader", return_value=(None, images, labels)), \
                patch("src.digits.address", side_effect=[12, 24, 13]):
            f = Delivery(steering.load(), pairs=((0, 1), (2, 3)))
            f.relabel(0, (4, 5))
            with self.assertRaises(ValueError):
                f.evaluation()
            f.advance()
            labels.__getitem__.assert_not_called()
            labels.__getitem__.side_effect = {4: 1, 5: 4, 2: 2, 3: 4}.__getitem__
            f.result = "Complete"
            self.assertEqual(f.evaluation()["delivery_result"], "Misdelivery")
            for status in ("Contact", "Timeout"):
                f.result = status
                row = f.evaluation()
                self.assertEqual(row["reference_bays"], "14 24")
                self.assertEqual(row["predictions"], "13 24")
                self.assertEqual(row["misread_carts"], "A")
                self.assertEqual(row["delivery_result"], "Incomplete")


@unittest.skipUnless(all((Path(".cache") / name).exists() for name in
                         ("mnist.onnx", "t10k-images-idx3-ubyte.gz", "t10k-labels-idx1-ubyte.gz")),
                     "Run the delivery demo once to cache MNIST and the ONNX model")
class RealDeliveryTests(unittest.TestCase):
    def test_relabel_inside_shelf_margin(self):
        pilot = steering.load()
        for steps in (12, 20, 30, 40):
            with self.subTest(steps=steps):
                f = Delivery(pilot)
                for _ in range(steps):
                    f.advance()
                self.assertFalse(clear(f.positions()[0], f.racks))
                active = f.jobs[0].path[0]
                f.relabel(0, (38, 5))
                self.assertEqual(f.jobs[0].path[0], active)
                self.assertEqual(f.jobs[0].path[-1], robot.BAYS[21])
                self.assertGreater(f.model.geom("dock21").rgba[1], f.model.geom("dock12").rgba[1])
                while f.result == "Running":
                    f.advance()
                self.assertEqual(f.result, "Complete")
                self.assertEqual(f.evaluation()["delivery_result"], "Correct")
                self.assertGreaterEqual(f.minimum, BUFFER)

    def test_wrong_valid_bay_is_a_misdelivery(self):
        f = Delivery(steering.load(), pairs=((2, 247), (35, 4)))
        self.assertEqual(f.jobs[0].goal, robot.BAYS[12])
        while f.result == "Running":
            f.advance()
        row = f.evaluation()
        self.assertEqual(row, dict(result="Complete", delivery_result="Misdelivery",
                                   predictions="12 24", reference_bays="14 24", misread_carts="A"))
        summary = summary_lines([dict(row, coordinated=True)])[1]
        self.assertIn("全車到着 1/1", summary)
        self.assertIn("配送成功 0/1", summary)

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
                self.assertEqual(f.evaluation()["delivery_result"], "Correct")
                self.assertEqual(f.evaluation()["misread_carts"], "")
                for pos, code in zip(f.positions(), expected):
                    self.assertLessEqual(np.linalg.norm(pos - robot.BAYS[code]), robot.GOAL_RADIUS)
