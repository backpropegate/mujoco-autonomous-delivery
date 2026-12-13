"""Run with python -m unittest discover -s tests."""
import math
import unittest

from src import robot, scenarios, steering


class SteeringTests(unittest.TestCase):
    def test_preserve_corners_and_goal(self):
        start = (0, 0)
        path = [(6, 8), (6, 12), (4, 12)]
        points = robot.waypoints(start, path)
        self.assertEqual(points[-3:], path)
        self.assertEqual(robot.waypoints(start, path, None), path)
        legs = [math.dist(a, b) for a, b in zip([start] + points, points)]
        self.assertLessEqual(max(legs), 4.)
        self.assertAlmostEqual(sum(legs), 16.)

    def test_blocked_route_never_calls_policy(self):
        case = scenarios.make_case("Blocked", 0)
        with self.assertRaisesRegex(RuntimeError, "No safe path"):
            scenarios.simulate(case, self.fail, robot.MAX_SEGMENT)

    def test_default_mlp_completes_fifteen_metres(self):
        _, _, start, goal, _, boxes = scenarios.aisle_cases()[-1]
        self.assertEqual(robot.waypoints(start, [goal]),
                         [(0, -3.75), (0, 0), (0, 3.75), goal])
        _, poses, commands, error = robot.drive(
            boxes, 11, policy=steering.load(), bays={11: goal}, start_y=start[1])
        self.assertLessEqual(error, robot.GOAL_RADIUS)
        self.assertTrue((commands[-1] == 0).all())
        self.assertLess(max(abs(poses[:, 0])), .01)
