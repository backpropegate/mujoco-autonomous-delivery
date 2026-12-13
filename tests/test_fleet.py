import math
import unittest
from unittest.mock import patch

from src import robot, steering
from src.fleet import CASES, Fleet


class FleetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pilot = steering.load()

    def test_conflicts_in_shared_world(self):
        for case in CASES:
            for coordinated in (False, True):
                with self.subTest(case=case, coordinated=coordinated):
                    f = Fleet(case, self.pilot, coordinated)
                    self.assertEqual(f.model.nu, len(f.jobs)*2)
                    while f.result == "Running":
                        f.advance()
                    if not coordinated:
                        self.assertEqual(f.result, "Contact")
                        continue
                    self.assertEqual(f.result, "Complete")
                    for pos, job in zip(f.positions(), f.jobs):
                        self.assertLessEqual(math.dist(pos, job.goal), robot.GOAL_RADIUS)
                    if case == "Head-on":
                        self.assertTrue(all(j.reroutes for j in f.jobs))
                    else:
                        self.assertTrue(any(j.wait_s > 0 for j in f.jobs))

    def test_blocked_pair_never_forces_an_unsafe_pass(self):
        fleet = Fleet("Head-on", self.pilot, jobs=[
            ((-.6, 0.), (2., 0.)), ((.6, 0.), (-2., 0.))])
        with patch.object(fleet, "pass_right", return_value=False):
            for _ in range(20):
                fleet.advance()
                self.assertTrue(all(job.waiting for job in fleet.jobs))
        fleet.advance()
        self.assertTrue(all(job.detour for job in fleet.jobs))
        self.assertFalse(fleet.blocked_ticks)

    def test_redirect_one_of_three(self):
        f = Fleet("Junction", self.pilot, jobs=CASES["Junction"][:3])
        other_goals = [j.goal for j in f.jobs[1:]]
        f.dispatch(0, (1., 0.))
        self.assertEqual(f.jobs[0].path[-1], (1., 0.))
        with self.assertRaises(ValueError):
            f.dispatch(0, (2.1, 1.74))  # rack
        with self.assertRaises(ValueError):
            f.dispatch(0, other_goals[0])
        self.assertEqual([j.goal for j in f.jobs], [(1., 0.), *other_goals])

    def test_hold_in_intersection(self):
        f = Fleet("Crossing", self.pilot)
        for _ in range(61):
            f.advance()
        f.jobs[0].held = True
        for _ in range(170):
            f.advance()
        self.assertEqual(f.jobs[1].state, "Arrived")
        self.assertGreater(f.jobs[1].reroutes, 0)
        f.jobs[0].held = False
        while f.result == "Running":
            f.advance()
        self.assertEqual(f.result, "Complete")
