import itertools
import unittest

import numpy as np

from gsais.robot import CASES, PathProblem, grid_plan


class PathPlanningTests(unittest.TestCase):
    def test_segment_collision_between_two_safe_waypoints(self):
        case = PathProblem((4.0, 8.0), ((6.0, 4.0, 0.65),))
        y = [[4.0, 4.0], [5.0, 5.0], [6.0, 6.0]]
        result = case.metrics(y)
        np.testing.assert_array_equal(result["feasible"], [False, True, True])
        np.testing.assert_allclose(result["clearance"][:2], [-1.0, 0.0], atol=1e-12)
        costs = case.objective(y)
        self.assertGreater(costs[0], max(costs[1:]))
        np.testing.assert_allclose(costs[1:], result["length"][1:])

    def test_workspace_rejects_a_waypoint_outside_wall_margin(self):
        case = PathProblem((6.0,), ())
        y = [case.safety_margin]
        self.assertFalse(case.metrics(y)["feasible"])
        self.assertAlmostEqual(case.metrics(y)["clearance"], -case.robot_radius)

    def test_grid_shortest_path_matches_exhaustive_search(self):
        case = PathProblem((4.0, 8.0), ((6.0, 4.0, 0.65),))
        levels = 9
        y, checked_edges = grid_plan(case, levels)
        heights = np.linspace(*case.bounds[0], levels)
        exhaustive = np.array(list(itertools.product(heights, repeat=2)))
        metrics = case.metrics(exhaustive)
        self.assertTrue(case.metrics(y)["feasible"])
        self.assertAlmostEqual(case.objective(y), metrics["length"][metrics["feasible"]].min())
        self.assertEqual(checked_edges, 2 * levels + levels**2)

    def test_reference_finds_a_feasible_path_on_all_maps(self):
        for name, case in CASES.items():
            with self.subTest(case=name):
                y, _ = grid_plan(case, levels=81)
                self.assertTrue(case.metrics(y)["feasible"])
                self.assertGreaterEqual(case.metrics(y)["length"], 10.8)


if __name__ == "__main__":
    unittest.main()
