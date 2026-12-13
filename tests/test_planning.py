import unittest

import numpy as np

from experiments.planning import POPULATION, Trial, _archive, solve
from gsais.robot import grid_plan
from gsais.scenarios import NAMED, blocked_island, holdout_map, signatures


class ScenarioTests(unittest.TestCase):
    def test_closure_blocks_lower_branch_and_preserves_upper(self):
        original = NAMED["island"]
        changed = blocked_island()
        routes = np.array([[2.0] * 5, [6.4] * 5])
        np.testing.assert_array_equal(original.metrics(routes)["feasible"], [True, True])
        np.testing.assert_array_equal(changed.metrics(routes)["feasible"], [False, True])
        np.testing.assert_array_equal(signatures(original, routes), [[False], [True]])

    def test_corridors_have_distinct_feasible_signatures(self):
        problem = NAMED["corridors"]
        routes = np.array([[0.7] * 7, [4.0] * 7, [7.5] * 7])
        self.assertTrue(problem.metrics(routes)["feasible"].all())
        self.assertEqual(len(np.unique(signatures(problem, routes), axis=0)), 3)

    def test_variable_width_and_seeded_sampling(self):
        for width in (50, 80, 110):
            problem = NAMED[f"gap{width}"]
            for low, high in zip(problem.obstacles[::2], problem.obstacles[1::2]):
                opening = high[1] - high[2] - low[1] - low[2] - 2 * (
                    problem.robot_radius + problem.safety_margin
                )
                self.assertAlmostEqual(opening, width / 100)
        self.assertEqual(holdout_map(3), holdout_map(3))
        self.assertNotEqual(holdout_map(3), holdout_map(4))
        for index in (0, 29):
            problem = holdout_map(index)
            y, _ = grid_plan(problem, levels=161)
            self.assertTrue(problem.metrics(y)["feasible"])


class PlanningTests(unittest.TestCase):
    def test_replanning_archive_reuses_unique_top_candidates(self):
        samples = np.r_[np.arange(POPULATION + 5), 0, 1, 2][:, None]
        archive = _archive(samples, samples.ravel(), np.array([[0, 110]]))
        np.testing.assert_allclose(archive[:, 0], np.arange(POPULATION) / 110)

    def test_replay_does_not_change_results_or_move_budget(self):
        trial = Trial("island", 0, 310, 280)
        base, _ = solve(trial)
        recorded, snapshots = solve(trial, record=True)
        for stage in ("static", "restart"):
            initials = [item["initial_best"] for item in base if item["phase"] == stage]
            self.assertEqual(len(set(initials)), 1)
        for row in recorded:
            key = row["method"], row["phase"]
            match = next(r for r in base if (r["method"], r["phase"]) == key)
            self.assertEqual(row["waypoint_y"], match["waypoint_y"])
            self.assertEqual(row["best"], match["best"])
            frames = snapshots[key]
            self.assertEqual(frames[0]["nfe"], POPULATION)
            self.assertEqual(frames[-1]["nfe"], row["budget"])
            if row["feasible"]:
                self.assertAlmostEqual(row["best"], frames[-1]["value"])
            else:
                self.assertIsNone(frames[-1]["value"])


class ArchiveControlTests(unittest.TestCase):
    def test_one_slot_for_the_expensive_bypass_without_using_future_geometry(self):
        from experiments.archive import route_archives

        old = NAMED["island"]
        candidates = np.vstack((np.linspace(1.7, 2, 100)[:, None] * np.ones((1, 5)),
                                np.full((1, 5), 6.4)))
        cheap, diverse, count = route_archives(candidates, old.objective(candidates), old.bounds)
        self.assertEqual(count, 2)
        self.assertEqual(len(np.unique(diverse, axis=0)), 100)
        self.assertTrue(np.all(cheap[:, 2] < .5))
        self.assertEqual(np.count_nonzero(diverse[:, 2] > .5), 1)
