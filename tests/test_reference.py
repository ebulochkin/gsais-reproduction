import unittest

import numpy as np

from gsais.core import Evaluator
from gsais import minimize
from gsais.optimizer import dbscan
from gsais.reference import ReferenceConfig, _allocation, _labels, _offspring, _unique, reference


class BudgetRecorder(Evaluator):
    def __init__(self, budget):
        super().__init__(lambda x: np.sum(x**2, axis=1), [(-1, 1)] * 8, budget)
        self.batches = []

    def __call__(self, points):
        self.batches.append(points.copy())
        return self.evaluate(points)


class ReferenceTests(unittest.TestCase):
    def test_public_minimize_uses_release_by_default(self):
        ev = BudgetRecorder(1500)
        reference(ev, np.random.default_rng(42))
        result = minimize(lambda x: np.sum(x**2), ev.bounds, seed=42, max_evals=1500)
        np.testing.assert_array_equal(result.trace, ev.trace)
        np.testing.assert_array_equal(result.x, ev.best_x)

    def test_dbscan_pools_isolated_points_after_the_last_cluster(self):
        points = np.array([0, 0.02, 0.42, 0.70, 0.96, 0.99])[:, None]
        labels = _labels(points, ReferenceConfig(radius_ratio=0.1))
        np.testing.assert_array_equal(labels, [0, 0, 2, 2, 1, 1])
        rng = np.random.default_rng(42)
        for dimension in (2, 7, 100):
            population = rng.random((100, dimension))
            for ratio in (0.55, 0.75, 0.9):
                expected, _ = dbscan(population, ratio, 2)
                expected[expected < 0] = expected.max() + 1
                actual = _labels(population, ReferenceConfig(radius_ratio=ratio))
                np.testing.assert_array_equal(actual, expected)
        self.assertEqual(len(np.unique(_labels(population, ReferenceConfig()))), 1)

    def test_release_signs_and_filter_order(self):
        def quotas(sizes, costs):
            groups = _allocation(np.repeat(np.arange(len(sizes)), sizes),
                                 np.repeat(costs, sizes), np.random.default_rng(0),
                                 ReferenceConfig())
            return [q for _, q in groups]

        # Two groups at mean costs 2 and 5 give 3.65 and 4.34 in the MATLAB release.
        self.assertEqual(quotas([50, 50], [2, 5]), [54, 46])
        # The third group influences both others before failing the size cutoff.
        self.assertEqual(quotas([45, 45, 10], [2, 5, 10]), [21, 79])
        self.assertEqual(quotas([25, 25, 25, 25], [-2, -2, -2, -2]), [])

    def test_odd_sibling_count_and_phase_two(self):
        for corrected, expected in ((False, [100, 10, 76]), (True, [100, 10, 76, 20])):
            ev = BudgetRecorder(sum(expected))
            config = ReferenceConfig(speciation=False, fix_mutation=corrected)
            reference(ev, np.random.default_rng(22), config)
            self.assertEqual([len(x) for x in ev.batches], expected)

    def test_elite_fill_with_no_eligible_group_and_cached_reserve(self):
        ev = BudgetRecorder(201)
        states = []
        config = ReferenceConfig(min_species=101, local_probes=0)
        reference(ev, np.random.default_rng(1), config,
                  callback=lambda nfe, points, labels: states.append((nfe, points)))
        self.assertEqual([nfe for nfe, _ in states], [110, 200])
        self.assertEqual([len(x) for x in ev.batches], [100, 10, 90, 1])
        for member in ev.batches[1]:
            self.assertTrue(np.all(states[1][1] == member, axis=1).any())

    def test_deduplication_preserves_first_occurrences(self):
        raw = np.array([[0, 1], [1, 0], [1, 1], [0, 1], [1, 0]], dtype=float)
        unique, values = _unique(raw[:, ::-1], np.arange(len(raw)))
        np.testing.assert_array_equal(unique, raw[:3, ::-1])
        np.testing.assert_array_equal(values, [0, 1, 2])
        points = np.array([[0.5, -0.0], [0.5, 0.0]])
        _, values = _unique(points, np.array([4.0, 4.0]))
        self.assertEqual(len(values), 1)

    def test_crossover_returns_complementary_pairs_before_clipping(self):
        rng = np.random.default_rng(91)
        parents = rng.uniform(0.4, 0.6, size=(500, 10))
        children = _offspring(parents[::2], parents[1::2], parents, rng, ReferenceConfig())
        np.testing.assert_allclose(children[::2] + children[1::2], parents[::2] + parents[1::2])

    def test_partial_budgets_and_reproducibility(self):
        for budget in (1, 100, 104, 111, 183, 2000):
            first, second = BudgetRecorder(budget), BudgetRecorder(budget)
            reference(first, np.random.default_rng(37))
            reference(second, np.random.default_rng(37))
            self.assertEqual(first.evaluations, budget)
            self.assertTrue(np.all(np.diff(first.trace) <= 0))
            np.testing.assert_array_equal(first.trace, second.trace)
            np.testing.assert_array_equal(first.best_x, second.best_x)
            self.assertAlmostEqual(first.best_value, np.sum(first.best_x**2))


if __name__ == "__main__":
    unittest.main()
