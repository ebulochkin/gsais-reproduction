import unittest

import numpy as np

from gsais import Config, minimize
from gsais.optimizer import adjusted_costs, dbscan, predator_probabilities, selection_proportions


class OptimizerTests(unittest.TestCase):
    def test_dbscan_distinguishes_density_and_noise(self):
        points = np.array([0, 0.03, 0.06, 0.48, 0.92, 0.95, 1.0])[:, None]
        labels, median = dbscan(points, radius_ratio=0.25, min_points=2)
        np.testing.assert_array_equal(labels, [0, 0, 0, -1, 1, 1, 1])
        self.assertAlmostEqual(median, 0.48)

    def test_predator_probabilities_integrate_density(self):
        sizes = np.array([1, 2, 9])
        probabilities = predator_probabilities(sizes, omega=0.2, population=12)
        q = np.linspace(0, 1, 10_001)
        delta = (1.5 * sizes)[:, None]
        exact = np.trapezoid(q * delta * np.exp(-delta * q) / -np.expm1(-delta), q)
        np.testing.assert_allclose(probabilities, exact, atol=2e-8)
        self.assertTrue(np.all(np.diff(probabilities) < 0))

    def test_roles_change_cost_with_directed_sign_and_distance(self):
        means = np.array([2.0, 4.0, 5.0])
        coords = np.array([0.0, 0.25, 1.0])[:, None]
        roles = np.array([True, False, False])
        costs = adjusted_costs(means, coords, roles, 0.25, 0.33)
        expected = [
            2 - 0.33 * (4 * np.exp(-0.25) + 5 * np.exp(-1)),
            4 + 0.33 * 2 * np.exp(-0.25) + 0.25 * 5 * np.exp(-0.75),
            5 + 0.33 * 2 * np.exp(-1) + 0.25 * 4 * np.exp(-0.75),
        ]
        np.testing.assert_allclose(costs, expected)

    def test_inverse_selection_handles_negative_and_equal_scores(self):
        np.testing.assert_allclose(selection_proportions([-1, -1]), [0.5, 0.5])
        weights = selection_proportions([-2, 1, 4])
        self.assertTrue(np.all(weights > 0))
        self.assertAlmostEqual(weights.sum(), 1)
        self.assertTrue(np.all(np.diff(weights) < 0))

    def test_seed_budget_and_physical_bounds(self):
        calls = []
        bounds = [(-3, 1), (12, 17)]

        def objective(point):
            calls.append(point.copy())
            return (point[0] + 1) ** 2 + (point[1] - 13) ** 2 - 4

        config = Config(population=13)
        first = minimize(objective, bounds, seed=10, max_evals=311, config=config)
        self.assertEqual(len(calls), 311)
        second = minimize(objective, bounds, seed=10, max_evals=311, config=config)
        np.testing.assert_array_equal(first.trace, second.trace)
        self.assertTrue(np.all(np.diff(first.trace) <= 0))
        self.assertTrue(np.all((np.array(calls) >= [-3, 12]) & (np.array(calls) <= [1, 17])))
        self.assertAlmostEqual(first.value, objective(first.x))
        self.assertLess(first.value, -3.95)

    def test_no_variation_and_budget_below_population(self):
        empty_operators = Config(crossover_share=0, mutation_share=0, mutation_rate=0)
        for budget in (7, 137):
            result = minimize(lambda x: 1.0, [(0, 1)], max_evals=budget, seed=9, config=empty_operators)
            self.assertEqual(result.evaluations, budget)
            np.testing.assert_array_equal(result.trace, np.ones(budget))
