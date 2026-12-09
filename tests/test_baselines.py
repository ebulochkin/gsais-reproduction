import unittest
from unittest.mock import Mock, patch

import numpy as np

from gsais.baselines import _donors, _jde_parameters, de, ga, jde, random_search
from gsais.benchmarks import BENCHMARK_NAMES, benchmark
from gsais.core import Evaluator


class EvaluatorTests(unittest.TestCase):
    def test_decoding_and_budget_accounting(self):
        objective = lambda points: (points[:, 0] - 12) ** 2
        evaluator = Evaluator(objective, [(10, 14)], 4)
        np.testing.assert_array_equal(evaluator([[0], [0.25], [1]]), [4, 1, 4])
        np.testing.assert_array_equal(evaluator.trace, [4, 1, 1])
        np.testing.assert_array_equal(evaluator.best_x, [11])

        with self.assertRaisesRegex(ValueError, "budget exceeded"):
            evaluator([[0.5], [0.75]])
        self.assertEqual(evaluator.evaluations, 3)
        evaluator([[0.5]])
        self.assertEqual(evaluator.remaining, 0)
        np.testing.assert_array_equal(evaluator.trace, [4, 1, 1, 0])
        np.testing.assert_array_equal(evaluator.best_x, [12])


class BenchmarkTests(unittest.TestCase):
    def test_declared_minima_and_positive_neighbor(self):
        for name in (*BENCHMARK_NAMES, "sphere_shifted"):
            with self.subTest(name=name):
                problem = benchmark(name, 30)
                near = problem.optimum_x.copy()
                near[0] += 1e-8
                costs = problem.objective(np.stack((problem.optimum_x, near)))
                self.assertEqual(costs[0], problem.optimum_value)
                self.assertGreater(costs[1], problem.optimum_value)

    def test_shifted_griewank_formula(self):
        problem = benchmark("griewank", 2)
        x = np.array([[101.0, 100 + np.sqrt(2)]])
        expected = 3 / 4000 + 1 - np.cos(1) ** 2
        np.testing.assert_allclose(problem.objective(x), [expected])

    def test_schwefel12_squared_prefix_sums(self):
        problem = benchmark("schwefel12", 3)
        candidates = np.array([[1.0, -1.0, 0.0], [1.0, -1.0, 2.0], [-2.0, 1.0, -1.0]])
        np.testing.assert_array_equal(problem.objective(candidates), [1, 5, 9])
        np.testing.assert_array_equal(problem.bounds, [[-100, 100]] * 3)


class BaselineTests(unittest.TestCase):
    def test_distinct_de_donors_exclude_target(self):
        rng = np.random.default_rng(42)
        for size in (4, 11):
            rows = np.stack((np.arange(size), *_donors(rng, size, size)), axis=1)
            self.assertTrue(np.all(np.diff(np.sort(rows, axis=1), axis=1) > 0))
            self.assertTrue(np.all((rows >= 0) & (rows < size)))

    def test_seed_initialization_and_partial_final_batch(self):
        problem = benchmark("sphere", 2)
        initial = np.random.default_rng(0).random((8, 2))
        initial_costs = problem.objective(200 * initial - 100)
        for method in (ga, de, jde, random_search):
            with self.subTest(method=method.__name__):
                first = Evaluator(problem.objective, problem.bounds, 35)
                second = Evaluator(problem.objective, problem.bounds, 35)
                for evaluator in (first, second):
                    method(evaluator, np.random.default_rng(1), 8, initial=initial)
                    self.assertEqual(evaluator.evaluations, 35)
                    np.testing.assert_allclose(evaluator.trace[:8], np.minimum.accumulate(initial_costs))
                    self.assertTrue(np.all(np.diff(evaluator.trace) <= 0))
                    self.assertEqual(evaluator.best_value, evaluator.trace[-1])
                np.testing.assert_array_equal(first.trace, second.trace)
                np.testing.assert_array_equal(first.best_x, second.best_x)

    def test_jde_proposes_controls_independently(self):
        rng = Mock()
        rng.random.return_value = np.array([
            [0.5, 0.6], [0.09, 0.10], [0.2, 0.3], [0.10, 0.09],
        ])
        scales, rates = _jde_parameters(rng, np.full(2, 0.8), np.full(2, 0.9))
        np.testing.assert_allclose(scales, [0.55, 0.8])
        np.testing.assert_allclose(rates, [0.9, 0.3])

    def test_jde_inherits_controls_only_for_accepted_trials(self):
        objective = Mock(side_effect=[
            np.full(4, 10.0), np.array([3.0, 12.0, 10.0, 15.0]), np.zeros(4),
        ])
        proposals = np.array([0.2, 0.3, 0.4, 0.5]), np.array([0.6, 0.7, 0.75, 0.8])
        observed = []

        def propose(rng, scales, rates):
            observed.append((scales.copy(), rates.copy()))
            return proposals

        evaluator = Evaluator(objective, [(0, 1), (0, 1)], 12)
        with patch("gsais.baselines._jde_parameters", side_effect=propose):
            jde(evaluator, np.random.default_rng(42), 4)
        np.testing.assert_array_equal(observed[0], [[0.8] * 4, [0.9] * 4])
        np.testing.assert_array_equal(observed[1], [[0.2, 0.8, 0.4, 0.8], [0.6, 0.9, 0.75, 0.9]])
