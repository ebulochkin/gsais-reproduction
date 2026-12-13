"""First-generation checks derived from MATLAB b3bb567, independent of RNG order."""

import unittest

import numpy as np

from gsais.core import Evaluator
from gsais.reference import ReferenceConfig, reference


class FirstGenerationParity(unittest.TestCase):
    def check_crosses(self, sizes, means, expected_calls):
        # Equidistant centers keep groups separate at 0.55 times the median.
        # BLX offspring stay near their parents, so the objective can identify
        # the originating group without inspecting the optimizer's internals.
        dimension = len(sizes)
        centers = 0.2 + 0.6 * np.eye(dimension)
        initial = np.repeat(centers, sizes, axis=0)
        initial += np.linspace(-1e-4, 1e-4, len(initial))[:, None]
        evaluated_groups = []

        def objective(points):
            groups = points.argmax(axis=1)
            evaluated_groups.extend(groups)
            return np.asarray(means)[groups]

        # All 100 parents and the 10 reserve candidates precede reproduction.
        budget = 110 + sum(expected_calls)
        evaluator = Evaluator(objective, [(0, 1)] * dimension, budget)
        config = ReferenceConfig(blx_only=True)
        reference(evaluator, np.random.default_rng(42), config, initial=initial)
        expected = np.repeat(np.arange(dimension), expected_calls)
        np.testing.assert_array_equal(evaluated_groups[110:], expected)

    def test_undersized_group_influences_both_survivors_before_filtering(self):
        # Adjusted costs 5.96, 2.59, 5.09. The group of 19 is then removed.
        # Quotas 30, 70 => 23, 53 children. Both siblings are always evaluated.
        self.check_crosses([50, 31, 19], [2, 5, 7], [24, 54, 0])

    def test_two_predators_and_negative_score_at_size_threshold(self):
        # round(0.3 * 5) = 2 predators. Costs 9.74, 10.99, -2.99, 2.01, 12.01
        # leave quotas 13, 12, 0, 64, 11 after filtering only the third group.
        self.check_crosses([20] * 5, [1, 2, 4, 8, 16], [10, 10, 0, 48, 8])

    def test_population_fill_uses_previous_elite_even_if_reserve_improves_record(self):
        batches = []

        def distance_to_ones(points):
            batches.append(points.copy())
            return np.sum((1 - points) ** 2, axis=1)

        # With one group of 100 identical points, all 76 crossover evaluations
        # duplicate the old elite. The ten cached reserve points beat it, but
        # MATLAB only updates the search incumbent after filling the population.
        config = ReferenceConfig(speciation=False, blx_only=True, gaussian_only=True)
        ev = Evaluator(distance_to_ones, [(0, 1)] * 5, max_evals=100 + 10 + 76 + 8)
        reference(ev, np.random.default_rng(42), config, initial=np.zeros((100, 5)))
        points = np.vstack(batches)
        self.assertTrue(np.all(points[100:110] > 0))
        self.assertLess(ev.trace[109], ev.trace[99])
        np.testing.assert_array_equal(points[110:186], 0)
        # ceil(0.05 * 5) = 1 mutated coordinate around the old all-zero elite.
        self.assertTrue(np.all(np.count_nonzero(points[186:], axis=1) <= 1))
