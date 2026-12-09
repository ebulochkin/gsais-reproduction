"""Objective accounting shared by the continuous optimizers."""

from operator import index

import numpy as np


class Evaluator:
    """Evaluate normalized points and count each point once against the budget.

    The objective receives an array of shape (n, d) in the original coordinates
    and must return one finite minimizing cost for each row.
    """

    def __init__(self, objective, bounds, max_evals):
        bounds = np.array(bounds, dtype=float, copy=True)
        if bounds.ndim != 2 or bounds.shape[1] != 2 or len(bounds) == 0:
            raise ValueError("bounds must have shape (dimension, 2)")
        if not np.all(np.isfinite(bounds)) or np.any(bounds[:, 0] >= bounds[:, 1]):
            raise ValueError("bounds must be finite and strictly increasing")
        self.max_evals = index(max_evals)
        if self.max_evals < 1:
            raise ValueError("max_evals must be positive")

        bounds.flags.writeable = False
        self.bounds = bounds
        self.dimension = len(bounds)
        self.objective = objective
        self.evaluations = 0
        self.best_value = np.inf
        self.best_x = None
        self._trace = np.empty(self.max_evals, dtype=float)

    @property
    def remaining(self):
        return self.max_evals - self.evaluations

    @property
    def trace(self):
        return self._trace[: self.evaluations]

    def decode(self, x):
        """Map [0, 1]^d into the original box."""
        return (1 - x) * self.bounds[:, 0] + x * self.bounds[:, 1]

    def evaluate(self, x):
        x = np.asarray(x, dtype=float)
        if x.ndim != 2 or x.shape[1] != self.dimension or x.shape[0] == 0:
            raise ValueError("points must have shape (n, dimension) with n > 0")
        if len(x) > self.remaining:
            raise ValueError("objective evaluation budget exceeded")
        if not np.all(np.isfinite(x) & (x >= 0) & (x <= 1)):
            raise ValueError("normalized points must be in [0, 1]")

        decoded = self.decode(x)
        values = np.asarray(self.objective(decoded), dtype=float)
        if values.shape != (len(x),) or not np.all(np.isfinite(values)):
            raise ValueError("objective must return one finite value per point")

        end = self.evaluations + len(x)
        np.minimum(
            np.minimum.accumulate(values),
            self.best_value,
            out=self._trace[self.evaluations : end],
        )
        self.evaluations = end
        best_index = np.argmin(values)
        if values[best_index] < self.best_value:
            self.best_value = float(values[best_index])
            self.best_x = decoded[best_index].copy()
        return values

    __call__ = evaluate


def initial_points(evaluator, rng, population, initial=None):
    """Use a common initial sample when the comparison supplies one."""
    population = index(population)
    if population < 1:
        raise ValueError("population must be positive")
    size = min(population, evaluator.remaining)
    if initial is None:
        return rng.random((size, evaluator.dimension))
    initial = np.asarray(initial, dtype=float)
    if initial.shape != (population, evaluator.dimension):
        raise ValueError("initial must have shape (population, dimension)")
    return initial[:size].copy()
