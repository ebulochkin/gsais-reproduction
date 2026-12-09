"""Continuous population baselines under a shared evaluation budget."""

import numpy as np

from .core import initial_points


def ga(evaluator, rng, population, *, initial=None):
    """Elitist real-coded GA with tournament selection and BLX-0.5 crossover."""
    if population < 2:
        raise ValueError("GA needs a population size of at least two")
    points = initial_points(evaluator, rng, population, initial)
    costs = evaluator(points)
    dimension = evaluator.dimension

    while evaluator.remaining:
        # A cached elite competes alongside the children of each generation.
        count = min(population - 1, evaluator.remaining)
        competitors = rng.integers(population, size=(count, 2, 3))
        winner = costs[competitors].argmin(axis=-1, keepdims=True)
        parents = np.take_along_axis(competitors, winner, axis=-1)[..., 0]
        first, second = points[parents[:, 0]], points[parents[:, 1]]

        blend = rng.uniform(-0.5, 1.5, size=(count, dimension))
        children = first + blend * (second - first)
        mutate = rng.random(children.shape) < 1 / dimension
        children[mutate] += rng.normal(0, 0.05, size=np.count_nonzero(mutate))
        np.clip(children, 0, 1, out=children)

        child_costs = evaluator(children)
        elite = costs.argmin()
        points = np.vstack((points[elite], children))
        costs = np.concatenate((costs[elite : elite + 1], child_costs))


def _donors(rng, population, count):
    """Uniform distinct donor indices, excluding each row's own target."""
    target = np.arange(count)
    first = rng.integers(population - 1, size=count)
    first += first >= target

    second = rng.integers(population - 2, size=count)
    second += second >= np.minimum(target, first)
    second += second >= np.maximum(target, first)

    third = rng.integers(population - 3, size=count)
    excluded = np.sort(np.stack((target, first, second)), axis=0)
    for index in excluded:
        third += third >= index
    return first, second, third


def de(evaluator, rng, population, *, initial=None):
    """Generational DE/rand/1/bin with F=0.8, CR=0.9 and clipping."""
    if population < 4:
        raise ValueError("DE/rand/1/bin needs a population size of at least four")
    points = initial_points(evaluator, rng, population, initial)
    costs = evaluator(points)
    dimension = evaluator.dimension

    while evaluator.remaining:
        count = min(population, evaluator.remaining)
        first, second, third = _donors(rng, population, count)
        mutants = points[first] + 0.8 * (points[second] - points[third])
        cross = rng.random((count, dimension)) < 0.9
        cross[np.arange(count), rng.integers(dimension, size=count)] = True
        trials = np.clip(np.where(cross, mutants, points[:count]), 0, 1)

        trial_costs = evaluator(trials)
        keep = np.flatnonzero(trial_costs <= costs[:count])
        points[keep] = trials[keep]
        costs[keep] = trial_costs[keep]


def random_search(evaluator, rng, population, *, initial=None):
    """Independent uniform sampling in batches of at most population points."""
    evaluator(initial_points(evaluator, rng, population, initial))
    while evaluator.remaining:
        evaluator(initial_points(evaluator, rng, population))
