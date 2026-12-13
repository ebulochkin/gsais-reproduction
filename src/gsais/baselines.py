"""Continuous population baselines under a shared evaluation budget."""

import numpy as np

from .core import initial_points


def ga(evaluator, rng, population, *, initial=None, callback=None):
    """Elitist real-coded GA with tournament selection and BLX-0.5 crossover."""
    if population < 2:
        raise ValueError("GA needs a population size of at least two")
    points = initial_points(evaluator, rng, population, initial)
    costs = evaluator(points)
    dimension = evaluator.dimension

    while evaluator.remaining:
        if callback is not None:
            callback(evaluator.evaluations, points.copy(), np.zeros(len(points), dtype=int))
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
    _de(evaluator, rng, population, initial, adaptive=False)


def jde(evaluator, rng, population, *, initial=None):
    """DE/rand/1/bin with the self-adaptation rule from Brest et al. (2006)."""
    _de(evaluator, rng, population, initial, adaptive=True)


def _jde_parameters(rng, scales, crossover_rates):
    """Propose new individual F and CR values independently at probability 0.1."""
    scale_values, scale_draws, crossover_values, crossover_draws = rng.random((4, len(scales)))
    trial_scales = np.where(scale_draws < 0.1, 0.1 + 0.9 * scale_values, scales)
    trial_rates = np.where(crossover_draws < 0.1, crossover_values, crossover_rates)
    return trial_scales, trial_rates


def _de(evaluator, rng, population, initial, *, adaptive):
    if population < 4:
        raise ValueError("DE/rand/1/bin needs a population size of at least four")
    points = initial_points(evaluator, rng, population, initial)
    costs = evaluator(points)
    dimension = evaluator.dimension
    scale, crossover_rate = 0.8, 0.9
    if adaptive:
        # Match the fixed DE controls at initialization to isolate self-adaptation.
        scales = np.full(population, scale)
        crossover_rates = np.full(population, crossover_rate)

    while evaluator.remaining:
        count = min(population, evaluator.remaining)
        if adaptive:
            trial_scales, trial_rates = _jde_parameters(rng, scales[:count], crossover_rates[:count])
            scale, crossover_rate = trial_scales[:, None], trial_rates[:, None]
        first, second, third = _donors(rng, population, count)
        mutants = points[first] + scale * (points[second] - points[third])
        cross = rng.random((count, dimension)) < crossover_rate
        cross[np.arange(count), rng.integers(dimension, size=count)] = True
        trials = np.clip(np.where(cross, mutants, points[:count]), 0, 1)

        trial_costs = evaluator(trials)
        keep = np.flatnonzero(trial_costs <= costs[:count])
        points[keep] = trials[keep]
        costs[keep] = trial_costs[keep]
        if adaptive:
            scales[keep] = trial_scales[keep]
            crossover_rates[keep] = trial_rates[keep]


def random_search(evaluator, rng, population, *, initial=None):
    """Independent uniform sampling in batches of at most population points."""
    evaluator(initial_points(evaluator, rng, population, initial))
    while evaluator.remaining:
        evaluator(initial_points(evaluator, rng, population))
