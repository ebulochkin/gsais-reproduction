"""Continuous GSAIS reconstructed from Gromov et al., §2 and Appendix A."""

from dataclasses import dataclass
from itertools import combinations
from math import isfinite
from operator import index
from typing import Callable, Literal

import numpy as np
from numpy.typing import NDArray

from .core import Evaluator, initial_points


@dataclass(frozen=True)
class Config:
    population: int = 100
    radius_ratio: float = 0.55
    min_points: int = 2
    alpha: float = 0.25
    gamma: float = 0.33
    omega: float = 0.2
    crossover_share: float = 0.75
    crossover_range: float = 0.5
    mutation_share: float = 0.2
    mutation_rate: float = 0.05
    mutation_scale: float = 0.2
    immigrant_share: float = 0.1
    interaction: Literal["roles", "none", "repulsion", "random_roles"] = "roles"
    speciation: bool = True
    cross_species: bool = True

    def __post_init__(self):
        if not 2 <= index(self.min_points) <= index(self.population):
            raise ValueError("require 2 <= min_points <= population")
        positive = (self.radius_ratio, self.mutation_scale)
        if not 0 < self.omega <= 1 or not all(isfinite(x) and x > 0 for x in positive):
            raise ValueError("omega, radius_ratio and mutation_scale must be positive (omega <= 1)")
        if not all(0 <= p <= 1 for p in (self.alpha, self.gamma, self.crossover_share,
                                         self.crossover_range, self.mutation_share,
                                         self.mutation_rate, self.immigrant_share)):
            raise ValueError("rates and interaction coefficients must lie in [0, 1]")
        if self.interaction not in {"roles", "random_roles", "none", "repulsion"}:
            raise ValueError("unknown interaction mode")


@dataclass(frozen=True)
class Diagnostics:
    evaluations: int
    points: NDArray
    labels: NDArray
    predators: NDArray
    median_distance: float
    n_clusters: int
    n_noise: int


@dataclass(frozen=True)
class Result:
    x: NDArray
    value: float
    evaluations: int
    trace: NDArray


def _distances(points):
    delta = points[:, None] - points
    return np.sqrt(np.einsum("ijk,ijk->ij", delta, delta))


def dbscan(points, radius_ratio, min_points):
    """Dense Euclidean DBSCAN. Count self and break ambiguous border ties by input order."""
    distances = _distances(points)
    pairs = distances[np.triu_indices(len(points), 1)]
    median = float(np.median(pairs)) if len(pairs) else 0.0
    adjacent = distances <= radius_ratio * median
    core = adjacent.sum(axis=1) >= min_points
    labels = np.full(len(points), -1, dtype=int)
    label = 0
    for start in np.flatnonzero(core):
        if labels[start] >= 0:
            continue
        labels[start] = label
        pending = [start]
        while pending:
            node = pending.pop()
            neighbors = np.flatnonzero(adjacent[node] & (labels < 0))
            labels[neighbors] = label
            pending.extend(neighbors[core[neighbors]])
        label += 1
    return labels, median


def predator_probabilities(sizes, omega, population):
    """Integrate q times the truncated exponential density in Eq. (8)."""
    delta = np.asarray(sizes, dtype=float) * (len(sizes) / population) * (1 + 1 / omega)
    probability = 1 / delta
    small = delta < 1e-3
    moderate = (delta >= 1e-3) & (delta < 700)
    probability[moderate] -= 1 / np.expm1(delta[moderate])
    probability[small] = 0.5 - delta[small] / 12
    return probability


def adjusted_costs(means, centroids, predators, alpha, gamma):
    same_role = predators[:, None] == predators
    effects = np.where(same_role, alpha, np.where(predators[:, None], -gamma, gamma))
    np.fill_diagonal(effects, 0)
    return means + (effects * np.exp(-_distances(centroids))) @ means


def selection_proportions(costs, epsilon=1e-12):
    """Apply Eq. (10) after shifting negative scores into its domain."""
    costs = np.asarray(costs, dtype=float)
    positive = costs - min(0.0, costs.min()) + epsilon
    inverse = positive.min() / positive
    return inverse / inverse.sum()


def _tournament(values, count, rng):
    opponents = rng.integers(len(values), size=(count, 3))
    return opponents[np.arange(count), values[opponents].argmin(axis=1)]


def _cross(a, b, amount, rng):
    weight = rng.uniform(-amount, 1 + amount, size=a.shape)
    difference = a - b
    pair = np.stack((b + weight * difference, a - weight * difference), axis=1)
    return np.clip(pair.reshape(-1, a.shape[1]), 0, 1)


def _mutate(parents, config, ev, rng):
    count, dimension = parents.shape
    changed = int(np.ceil(dimension * config.mutation_rate))
    if not changed:
        return parents.copy()
    coordinates = np.argpartition(rng.random(parents.shape), changed - 1, axis=1)[:, :changed]
    index = np.arange(count)[:, None], coordinates
    children = parents.copy()
    # Decay the Gaussian scale with evaluation progress, not wall time.
    sigma = config.mutation_scale * (1 - ev.evaluations / ev.max_evals) / np.sqrt(dimension)
    children[index] += sigma * rng.standard_normal(coordinates.shape)
    return np.clip(children, 0, 1)


def _ranked_unique(points, values):
    _, unique = np.unique(points, axis=0, return_index=True)
    order = unique[np.argsort(values[unique], kind="stable")]
    return points[order], values[order]


def _species(points, values, rng, config):
    if config.speciation:
        labels, median = dbscan(points, config.radius_ratio, config.min_points)
    else:
        labels, median = np.zeros(len(points), dtype=int), float("nan")
    n_clusters = labels.max() + 1
    noise = np.flatnonzero(labels < 0)
    groups = [np.flatnonzero(labels == label) for label in range(n_clusters)]
    groups.extend(np.array([point]) for point in noise)

    means = np.array([values[group].mean() for group in groups])
    # Noise gets an independent quota and no species-level interaction.
    predators = np.zeros(n_clusters, dtype=bool)
    if n_clusters >= 2 and config.interaction != "none":
        centroids = np.array([points[group].mean(axis=0) for group in groups[:n_clusters]])
        sizes = np.array([len(group) for group in groups[:n_clusters]])
        if config.interaction in ("roles", "random_roles"):
            probabilities = predator_probabilities(sizes, config.omega, sizes.sum())
            if config.interaction == "random_roles":
                probabilities = probabilities.mean()
            predators = rng.random(n_clusters) < probabilities
        means[:n_clusters] = adjusted_costs(
            means[:n_clusters], centroids, predators, config.alpha, config.gamma
        )
    return groups, selection_proportions(means), labels, predators, median


def gsais(
    ev: Evaluator,
    rng: np.random.Generator,
    config: Config = Config(),
    *,
    initial: NDArray | None = None,
    callback: Callable[[Diagnostics], None] | None = None,
) -> None:
    """Spend the available budget and store the incumbent and trace in ev."""
    size = config.population
    points = initial_points(ev, rng, size, initial)
    if not len(points):
        return
    values = ev(points)
    while ev.remaining:
        before = ev.evaluations
        groups, proportions, labels, predators, median = _species(points, values, rng, config)
        n_clusters = len(predators)
        if callback is not None:
            callback(Diagnostics(before, points.copy(), labels, predators,
                                 median, n_clusters, int(np.count_nonzero(labels < 0))))

        selected, scored, elites = [], [], []
        quotas = (size * proportions).astype(int)
        for index, (group, quota) in enumerate(zip(groups, quotas)):
            local, costs = points[group], values[group]
            if index < n_clusters:
                n_cross = min(int(config.crossover_share * quota), ev.remaining)
                if n_cross:
                    n_pairs = (n_cross + 1) // 2
                    a, b = _tournament(costs, 2 * n_pairs, rng).reshape(2, n_pairs)
                    children = _cross(local[a], local[b], config.crossover_range, rng)[:n_cross]
                    child_costs = ev(children)
                else:
                    children, child_costs = local[:0], costs[:0]

                n_mutate = min(int(config.mutation_share * quota), ev.remaining)
                if n_mutate:
                    parents = local[rng.integers(len(local), size=n_mutate)]
                    mutants = _mutate(parents, config, ev, rng)
                    child_costs = np.concatenate((child_costs, ev(mutants)))
                    children = np.vstack((children, mutants))
                local, costs = _ranked_unique(np.vstack((local, children)),
                                              np.concatenate((costs, child_costs)))
                elites.append(local[0])
            elif quota and config.mutation_share:
                # An isolated agent with an allocated slot can search its neighborhood.
                count = min(max(1, int(config.mutation_share * quota)), ev.remaining)
                mutants = _mutate(np.repeat(local, count, axis=0), config, ev, rng)
                local, costs = _ranked_unique(np.vstack((local, mutants)),
                                              np.concatenate((costs, ev(mutants))))
            take = max(1, quota)
            selected.append(local[:take])
            scored.append(costs[:take])
            if not ev.remaining:
                return

        next_points, next_values = np.vstack(selected), np.concatenate(scored)
        if config.cross_species and n_clusters > 1:
            pairs = np.array(list(combinations(range(n_clusters), 2)))
            tops = np.asarray(elites)
            swaps = _cross(tops[pairs[:, 0]], tops[pairs[:, 1]], config.crossover_range, rng)
            swaps = swaps[:ev.remaining]
            next_values = np.concatenate((next_values, ev(swaps)))
            next_points = np.vstack((next_points, swaps))
        next_points, next_values = _ranked_unique(next_points, next_values)
        if not ev.remaining:
            return

        immigrants = 0
        if n_clusters < 2:
            immigrants = min(max(0, size - len(next_points)), int(size * config.immigrant_share))
        # One generation must make progress even when all local quotas round to zero.
        missing = max(size - len(next_points) - immigrants, int(ev.evaluations == before))
        fresh = rng.random((min(immigrants, ev.remaining), ev.dimension))
        if len(fresh):
            next_values = np.concatenate((next_values, ev(fresh)))
            next_points = np.vstack((next_points, fresh))
        missing = min(missing, ev.remaining)
        if missing:
            elite = next_points[next_values.argmin()]
            completed = _mutate(np.repeat(elite[None], missing, axis=0), config, ev, rng)
            next_values = np.concatenate((next_values, ev(completed)))
            next_points = np.vstack((next_points, completed))
        order = np.argsort(next_values, kind="stable")[:size]
        points, values = next_points[order], next_values[order]


def minimize(objective, bounds, *, max_evals=10_000, seed=None, config=None, vectorized=False):
    """Minimize a finite scalar objective over a box.

    By default objective receives one decoded point. With vectorized=True it
    receives an (n, d) array and returns n values. The default implements the
    released algorithm. Pass the original Config to replay the paper model.
    """
    from .reference import ReferenceConfig, reference

    evaluate = objective if vectorized else lambda points: np.array([objective(x) for x in points])
    ev = Evaluator(evaluate, bounds, max_evals)
    if config is None:
        config = ReferenceConfig()
    if isinstance(config, ReferenceConfig):
        reference(ev, np.random.default_rng(seed), config)
    elif isinstance(config, Config):
        gsais(ev, np.random.default_rng(seed), config)
    else:
        raise TypeError("config must be a ReferenceConfig or Config")
    return Result(ev.best_x, ev.best_value, ev.evaluations, ev.trace.copy())
