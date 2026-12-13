"""NumPy implementation of the released GSAIS (MATLAB revision b3bb567).

The source's internal incumbent and the best point ever evaluated are distinct.
The latter, recorded by Evaluator, is the outcome of a fixed-budget run.
"""

from dataclasses import dataclass
from functools import lru_cache
from math import gamma, isfinite, pi, sin
from operator import index

import numpy as np

from .core import Evaluator, initial_points
from .optimizer import _tournament, dbscan

_LEVY_BETA = 1.5
_LEVY_SIGMA = (
    gamma(1 + _LEVY_BETA) * sin(pi * _LEVY_BETA / 2)
    / (gamma((1 + _LEVY_BETA) / 2) * _LEVY_BETA * 2 ** ((_LEVY_BETA - 1) / 2))
) ** (1 / _LEVY_BETA)


@dataclass(frozen=True)
class ReferenceConfig:
    population: int = 100
    radius_ratio: float = 0.55
    min_points: int = 2
    alpha: float = 0.25
    gamma: float = 0.33
    min_species: int = 20
    speciation: bool = True
    interaction: bool = True
    cross_species: bool = True
    local_probes: int = 5
    random_roles: bool = False
    blx_only: bool = False
    gaussian_only: bool = False
    fix_mutation: bool = False

    def __post_init__(self):
        if not 2 <= index(self.min_points) <= index(self.population):
            raise ValueError("require 2 <= min_points <= population")
        if index(self.min_species) < 2 or index(self.local_probes) < 0:
            raise ValueError("require min_species >= 2 and local_probes >= 0")
        if not isfinite(self.radius_ratio) or self.radius_ratio <= 0:
            raise ValueError("radius_ratio must be positive and finite")
        if not all(0 <= value <= 1 for value in (self.alpha, self.gamma)):
            raise ValueError("interaction coefficients must be in [0, 1]")


@lru_cache(maxsize=8)
def _upper_triangle(size):
    return np.triu_indices(size, 1)


def _labels(physical, config):
    """DBSCAN in physical coordinates, with all noise in one final mating pool."""
    if not config.speciation:
        return np.zeros(len(physical), dtype=int)
    if config.min_points != 2:
        labels, _ = dbscan(physical, config.radius_ratio, config.min_points)
    else:
        # With MinPts=2 every vertex incident to an edge is core. Each nontrivial
        # connected component is a cluster. Centering reduces Gram cancellation.
        centered = physical - physical.mean(axis=0)
        gram = centered @ centered.T
        squared = gram.diagonal()[:, None] + gram.diagonal() - 2 * gram
        distances = np.sqrt(np.maximum(squared[_upper_triangle(len(physical))], 0))
        radius = config.radius_ratio * np.median(distances)
        if radius**2 <= 1e-12 * gram.diagonal().max():
            labels, _ = dbscan(physical, config.radius_ratio, 2)
        else:
            adjacent = squared <= radius**2
            np.fill_diagonal(adjacent, False)
            unseen = adjacent.any(axis=1)
            labels = np.full(len(physical), -1, dtype=int)
            group = 0
            while unseen.any():
                frontier = np.array([unseen.argmax()])
                while frontier.size:
                    unseen[frontier] = False
                    labels[frontier] = group
                    frontier = np.flatnonzero(unseen & adjacent[frontier].any(axis=0))
                group += 1
    labels[labels < 0] = labels.max() + 1
    return labels


def _allocation(labels, values, rng, config):
    sizes = np.bincount(labels)
    means = np.bincount(labels, weights=values) / sizes
    adjusted = means
    if config.interaction and len(means) > 1:
        count = max(1, int(0.3 * len(means) + 0.5))
        order = rng.permutation(len(means)) if config.random_roles else means.argsort(kind="stable")
        predator = np.zeros(len(means), dtype=bool)
        predator[order[:count]] = True
        same_role = predator[:, None] == predator
        # These signs follow UpdateClusterFitnessAndFilter.m. Filtering is later.
        weights = np.where(same_role, -config.alpha, np.where(predator[:, None], config.gamma, -config.gamma))
        np.fill_diagonal(weights, 0)
        adjusted = means + weights @ means
    valid = np.flatnonzero((sizes >= config.min_species) & (adjusted >= 0))
    if not valid.size:
        return []
    inverse = 1 / (adjusted[valid] + 1e-12)
    quotas = np.floor(config.population * (inverse / inverse.sum()) + 0.5).astype(int)
    return [(np.flatnonzero(labels == label), int(quota)) for label, quota in zip(valid, quotas)]


def _pairs(rng, high, n):
    """Sample n ordered pairs of distinct integers from range(high)."""
    a = rng.integers(high, size=n)
    b = rng.integers(high - 1, size=n)
    return a, b + (b >= a)


def _offspring(a, b, points, rng, config):
    """Two children per mating. A donor difference may span the whole population."""
    n, d = a.shape
    kinds = 5 if d >= 8 else (4 if d > 1 else 3)
    op = np.zeros(n, dtype=int) if config.blx_only else rng.integers(kinds, size=n)
    first, second = a.copy(), b.copy()
    blend = np.flatnonzero(op == 0)
    if blend.size:
        weight = rng.uniform(-0.5, 1.5, (len(blend), d))
        first[blend] = weight * a[blend] + (1 - weight) * b[blend]
        second[blend] = weight * b[blend] + (1 - weight) * a[blend]
    differential = np.flatnonzero(op == 2)
    if differential.size:
        k = len(differential)
        x, y = _pairs(rng, len(points), k)
        step = rng.uniform(0.5, 0.8, (k, 1)) * (points[x] - points[y])
        step *= rng.random((k, d)) < 0.3
        first[differential] += step
        second[differential] -= step
    swap = np.zeros_like(a, dtype=bool)
    uniform = op == 1
    swap[uniform] = rng.random((int(uniform.sum()), d)) < 0.5
    one = op == 3
    if d > 1 and one.any():
        swap[one] = np.arange(d) >= rng.integers(1, d, (int(one.sum()), 1))
    two = op == 4
    if two.any():
        x, y = _pairs(rng, d - 1, int(two.sum()))
        swap[two] = ((np.arange(d) <= np.minimum(x, y)[:, None]) |
                     (np.arange(d) > np.maximum(x, y)[:, None]))
    first[swap], second[swap] = b[swap], a[swap]
    return np.clip(np.stack((first, second), axis=1).reshape(-1, d), 0, 1)


def _mutations(parents, best, ev, rng, config):
    n, d = parents.shape
    children = parents.copy()
    op = np.zeros(n, dtype=int) if config.gaussian_only else rng.integers(7, size=n)
    # The insertion operator needs two positions after the first coordinate.
    if d < 3:
        op[op == 5] = 0
    if d == 1:
        op[op >= 3] = 0

    rows = np.flatnonzero(op == 0)
    if rows.size:
        count = int(np.ceil(0.05 * d))
        cols = np.argpartition(rng.random((len(rows), d)), count - 1, axis=1)[:, :count]
        positions = rows[:, None], cols
        scale = 0.2 / np.sqrt(d)
        decay = 1 - (ev.evaluations + rows[:, None]) / ev.max_evals
        children[positions] += scale * (decay * rng.standard_normal(cols.shape)
                                        + best[cols] - parents[positions])
    rows = np.flatnonzero(op == 1)
    if rows.size:
        counts = rng.integers(1, 6, len(rows)) if d > 10 else np.ones(len(rows), dtype=int)
        ranks = rng.random((len(rows), d)).argsort(axis=1)
        row, col = np.nonzero(ranks < counts[:, None])
        children[rows[row], col] = rng.random(len(row))
    rows = np.flatnonzero(op == 2)
    if rows.size:
        u, v = rng.standard_normal((2, len(rows), d))
        step = _LEVY_SIGMA * u / np.maximum(np.abs(v), 1e-300) ** (1 / _LEVY_BETA)
        children[rows] += 0.01 * step

    for kind in (3, 4, 5, 6):
        rows = np.flatnonzero(op == kind)
        if not rows.size:
            continue
        if kind == 3:
            left = rng.integers(d - 1, size=len(rows))
            right = left + 1
        else:
            x, y = _pairs(rng, d - int(kind == 5), len(rows))
            left, right = np.minimum(x, y), np.maximum(x, y)
        if kind in (3, 6):
            children[rows, left] = parents[rows, right]
            children[rows, right] = parents[rows, left]
        elif kind == 4:
            for i, lo, hi in zip(rows, left, right):
                children[i, lo:hi + 1] = parents[i, lo:hi + 1][::-1]
        else:
            for i, lo, hi in zip(rows, left + 1, right + 1):
                width = hi - lo + 1
                children[i, :width] = parents[i, lo:hi + 1]
                children[i, width:hi + 1] = parents[i, :lo]
    return np.clip(children, 0, 1)


def _unique(points, costs):
    """Keep the first occurrence of every row in encounter order."""
    # Bytewise row comparison must treat -0.0 and +0.0 as the same coordinate.
    contiguous = np.ascontiguousarray(points) + 0.0
    rows = contiguous.view(np.dtype((np.void, contiguous.strides[0]))).ravel()
    keep = np.sort(np.unique(rows, return_index=True)[1])
    return points[keep], costs[keep]


def reference(ev: Evaluator, rng, config=ReferenceConfig(), *, initial=None, callback=None):
    """Minimize over all evaluated points. A callback sees each pre-filter population.

    Callbacks receive (evaluations, normalized_points, pooled_labels). The source
    uses time-based mutation decay; here progress is the fraction of budget spent.
    """
    size = config.population
    points = initial_points(ev, rng, size, initial)
    if not len(points):
        return
    costs = ev(points)
    if not ev.remaining:
        return
    order = costs.argsort(kind="stable")
    points, costs = points[order], costs[order]
    best, best_cost = points[0], costs[0]
    reserve = rng.random((min(ev.remaining, max(1, int(0.1 * size + 0.5))), ev.dimension))
    reserve_costs = ev(reserve)

    while ev.remaining:
        before = ev.evaluations
        labels = _labels(ev.decode(points), config)
        if callback is not None:
            callback(ev.evaluations, points.copy(), labels.copy())
        groups = _allocation(labels, costs, rng, config)
        chosen, scores, elites = [], [], []
        for members, quota in groups:
            local, values = points[members], costs[members]
            target = int(0.75 * quota + 0.5) if len(local) >= config.min_points else 0
            if target:
                count = min(ev.remaining, 2 * ((target + 1) // 2))
                a, b = _tournament(values, 2 * ((count + 1) // 2), rng).reshape(-1, 2).T
                children = _offspring(local[a], local[b], points, rng, config)[:count]
                # The last sibling of an odd quota is evaluated but not retained.
                child_costs = ev(children)
                if not ev.remaining:
                    return
                local = np.vstack((local, children[:target]))
                values = np.concatenate((values, child_costs[:target]))

            # The release compares the total offspring count against the mutation
            # target alone. With finite scores and 0.75 > 0.20 it skips this phase.
            if config.fix_mutation and len(members) >= config.min_points:
                count = min(int(0.2 * quota + 0.5), ev.remaining)
                if count:
                    parents = points[rng.choice(members, size=count)]
                    mutants = _mutations(parents, best, ev, rng, config)
                    values = np.concatenate((values, ev(mutants)))
                    if not ev.remaining:
                        return
                    local = np.vstack((local, mutants))
            keep = values.argsort(kind="stable")[:max(1, quota)]
            chosen.append(local[keep])
            scores.append(values[keep])
            elites.append(local[keep[0]])

        if config.cross_species and len(elites) > 1:
            a, b = np.triu_indices(len(elites), 1)
            tops = np.asarray(elites)
            swaps = _offspring(tops[a], tops[b], points, rng, config)[:ev.remaining]
            chosen.append(swaps)
            scores.append(ev(swaps))
            if not ev.remaining:
                return

        if chosen:
            new, values = _unique(np.vstack(chosen), np.concatenate(scores))
        else:
            new, values = points[:0], costs[:0]
        if len(groups) < 2 and len(new) < 20:
            new, values = _unique(np.vstack((new, reserve)), np.concatenate((values, reserve_costs)))
        order = values.argsort(kind="stable")[:size]
        points, costs = new[order], values[order]
        missing = min(size - len(points), ev.remaining)
        if missing:
            mutants = _mutations(np.broadcast_to(best, (missing, ev.dimension)), best, ev, rng, config)
            costs = np.concatenate((costs, ev(mutants)))
            if not ev.remaining:
                return
            points = np.vstack((points, mutants))
            order = costs.argsort(kind="stable")
            points, costs = points[order], costs[order]
        if costs[0] < best_cost:
            best, best_cost = points[0], costs[0]

        for _ in range(min(config.local_probes, ev.remaining)):
            candidate = np.clip(best + rng.normal(0, 0.01, ev.dimension), 0, 1)
            value = ev(candidate[None])[0]
            if value < best_cost:
                best, best_cost = candidate, value
        if ev.evaluations == before:
            raise ValueError("configuration produced no candidates; lower min_points or enable probes")
