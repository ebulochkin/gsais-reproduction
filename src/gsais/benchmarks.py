"""Deterministic functions from Gromov et al., Appendix B, Table 11."""

from collections.abc import Callable
from dataclasses import dataclass
from operator import index

import numpy as np


@dataclass(frozen=True)
class Benchmark:
    name: str
    dimension: int
    bounds: np.ndarray
    objective: Callable[[np.ndarray], np.ndarray]
    optimum_x: np.ndarray
    optimum_value: float = 0.0


def sphere(x):
    return np.sum(x**2, axis=-1)


def sum_squares(x):
    return np.sum(np.arange(1, x.shape[-1] + 1) * x**2, axis=-1)


def schwefel222(x):
    absolute = np.abs(x)
    return np.sum(absolute, axis=-1) + np.prod(absolute, axis=-1)


def schwefel12(x):
    # Table 11 squares every prefix sum. The public MATLAB code squares only the total.
    return np.sum(np.cumsum(x, axis=-1) ** 2, axis=-1)


def rastrigin(x):
    return np.sum(x**2 + 20 * np.sin(np.pi * x) ** 2, axis=-1)


def rosenbrock(x):
    return np.sum(100 * (x[..., 1:] - x[..., :-1] ** 2) ** 2 + (x[..., :-1] - 1) ** 2, axis=-1)


def griewank(x):
    # Use the canonical sum of squares with the shift and cosine product of Table 11.
    z = x - 100
    phase = z / np.sqrt(np.arange(1, z.shape[-1] + 1))
    return np.sum(z**2, axis=-1) / 4000 + (1 - np.prod(np.cos(phase), axis=-1))


def ackley(x):
    radial = -0.2 * np.sqrt(np.mean(x**2, axis=-1))
    periodic = -2 * np.mean(np.sin(np.pi * x) ** 2, axis=-1)
    return -20 * np.expm1(radial) - np.e * np.expm1(periodic)


_PAPER_CASES = {
    "sphere": (sphere, 100, 0),
    "sum_squares": (sum_squares, 10, 0),
    "schwefel222": (schwefel222, 10, 0),
    "schwefel12": (schwefel12, 100, 0),
    "rastrigin": (rastrigin, 5.12, 0),
    "rosenbrock": (rosenbrock, 30, 1),
    "griewank": (griewank, 600, 100),
    "ackley": (ackley, 32, 0),
}
BENCHMARK_NAMES = tuple(_PAPER_CASES)


def benchmark(name, dimension):
    """Instantiate a paper function or the displaced-sphere control."""
    dimension = index(dimension)
    if dimension < 2:
        raise ValueError("benchmark dimension must be at least two")
    if name == "sphere_shifted":
        radius = 100
        optimum = np.where(np.arange(dimension) % 2 == 0, 35.0, -35.0)

        def objective(x):
            return sphere(x - optimum)
    else:
        objective, radius, center = _PAPER_CASES[name]
        optimum = np.full(dimension, center, dtype=float)

    bounds = np.tile(np.array([-radius, radius], dtype=float), (dimension, 1))
    optimum.flags.writeable = False
    bounds.flags.writeable = False
    return Benchmark(name, dimension, bounds, objective, optimum)
