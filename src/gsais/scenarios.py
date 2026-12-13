"""Fixed scenarios and a reproducible distribution of held-out robot maps."""

from dataclasses import replace

import numpy as np

from .robot import CASES, PathProblem


MAP_SEED = 871043
GAP_WIDTHS = (0.50, 0.80, 1.10)
HOLDOUT_COUNT = 30
CLOSURE = (6.0, 1.25, 1.15)


def gates_with_width(width):
    """The inflated disks leave a vertical opening of exactly width at each gate."""
    obstacles = []
    problem = CASES["gates"]
    margin = problem.robot_radius + problem.safety_margin
    for x, center in ((3.0, 4.5), (6.0, 3.2), (9.0, 4.5)):
        obstacles.append((x, 1.5, center - width / 2 - 1.5 - margin))
        obstacles.append((x, 6.5, 6.5 - center - width / 2 - margin))
    return replace(problem, obstacles=tuple(obstacles))


def blocked_island():
    """Close the entire lower branch at x=6 before the robot starts moving."""
    original = CASES["island"]
    return replace(original, obstacles=(*original.obstacles, CLOSURE))


NAMED = {
    **CASES,
    # The central opening is 40 cm after inflation; two long outer bypasses remain.
    "corridors": PathProblem(CASES["slalom"].stations, ((6.0, 2.45, 1.15), (6.0, 5.85, 1.15))),
    **{f"gap{round(100 * width)}": gates_with_width(width) for width in GAP_WIDTHS},
}


def holdout_map(index):
    """Sample a guaranteed feasible map independently of optimizer performance.

    Disk radii are capped by the distance to a piecewise-linear witness. Its
    heights are snapped to the 161-level lattice, so grid feasibility follows
    by construction. The witness is never passed to an optimizer.
    """
    if not 0 <= index < HOLDOUT_COUNT:
        raise ValueError(f"holdout index must lie in [0, {HOLDOUT_COUNT})")
    rng = np.random.default_rng(np.random.SeedSequence((MAP_SEED, index)))
    template = CASES["gates"]
    stations = np.array(template.stations)
    knots = (template.start[0], 3.0, 6.0, 9.0, template.goal[0])
    knot_y = [template.start[1], *rng.uniform(2.65, 5.35, 3), template.goal[1]]
    witness = np.interp(stations, knots, knot_y)
    low, high = template.bounds[0]
    step = (high - low) / 160
    witness = low + np.round((witness - low) / step) * step
    points = template.waypoints(witness)
    directions = np.diff(points, axis=0)
    margin = template.robot_radius + template.safety_margin
    obstacles = []
    # Each map has three cross-sections, each with a disk on one or both sides.
    for x in (3.0, 6.0, 9.0):
        sides = (False, True) if rng.random() < 0.65 else (bool(rng.integers(2)),)
        for upper in sides:
            cy = rng.uniform(5.9, 7.3) if upper else rng.uniform(0.7, 2.1)
            cx = x + rng.uniform(-0.45, 0.45)
            remaining = (cx, cy) - points[:-1]
            t = np.sum(remaining * directions, axis=1) / np.sum(directions**2, axis=1)
            distance = np.linalg.norm(remaining - directions * np.clip(t, 0, 1)[:, None], axis=1)
            available = distance.min() - margin
            radius = float(min(rng.uniform(1.6, 2.7), available * rng.uniform(0.72, 0.98)))
            obstacles.append((float(cx), float(cy), radius))
    return replace(template, obstacles=tuple(obstacles))


def signatures(problem, heights):
    """Above/below every disk at its center x; these signatures are descriptive."""
    y = np.asarray(heights)
    paths = problem.waypoints(y)[..., 1]
    disks = np.asarray(problem.obstacles)
    x = problem._x
    left = np.searchsorted(x, disks[:, 0], side="right") - 1
    fraction = (disks[:, 0] - x[left]) / (x[left + 1] - x[left])
    crossings = paths[..., left] * (1 - fraction) + paths[..., left + 1] * fraction
    return crossings > disks[:, 1]
