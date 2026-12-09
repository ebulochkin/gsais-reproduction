"""Geometric planning for a disk-shaped differential-drive robot."""

from dataclasses import dataclass

import numpy as np


_TOL = 1e-10


@dataclass(frozen=True)
class PathProblem:
    """Choose one continuous y coordinate at each fixed intermediate x."""

    stations: tuple[float, ...]
    obstacles: tuple[tuple[float, float, float], ...]
    workspace: tuple[float, float, float, float] = (0.0, 12.0, 0.0, 8.0)
    start: tuple[float, float] = (0.6, 4.0)
    goal: tuple[float, float] = (11.4, 4.0)
    robot_radius: float = 0.25
    safety_margin: float = 0.10

    def __post_init__(self):
        x = self._x
        xmin, xmax, ymin, ymax = self.workspace
        margin = self.robot_radius + self.safety_margin
        if self.robot_radius < 0 or self.safety_margin < 0:
            raise ValueError("robot radius and safety margin must be nonnegative")
        if ymin + margin >= ymax - margin or xmin + margin >= xmax - margin:
            raise ValueError("workspace must contain the robot with its safety margin")
        if len(x) < 3 or np.any(np.diff(x) <= 0):
            raise ValueError("intermediate x coordinates must be strictly ordered")
        if x[0] < xmin + margin or x[-1] > xmax - margin:
            raise ValueError("start and goal x must be inside the shrunken workspace")
        if any(not ymin + margin <= y <= ymax - margin for y in (self.start[1], self.goal[1])):
            raise ValueError("start and goal y must be inside the shrunken workspace")
        if any(radius < 0 for _, _, radius in self.obstacles):
            raise ValueError("obstacle radii must be nonnegative")

    @property
    def _x(self):
        return np.array((self.start[0], *self.stations, self.goal[0]))

    @property
    def bounds(self):
        _, _, ymin, ymax = self.workspace
        margin = self.robot_radius + self.safety_margin
        return np.tile((ymin + margin, ymax - margin), (len(self.stations), 1))

    def waypoints(self, y):
        y = np.asarray(y, dtype=float)
        if y.ndim == 0 or y.shape[-1] != len(self.stations):
            raise ValueError("last axis must contain one y value per station")
        shape = y.shape[:-1] + (1,)
        heights = np.concatenate((np.full(shape, self.start[1]), y,
                                  np.full(shape, self.goal[1])), axis=-1)
        return np.stack((np.broadcast_to(self._x, heights.shape), heights), axis=-1)

    def _obstacle_clearance(self, a, direction):
        obstacles = np.asarray(self.obstacles, dtype=float).reshape(-1, 3)
        relative = obstacles[:, :2] - a[..., None, :]
        projection = np.sum(relative * direction[..., None, :], axis=-1)
        t = np.clip(projection / np.sum(direction**2, axis=-1)[..., None], 0, 1)
        distance = np.linalg.norm(relative - t[..., None] * direction[..., None, :], axis=-1)
        return distance - (obstacles[:, 2] + self.robot_radius + self.safety_margin)

    def _path_data(self, y):
        path = self.waypoints(y)
        direction = np.diff(path, axis=-2)
        length = np.linalg.norm(direction, axis=-1).sum(axis=-1)
        obstacles = self._obstacle_clearance(path[..., :-1, :], direction)
        xmin, xmax, ymin, ymax = self.workspace
        margin = self.robot_radius + self.safety_margin
        walls = np.stack((path[..., 0] - xmin, xmax - path[..., 0],
                          path[..., 1] - ymin, ymax - path[..., 1]), axis=-1) - margin
        return length, obstacles, walls

    def objective(self, y):
        """Return one cost per path, with every feasible path ranked first."""
        length, obstacles, walls = self._path_data(y)
        penetration = np.maximum(0, -obstacles - _TOL).sum(axis=(-2, -1))
        penetration += np.maximum(0, -walls - _TOL).sum(axis=(-2, -1))
        ymin, ymax = self.bounds[0]
        # This exceeds the length of any path contained in the workspace.
        height = ymax - ymin + 2 * _TOL
        penalty = 1 + np.hypot(np.diff(self._x), height).sum()
        return length + penalty * (penetration > 0) + penalty * penetration

    def metrics(self, y):
        """Measure length and minimum clearance beyond the required safety margin."""
        length, obstacles, walls = self._path_data(y)
        clearance = np.minimum(obstacles.min(axis=(-2, -1), initial=np.inf),
                               walls.min(axis=(-2, -1)))
        return {"length": length, "clearance": clearance, "feasible": clearance >= -_TOL}


CASES = {
    "island": PathProblem(
        (2.4, 4.2, 6.0, 7.8, 9.6),
        ((6.0, 4.2, 1.30),),
    ),
    "slalom": PathProblem(
        (1.8, 3.2, 4.6, 6.0, 7.4, 8.8, 10.2),
        ((3.2, 2.4, 1.55), (6.0, 5.6, 1.65), (8.8, 2.6, 1.55)),
    ),
    "gates": PathProblem(
        (1.8, 3.0, 4.2, 5.25, 6.0, 6.75, 7.8, 9.0, 10.2),
        ((3.0, 1.55, 2.25), (3.0, 6.65, 1.34),
         (6.0, 1.0, 1.50), (6.0, 6.4, 2.50),
         (9.0, 1.80, 2.10), (9.0, 6.9, 1.40)),
    ),
}


def grid_plan(problem, levels=161):
    """Shortest feasible path on a layered grid. Return (heights, checked edges)."""
    if levels < 2:
        raise ValueError("use at least two y levels")
    layers = [np.array([problem.start])]
    heights = np.linspace(*problem.bounds[0], num=levels)
    layers.extend(np.column_stack((np.full(levels, x), heights)) for x in problem.stations)
    layers.append(np.array([problem.goal]))
    costs = np.zeros(1)
    predecessors = []
    checked_edges = 0
    for left, right in zip(layers, layers[1:]):
        a = left[:, None, :]
        direction = right[None, :, :] - a
        clearance = problem._obstacle_clearance(a, direction)
        valid = np.all(clearance >= -_TOL, axis=-1)
        candidates = costs[:, None] + np.linalg.norm(direction, axis=-1)
        candidates[~valid] = np.inf
        predecessors.append(np.argmin(candidates, axis=0))
        costs = candidates.min(axis=0)
        checked_edges += valid.size
    if not np.isfinite(costs[0]):
        raise ValueError("no feasible path on this grid")

    index = 0
    solution = np.empty(len(problem.stations))
    for i in range(len(solution), 0, -1):
        index = predecessors[i][index]
        solution[i - 1] = layers[i][index, 1]
    return solution, checked_edges
