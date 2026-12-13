"""Fixed-budget path planning, including a common blockage before motion."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import platform
from time import perf_counter

import numpy as np

from experiments.run import _write_csv
from gsais.baselines import ga
from gsais.core import Evaluator
from gsais.reference import ReferenceConfig, _labels, reference
from gsais.robot import grid_plan
from gsais.scenarios import HOLDOUT_COUNT, MAP_SEED, NAMED, blocked_island, holdout_map, signatures


MASTER_SEED = 20261213
POPULATION = 100
STATIC_BUDGET = 5_000
POST_BUDGET = 3_000
GRID_LEVELS = 161
METHODS = ("ga", "reference", "modified")
TITLES = {"island": "Остров · перекрытие", "gates": "Ворота", "corridors": "Три коридора",
          "gap50": "Узкие ворота · 0,50 м", "slalom": "Слалом"}


@dataclass(frozen=True)
class Trial:
    name: str
    repeat: int
    budget: int
    post_budget: int


def problem_for(name):
    if name.startswith("random-"):
        return holdout_map(int(name.split("-")[1]))
    return NAMED[name]


def stream(trial, phase, channel):
    map_index = (1000 + int(trial.name.split("-")[1]) if trial.name.startswith("random-")
                 else tuple(NAMED).index(trial.name))
    key = MASTER_SEED, map_index, trial.repeat, int(phase != "static"), channel
    return np.random.default_rng(np.random.SeedSequence(key))


def _archive(points, costs, bounds):
    """Reuse the 100 best distinct old candidates; the second phase re-scores all."""
    _, distinct = np.unique(points, axis=0, return_index=True)
    order = distinct[costs[distinct].argsort(kind="stable")][:POPULATION]
    if len(order) != POPULATION:
        raise ValueError("the initial sample must provide 100 distinct candidates")
    return np.clip((points[order] - bounds[:, 0]) / np.ptp(bounds, axis=1), 0, 1)


def _frame(nfe, population, labels, points, costs, penalty, problem):
    best_idx = int(costs[:nfe].argmin())
    feasible = costs[best_idx] < penalty
    decoded = (1 - population) * problem.bounds[:, 0] + population * problem.bounds[:, 1]
    return {
        "nfe": int(nfe), "points": decoded.round(8).tolist(), "labels": labels.tolist(),
        "feasible": int(np.count_nonzero(problem.metrics(decoded)["feasible"])),
        "best": points[best_idx].round(10).tolist() if feasible else None,
        "value": round(float(costs[best_idx]), 9) if feasible else None,
        "diversity": round(float(np.sqrt(np.var(population, axis=0).mean())), 6),
    }


def _phase(trial, name, method, problem, initial, record=False, archive_fn=_archive):
    budget = trial.budget if name == "static" else trial.post_budget
    channel = 2 if method == "ga" else 1
    rng = stream(trial, name, channel)
    observed = np.empty((budget, len(problem.stations)))
    values = np.empty(budget)
    # Strictly below the discontinuity in PathProblem.objective iff feasible.
    penalty = 1 + np.hypot(np.diff(problem._x), np.ptp(problem.bounds[0])).sum()
    position = 0
    first_ms = None

    def objective(x):
        nonlocal position, first_ms
        scores = problem.objective(x)
        if first_ms is None and np.any(scores < penalty):
            first_ms = (perf_counter() - started) * 1000
        observed[position:position + len(x)] = x
        values[position:position + len(x)] = scores
        position += len(scores)
        return scores

    ev = Evaluator(objective, problem.bounds, budget)
    config = ReferenceConfig(fix_mutation=method == "modified")
    frames = []
    last = None

    def snapshot(nfe, population, labels):
        nonlocal last
        if not frames:
            first_labels = (np.zeros(POPULATION, dtype=int) if method == "ga"
                            else _labels(ev.decode(initial), config))
            frames.append(_frame(POPULATION, initial, first_labels, observed, values, penalty, problem))
        last = population.copy(), labels.copy()
        if nfe - frames[-1]["nfe"] >= budget / 50:
            frames.append(_frame(nfe, *last, observed, values, penalty, problem))

    options = {"initial": initial}
    if record:
        options["callback"] = snapshot
    started = perf_counter()
    if method == "ga":
        ga(ev, rng, POPULATION, **options)
    else:
        reference(ev, rng, config, **options)
    elapsed = (perf_counter() - started) * 1000
    if position != budget or ev.evaluations != budget or ev.best_value != values.min():
        raise ValueError("evaluation accounting failed")
    if record:
        # A partial last generation has no subsequent population. Keep the last
        # complete snapshot while advancing the incumbent to the exact FE cap.
        frames.append(_frame(budget, *last, observed, values, penalty, problem))

    metrics = problem.metrics(ev.best_x)
    valid = np.flatnonzero(values < penalty)
    if bool(metrics["feasible"]) != bool(len(valid)):
        raise ValueError("penalty and exact geometry disagree")
    routes, signature = 0, ""
    if len(valid):
        codes = signatures(problem, observed[valid])
        routes = len(np.unique(codes, axis=0))
        signature = "".join("↑" if flag else "↓" for flag in signatures(problem, ev.best_x))
    row = {
        "map": trial.name, "phase": name, "trial": trial.repeat, "method": method,
        "budget": budget, "best": ev.best_value, "feasible": int(metrics["feasible"]),
        "length": float(metrics["length"]), "clearance": float(metrics["clearance"]),
        "first_fe": int(valid[0] + 1) if len(valid) else "",
        "first_ms": first_ms if first_ms is not None else "", "elapsed_ms": elapsed,
        "signatures": routes, "best_signature": signature, "incumbent_blocked": "",
        "initial_best": values[:POPULATION].min(), "waypoint_y": " ".join(map(str, ev.best_x)),
    }
    memory = None
    if trial.name == "island" and name == "static":
        memory = archive_fn(observed, values, problem.bounds)
    return row, memory, frames


def solve(trial, record=False):
    original = problem_for(trial.name)
    shape = POPULATION, len(original.stations)
    initial = stream(trial, "static", 0).random(shape)
    rows, playback = [], {}
    for method in (("ga", "reference") if record else METHODS):
        base, memory, frames = _phase(trial, "static", method, original, initial, record)
        rows.append(base)
        playback[method, "static"] = frames
        if trial.name == "island":
            changed = blocked_island()
            old_point = np.fromstring(base["waypoint_y"], sep=" ")
            disrupted = int(base["feasible"] and not changed.metrics(old_point)["feasible"])
            for name in (("warm",) if record else ("warm", "restart")):
                start = memory if name == "warm" else stream(trial, name, 0).random(shape)
                row, _, frames = _phase(trial, name, method, changed, start, record)
                row["incumbent_blocked"] = disrupted
                rows.append(row)
                playback[method, name] = frames
    return rows, playback


def demo_runs():
    """Deterministic replays for the first two registered starts on five maps."""
    runs = []
    for name, title in TITLES.items():
        problem = NAMED[name]
        for repeat in range(2):
            trial = Trial(name, repeat, STATIC_BUDGET, POST_BUDGET)
            _, traces = solve(trial, record=True)
            phases = []
            for phase in (("static", "warm") if name == "island" else ("static",)):
                current = problem if phase == "static" else blocked_island()
                phases.append({
                    "budget": STATIC_BUDGET if phase == "static" else POST_BUDGET,
                    "obstacles": [list(disk) for disk in current.obstacles],
                    "ga": traces["ga", phase], "gsais": traces["reference", phase],
                })
            runs.append({
                "kind": "robot", "id": name, "title": title, "seed": repeat,
                "bounds": list(problem.workspace), "start": list(problem.start),
                "goal": list(problem.goal), "xs": list(problem.stations),
                "obstacles": phases[0]["obstacles"], "robotRadius": problem.robot_radius,
                "margin": problem.safety_margin, "phases": phases,
            })
    return runs


def _grid_rows(names):
    for name in names:
        for phase in (("static", "closed") if name == "island" else ("static",)):
            problem = problem_for(name) if phase == "static" else blocked_island()
            started = perf_counter()
            heights, checks = grid_plan(problem, levels=GRID_LEVELS)
            elapsed = (perf_counter() - started) * 1000
            metrics = problem.metrics(heights)
            if not metrics["feasible"]:
                raise RuntimeError(f"invalid grid path on {name}")
            yield (name, phase, GRID_LEVELS, float(metrics["length"]), float(metrics["clearance"]),
                   checks, elapsed, " ".join(map(str, heights)))


def _checkpoint(task):
    directory, trial = task
    path = directory / f"{trial.name}-{trial.repeat}.csv"
    if not path.exists():
        rows, _ = solve(trial)
        pending = path.with_suffix(".partial")
        _write_csv(pending, rows[0], (row.values() for row in rows))
        pending.replace(path)
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("all", "named", "holdout"), default="all")
    parser.add_argument("--output", type=Path, default=Path("results/planning"))
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--holdout-repeats", type=int, default=3)
    parser.add_argument("--budget", type=int, default=STATIC_BUDGET)
    parser.add_argument("--post-budget", type=int, default=POST_BUDGET)
    args = parser.parse_args()
    if min(args.budget, args.post_budget) <= POPULATION + 10:
        parser.error("budgets must exceed 110")
    if min(args.jobs, args.repeats, args.holdout_repeats) < 1:
        parser.error("workers and repetition counts must be positive")
    if args.output == Path("results/planning") and (
        args.suite != "all" or args.repeats != 30 or args.holdout_repeats != 3
        or args.budget != STATIC_BUDGET or args.post_budget != POST_BUDGET
    ):
        parser.error("use a separate --output for a partial or non-default protocol")

    repeats = {}
    if args.suite != "holdout":
        repeats.update(dict.fromkeys(NAMED, args.repeats))
    if args.suite != "named":
        repeats.update({f"random-{i:02}": args.holdout_repeats for i in range(HOLDOUT_COUNT)})
    tasks = [Trial(name, trial, args.budget, args.post_budget)
             for name, count in repeats.items() for trial in range(count)]
    args.output.mkdir(parents=True, exist_ok=True)
    # Isolate checkpoints by algorithm and budget to make interrupted runs resumable.
    digest = sha256(f"{args.budget}/{args.post_budget}/{np.__version__}".encode())
    for module in (solve, reference, ga, Evaluator, grid_plan, holdout_map):
        digest.update(Path(module.__code__.co_filename if module != Evaluator
                           else module.__init__.__code__.co_filename).read_bytes())
    directory = args.output / (".checkpoints-" + digest.hexdigest()[:12])
    directory.mkdir(exist_ok=True)
    indexed = [(directory, trial) for trial in tasks]
    rows = []
    pool = ProcessPoolExecutor(max_workers=args.jobs) if args.jobs > 1 else None
    try:
        batches = pool.map(_checkpoint, indexed) if pool else map(_checkpoint, indexed)
        for i, batch in enumerate(batches, 1):
            rows.extend(batch)
            if i % 10 == 0 or i == len(tasks):
                print(f"{i}/{len(tasks)} matched planning blocks completed", flush=True)
    finally:
        if pool:
            pool.shutdown(cancel_futures=True)
    grids = list(_grid_rows(repeats))
    lengths = {(r[0], r[1]): r[3] for r in grids}
    for r in rows:
        stage = "static" if r["phase"] == "static" else "closed"
        length = lengths[r["map"], stage]
        r["gap_percent"] = 100 * (float(r["length"]) / length - 1) if r["feasible"] == "1" else ""
    _write_csv(args.output / "runs.csv", rows[0], (r.values() for r in rows))
    _write_csv(args.output / "grid.csv", (
        "map", "phase", "levels", "length", "clearance", "edge_checks", "elapsed_ms", "waypoint_y"
    ), grids)
    _write_csv(args.output / "protocol.csv", ("field", "value"), (
        ("suite", args.suite), ("seed", MASTER_SEED), ("map_seed", MAP_SEED), ("named_repeats", args.repeats),
        ("holdout_repeats", args.holdout_repeats), ("holdout_maps", HOLDOUT_COUNT),
        ("budget", args.budget), ("post_budget", args.post_budget), ("population", POPULATION),
        ("grid_levels", GRID_LEVELS), ("jobs", args.jobs), ("python", platform.python_version()),
        ("numpy", np.__version__), ("system", platform.system()), ("machine", platform.machine()),
    ))
    for task in tasks:
        (directory / f"{task.name}-{task.repeat}.csv").unlink()
    if not any(directory.iterdir()):
        directory.rmdir()


if __name__ == "__main__":
    main()
