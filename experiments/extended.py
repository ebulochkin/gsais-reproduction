"""Run independent checks of GSAIS radius, score offsets and adaptive DE."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from itertools import product
from pathlib import Path
import platform

import numpy as np

from experiments.report import holm, sign_test
from experiments.run import POPULATION, _write_csv, checkpoints
from gsais import baselines
from gsais.benchmarks import benchmark
from gsais.core import Evaluator
from gsais.optimizer import Config, _distances, gsais
from gsais.robot import CASES

SEED = 701045
RATIOS = (0.55, 0.75, 0.9, 1.05)
EXTENDED_CASES = (
    ("sphere", 100), ("rosenbrock", 100), ("sum_squares", 30), ("sum_squares", 100),
    ("schwefel12", 30), ("schwefel12", 100), ("ackley", 30), ("ackley", 100),
)
RADIUS_CASES = tuple(product(("sphere", "rastrigin"), (30, 100)))
REPEATS = {"radius": 20, "offset": 25, "adaptive": 25}
METHOD_IDS = {"gsais": 1, "ga": 2, "de": 3, "jde": 4}
METADATA = ("case", "dimension", "method", "parameter", "trial")
METRICS = (
    "initial_best", "best", "nfe", "generations", "initial_clusters", "initial_noise",
    "mean_noise_share", "multi_cluster_fe_share", "mixed_role_fe_share",
    "feasible", "length", "clearance", "waypoint_y",
)


@dataclass(frozen=True)
class Task:
    suite: str
    case: str
    dimension: int
    trial: int
    budget: int


def protocol(suite, repeats, budget):
    cases = {
        "radius": RADIUS_CASES,
        "adaptive": EXTENDED_CASES,
        "offset": (("slalom", len(CASES["slalom"].bounds)),),
    }[suite]
    return [Task(suite, name, dimension, trial, budget) for name, dimension in cases
            for trial in range(repeats)]


def variants(suite):
    if suite == "radius":
        return tuple(product(("roles", "none"), RATIOS))
    if suite == "offset":
        return tuple(product(("gsais", "ga"), (0.0, 10.0, 100.0)))
    return tuple((method, 0.0) for method in METHOD_IDS)


def _diagnostics(states, budget, roles_enabled):
    if not states:
        return ("",) * 6
    starts, clusters, noise, mixed = np.asarray(states).T
    spans = np.diff(np.r_[starts, budget])
    if starts[0] != POPULATION or np.any(spans <= 0):
        raise ValueError("invalid generation boundaries")
    return (len(states), int(clusters[0]), int(noise[0]),
            np.average(noise / POPULATION, weights=spans),
            np.average(clusters >= 2, weights=spans),
            np.average(mixed, weights=spans) if roles_enabled else "")


def solve(task):
    problem = (CASES[task.case] if task.suite == "offset"
               else benchmark(task.case, task.dimension))
    suites = tuple(REPEATS)
    cases = (*dict.fromkeys(name for name, _ in (*RADIUS_CASES, *EXTENDED_CASES)), "slalom")
    seed = (SEED, suites.index(task.suite), cases.index(task.case), task.dimension, task.trial)
    initial = np.random.default_rng(np.random.SeedSequence((*seed, 0))).random(
        (POPULATION, task.dimension)
    )
    run_rows, trace_rows = [], []
    for method, parameter in variants(task.suite):
        matcher = "gsais" if task.suite == "radius" else method
        rng = np.random.default_rng(np.random.SeedSequence((*seed, METHOD_IDS[matcher])))
        offset = parameter if task.suite == "offset" else 0.0
        objective = (lambda x: problem.objective(x) + offset) if offset else problem.objective
        evaluator = Evaluator(objective, problem.bounds, task.budget)
        states = []

        def observe(state):
            mixed = bool(state.predators.any() and (~state.predators).any())
            states.append((state.evaluations, state.n_clusters, state.n_noise, mixed))

        if matcher == "gsais":
            config = (Config(radius_ratio=parameter, interaction=method)
                      if task.suite == "radius" else Config())
            gsais(evaluator, rng, config, initial=initial,
                  callback=observe if task.suite == "radius" else None)
        else:
            getattr(baselines, method)(evaluator, rng, POPULATION, initial=initial)
        if evaluator.evaluations != task.budget:
            raise RuntimeError(f"incorrect objective-count for {task} and {method}")
        initial_best = evaluator.trace[POPULATION - 1] - offset
        best = evaluator.best_value - offset
        metric = ("",) * 4
        if task.suite == "offset":
            # Measure the returned path in the unchanged objective, outside the search.
            best = float(problem.objective(evaluator.best_x[None])[0])
            details = problem.metrics(evaluator.best_x)
            metric = (int(details["feasible"]), details["length"], details["clearance"],
                      " ".join(map(str, evaluator.best_x)))
        key = (task.case, task.dimension, method, parameter, task.trial)
        run_rows.append((*key, initial_best, best, evaluator.evaluations,
                         *_diagnostics(states, task.budget, method == "roles"), *metric))
        if task.suite == "adaptive":
            trace_rows.extend((*key, int(fe), evaluator.trace[fe - 1])
                              for fe in checkpoints(task.budget))
    return run_rows, trace_rows


def measure_initial_geometry():
    rows = []
    n = POPULATION
    first, second = np.triu_indices(n, 1)
    for dimension, trial in product((2, 7, 30, 100, 300), range(50)):
        rng = np.random.default_rng(np.random.SeedSequence((SEED, 7, dimension, trial)))
        distances = _distances(rng.random((n, dimension)))
        pairs = distances[first, second]
        median = np.median(pairs)
        for radius in RATIOS:
            near = distances <= radius * median
            rows.append((dimension, trial, radius, median, np.std(pairs) / np.mean(pairs),
                         near[first, second].mean(), np.mean(near.sum(axis=1) == 1)))
    return rows


def summarize(rows, suite, output):
    groups = defaultdict(list)
    for row in rows:
        groups[row[:4]].append(row)
    summaries, tests = [], []
    summary_fields = ("case", "dimension", "method", "parameter", "repeats", "q1", "median",
                      "q3", "mean_noise_median", "multi_cluster_fe_median", "mixed_role_fe_median",
                      "valid_paths", "median_feasible_length")
    test_fields = ("case", "dimension", "method", "parameter", "comparison",
                   "comparison_parameter", "wins", "losses", "ties", "median_difference",
                   "p_exact", "p_holm")
    for key, group in groups.items():
        name, dimension, method, parameter = key
        best = np.asarray([row[6] for row in group])
        diagnostics = [np.median([row[index] for row in group]) if group[0][index] != "" else ""
                       for index in (11, 12, 13)]
        lengths = [row[15] for row in group if row[14] == 1]
        feasible = len(lengths) if suite == "offset" else ""
        summaries.append((*key, len(group), *np.quantile(best, [0.25, 0.5, 0.75]),
                          *diagnostics, feasible, np.median(lengths) if lengths else ""))
        references = []
        if suite == "radius" and method == "roles":
            references.append(("none", parameter))  # effect of roles at the same radius
            if parameter != RATIOS[0]:
                references.append(("roles", RATIOS[0]))
        if suite == "adaptive":
            references = {"gsais": (("ga", 0.0), ("de", 0.0), ("jde", 0.0)),
                          "jde": (("de", 0.0),)}.get(method, ())
        if suite == "offset" and parameter:
            references.append((method, 0.0))
        for alternative, reference_value in references:
            other = groups[name, dimension, alternative, reference_value]
            reference_by_trial = {row[4]: row[6] for row in other}
            difference = best - np.asarray([reference_by_trial[row[4]] for row in group])
            wins, losses, ties, p = sign_test(difference)
            tests.append((*key, alternative, reference_value, wins, losses, ties,
                          np.median(difference), p))
    _write_csv(output / "summary.csv", summary_fields, summaries)
    _write_csv(output / "comparisons.csv", test_fields,
               [(*r, adjusted) for r, adjusted in zip(tests, holm([r[-1] for r in tests]))])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=REPEATS)
    parser.add_argument("--repeats", type=int)
    parser.add_argument("--budget", type=int, default=10_000)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    repeats = REPEATS[args.suite] if args.repeats is None else args.repeats
    output = args.output or Path("results/extended") / args.suite
    if args.budget <= POPULATION or min(args.jobs, repeats) < 1:
        parser.error(f"budget must exceed {POPULATION}; repeats and jobs must be positive")

    tasks = protocol(args.suite, repeats, args.budget)
    rows, traces = [], []
    pool = ProcessPoolExecutor(max_workers=args.jobs) if args.jobs > 1 else None
    try:
        batches = pool.map(solve, tasks) if pool else map(solve, tasks)
        for index, (records, series) in enumerate(batches, 1):
            rows.extend(records)
            traces.extend(series)
            if index % 20 == 0 or index == len(tasks):
                print(f"{index}/{len(tasks)} trial blocks complete ({args.suite})", flush=True)
    finally:
        if pool:
            pool.shutdown(cancel_futures=True)

    output.mkdir(parents=True, exist_ok=True)
    _write_csv(output / "runs.csv", (*METADATA, *METRICS), rows)
    _write_csv(output / "protocol.csv", ("field", "value"), (
        ("suite", args.suite), ("repeats", repeats), ("budget", args.budget),
        ("population", POPULATION), ("master_seed", SEED), ("jobs", args.jobs),
        ("python", platform.python_version()), ("numpy", np.__version__),
        ("system", platform.system()), ("machine", platform.machine()),
    ))
    if traces:
        _write_csv(output / "traces.csv.gz", (*METADATA, "fe", "best"), traces)
    if args.suite == "radius":
        _write_csv(output / "initial-geometry.csv",
                   ("dimension", "trial", "radius_ratio", "median_distance",
                    "distance_relative_sd", "nearby_pair_share", "isolated_share"),
                   measure_initial_geometry())
    summarize(rows, args.suite, output)


if __name__ == "__main__":
    main()
