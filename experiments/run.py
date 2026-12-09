"""Run the fixed-budget benchmark, component comparisons, and robot maps."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import dataclass
import gzip
from io import TextIOWrapper
from pathlib import Path
import platform
import sys
import time

import numpy as np

from gsais.baselines import de, ga, random_search
from gsais.benchmarks import benchmark
from gsais.core import Evaluator
from gsais.optimizer import Config, gsais
from gsais.robot import CASES, grid_plan


REFERENCE_CASES = ("sphere", "schwefel222", "rastrigin", "rosenbrock", "griewank")
ABLATION_CASES = ("sphere", "rastrigin", "rosenbrock")
BASELINES = {"ga": ga, "de": de, "uniform": random_search}
ABLATIONS = {
    "no_interaction": {"interaction": "none"},
    "repulsion": {"interaction": "repulsion"},
    "random_roles": {"interaction": "random_roles"},
    "no_cross_species": {"cross_species": False},
    "no_speciation": {"speciation": False},
}
DIAGNOSTIC_CASES = {
    ("benchmark", "sphere", 100), ("benchmark", "rastrigin", 100),
    ("robot", "slalom", len(CASES["slalom"].bounds)),
}
DEFAULT_BUDGET = 10_000
DEFAULT_TRIALS = 25
POPULATION = 100
GRID_LEVELS = 161
ROBOT_GRID_LEVELS = (41, GRID_LEVELS, 321)
MASTER_SEED = 291025

RUN_COLUMNS = (
    "domain", "case", "dimension", "method", "trial", "nfe", "best",
    "optimum", "wall_seconds", "cpu_seconds", "feasible", "length",
    "clearance", "edge_checks", "waypoint_y",
)
KEY_COLUMNS = RUN_COLUMNS[:5]


@dataclass(frozen=True)
class Trial:
    domain: str
    case: str
    dimension: int
    trial: int
    methods: tuple[str, ...]
    budget: int
    track_species: bool = False


def protocol(suite, repeats, budget):
    benchmark_cases = [
        (case, dimension)
        for dimension in (30, 100)
        for case in REFERENCE_CASES
    ] + [("sphere_shifted", 100)]
    if suite == "budget":
        benchmark_cases = [("sphere", 100), ("rosenbrock", 100)]
    elif suite == "ablation":
        benchmark_cases = [(case, 100) for case in ABLATION_CASES]
    tasks = []
    if suite in ("all", "benchmark", "ablation", "budget"):
        for case, dimension in benchmark_cases:
            if suite == "budget":
                methods = ("gsais", "ga", "de")
            elif suite == "ablation":
                methods = ("gsais",)
            else:
                methods = ("gsais", *BASELINES)
            if suite in ("all", "ablation") and dimension == 100 and case in ABLATION_CASES:
                methods += tuple(ABLATIONS)
            tasks.extend(Trial("benchmark", case, dimension, trial, methods, budget)
                         for trial in range(repeats))
    if suite in ("all", "robot", "robot-ablation", "robot-robustness"):
        cases = ("slalom",) if suite == "robot-ablation" else tuple(CASES)
        if suite == "robot-robustness":
            methods = ("gsais", *ABLATIONS)
        elif suite == "robot-ablation":
            methods = ("gsais", "no_interaction", "no_cross_species")
        else:
            methods = ("gsais", *BASELINES)
        for case in cases:
            problem = CASES[case]
            dimension = len(problem.bounds)
            tasks.extend(Trial("robot", case, dimension, trial, methods, budget,
                               track_species=(suite == "robot-robustness"))
                         for trial in range(repeats))
    return tasks


def checkpoints(budget):
    early = np.rint(np.geomspace(POPULATION, budget, 80)).astype(int)
    return np.unique(np.r_[1, early, budget])


def _solve(task):
    if task.domain == "robot":
        problem = CASES[task.case]
        optimum = ""
    else:
        problem = benchmark(task.case, task.dimension)
        optimum = problem.optimum_value

    # Use stable seed identifiers even when running only one suite.
    case_id = (*REFERENCE_CASES, "sphere_shifted", *CASES).index(task.case)
    seed_components = (MASTER_SEED, case_id, task.dimension, task.trial)
    initial_rng = np.random.default_rng(np.random.SeedSequence((*seed_components, 0)))
    initial = initial_rng.random((POPULATION, task.dimension))
    records, traces, diagnostics = [], [], []
    evaluation_counts = checkpoints(task.budget)

    for method in task.methods:
        key = (task.domain, task.case, task.dimension, method, task.trial)
        stream = tuple(BASELINES).index(method) + 2 if method in BASELINES else 1
        rng = np.random.default_rng(np.random.SeedSequence((*seed_components, stream)))
        evaluator = Evaluator(problem.objective, problem.bounds, task.budget)
        callback = None
        if (task.track_species or key[:3] in DIAGNOSTIC_CASES) and method in ("gsais", "no_interaction"):
            def callback(state):
                diagnostics.append((*key, state.evaluations, state.n_clusters,
                                    state.n_noise, state.median_distance))

        wall_start, cpu_start = time.perf_counter(), time.process_time()
        if method in BASELINES:
            BASELINES[method](evaluator, rng, POPULATION, initial=initial)
        else:
            config = Config(population=POPULATION, **ABLATIONS.get(method, {}))
            gsais(evaluator, rng, config, initial=initial, callback=callback)
        wall_seconds = time.perf_counter() - wall_start
        cpu_seconds = time.process_time() - cpu_start

        if evaluator.evaluations != task.budget:
            raise RuntimeError(f"{key} used {evaluator.evaluations} of {task.budget} FEs")
        metrics = _robot_metrics(problem, evaluator.best_x) if task.domain == "robot" else ("",) * 4
        records.append((*key, evaluator.evaluations, evaluator.best_value, optimum,
                        wall_seconds, cpu_seconds, *metrics[:3], "", metrics[3]))
        traces.extend((*key, int(nfe), float(evaluator.trace[nfe - 1]))
                      for nfe in evaluation_counts)
    return records, traces, diagnostics


def _robot_metrics(problem, heights):
    metrics = problem.metrics(heights)
    return (
        int(metrics["feasible"]), float(metrics["length"]), float(metrics["clearance"]),
        " ".join(str(value) for value in heights),
    )


def _graph_results(levels=GRID_LEVELS):
    for case, problem in CASES.items():
        wall_start, cpu_start = time.perf_counter(), time.process_time()
        heights, checks = grid_plan(problem, levels=levels)
        wall_seconds = time.perf_counter() - wall_start
        cpu_seconds = time.process_time() - cpu_start
        feasible, length, clearance, coords = _robot_metrics(problem, heights)
        if not feasible:
            raise RuntimeError(f"grid plan on {case} is infeasible")
        yield ("robot", case, len(problem.bounds), "grid", 0, 0, length, "",
               wall_seconds, cpu_seconds, feasible, length, clearance, checks, coords)


def _write_csv(path, columns, rows):
    if path.suffix == ".gz":
        with path.open("wb") as buffer, gzip.GzipFile(
            filename="", fileobj=buffer, mode="wb", mtime=0
        ) as compressed, TextIOWrapper(compressed, encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(columns)
            writer.writerows(rows)
    else:
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(columns)
            writer.writerows(rows)


def run(args):
    tasks = protocol(args.suite, args.repeats, args.budget)
    records, traces, diagnostics = [], [], []

    if args.jobs == 1:
        batches = map(_solve, tasks)
        pool = None
    else:
        pool = ProcessPoolExecutor(max_workers=args.jobs)
        batches = pool.map(_solve, tasks, chunksize=1)

    try:
        for index, (items, paths, states) in enumerate(batches, start=1):
            records.extend(items)
            traces.extend(paths)
            diagnostics.extend(states)
            if index % 20 == 0 or index == len(tasks):
                print(f"{index}/{len(tasks)} trial blocks complete", flush=True)
    finally:
        if pool is not None:
            pool.shutdown(cancel_futures=True)

    if args.suite in ("all", "robot"):
        records.extend(_graph_results())
    args.output.mkdir(parents=True, exist_ok=True)
    _write_csv(args.output / "runs.csv", RUN_COLUMNS, records)
    _write_csv(args.output / "traces.csv.gz", (*KEY_COLUMNS, "nfe", "best"), traces)
    _write_csv(args.output / "species.csv.gz",
               (*KEY_COLUMNS, "nfe", "clusters", "noise", "median_distance"), diagnostics)
    grid_levels = GRID_LEVELS
    if args.suite == "robot-robustness":
        grid_levels = " ".join(map(str, ROBOT_GRID_LEVELS))
        _write_csv(args.output / "grid-refinement.csv", ("levels", *RUN_COLUMNS),
                   ((levels, *row) for levels in ROBOT_GRID_LEVELS for row in _graph_results(levels)))
    _write_csv(args.output / "protocol.csv", ("field", "value"), (
        ("suite", args.suite), ("repeats", args.repeats), ("budget", args.budget),
        ("population", POPULATION), ("grid_levels", grid_levels), ("master_seed", MASTER_SEED),
        ("jobs", args.jobs), ("python", platform.python_version()),
        ("numpy", np.__version__), ("machine", platform.machine()), ("system", platform.system()),
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("all", "benchmark", "ablation", "robot",
                                          "budget", "robot-ablation", "robot-robustness"), default="all")
    parser.add_argument("--budget", type=int, default=DEFAULT_BUDGET)
    parser.add_argument("--repeats", type=int, default=DEFAULT_TRIALS)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    if args.budget < POPULATION or min(args.repeats, args.jobs) < 1:
        parser.error(f"budget must be at least {POPULATION}; repeats and jobs must be positive")
    if args.suite != "all" and args.output == Path("results"):
        parser.error("set --output to a separate directory for a partial suite")
    run(args)


if __name__ == "__main__":
    sys.exit(main())
