"""Fixed-budget study of the Python port and the mutation-counter correction."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import dataclass
from itertools import product
from pathlib import Path
import platform
import time

import numpy as np

from experiments.extended import EXTENDED_CASES, RADIUS_CASES, REPEATS, SEED
from experiments.report import holm, sign_test
from experiments.run import MASTER_SEED, POPULATION, REFERENCE_CASES, _write_csv, checkpoints
from gsais import baselines
from gsais.benchmarks import benchmark
from gsais.core import Evaluator
from gsais.reference import ReferenceConfig, reference

CASES = ("sphere", "sum_squares", "schwefel222", "rastrigin", "rosenbrock", "ackley")
FOCUS = ("sphere", "rastrigin", "rosenbrock")
BASELINES = {"ga": baselines.ga, "de": baselines.de, "jde": baselines.jde,
             "uniform": baselines.random_search}
VARIANTS = {
    "reference": {}, "modified": {"fix_mutation": True},
    "single": {"speciation": False}, "no_interaction": {"interaction": False},
    "no_exchange": {"cross_species": False}, "no_local": {"local_probes": 0},
    "random_roles": {"random_roles": True}, "blx": {"blx_only": True},
    "gaussian": {"gaussian_only": True},
}
SENSITIVITY = {
    f"{key}_{value:.2f}": {"radius_ratio" if key == "radius" else key: value}
    for key, levels in (("radius", (0.35, 0.75, 0.9)), ("alpha", (0.05, 0.75)),
                        ("gamma", (0.05, 0.75))) for value in levels
}
MAIN = ("reference", "modified", *BASELINES)
KEY = ("suite", "case", "dimension", "budget", "method", "trial")
ROWS = (*KEY, "best", "seconds", "initial_best", "diversity", "multi_share")
DYNAMICS = (*KEY, "nfe", "best", "diversity", "groups")


@dataclass(frozen=True)
class Block:
    suite: str
    case: str
    dimension: int
    budget: int
    trial: int
    methods: tuple[str, ...]


def design(limit=None):
    # The initial 12 blocks overlap the archived MATLAB study by construction.
    for suite, cases, dimensions, budgets, repeats, methods in (
        ("main", CASES, (30, 100), (10000,), 30, MAIN),
        ("scale", FOCUS, (10, 50), (10000,), 30, MAIN[:-1]),
        ("budget", FOCUS, (100,), (5000, 25000, 50000), 12, MAIN[:-1]),
        ("ablation", FOCUS, (100,), (10000,), 30, tuple(VARIANTS)[2:]),
        ("sensitivity", ("sphere", "rastrigin"), (100,), (10000,), 12, tuple(SENSITIVITY)),
    ):
        for case, dim, budget, trial in product(
            cases, dimensions, budgets, range(min(repeats, limit or repeats))
        ):
            yield Block(suite, case, dim, budget, trial, methods)


def start(case, dimension, trial):
    if case in REFERENCE_CASES:
        seed = (MASTER_SEED, REFERENCE_CASES.index(case), dimension, trial)
    else:
        ordering = tuple(dict.fromkeys(name for name, _ in (*RADIUS_CASES, *EXTENDED_CASES)))
        seed = (SEED, tuple(REPEATS).index("adaptive"), ordering.index(case), dimension, trial)
    points = np.random.default_rng((*seed, 0)).random((POPULATION, dimension))
    return seed, points


def solve(block):
    case, dim, budget = block.case, block.dimension, block.budget
    problem = benchmark(case, dim)
    seed, initial = start(case, dim, block.trial)
    keep_trace = block.suite == "main" and case in FOCUS
    rows, traces = [], []
    for method in block.methods:
        ev = Evaluator(problem.objective, problem.bounds, budget)
        stream = tuple(BASELINES).index(method) + 2 if method in BASELINES else 1
        rng = np.random.default_rng((*seed, stream))
        states = []

        def observe(nfe, points, labels):
            diversity = float(np.sqrt(np.var(points, axis=0).mean()))
            states.append((nfe, diversity, int(np.max(labels)) + 1))

        started = time.perf_counter()
        if method in BASELINES:
            options = {"callback": observe} if method == "ga" else {}
            BASELINES[method](ev, rng, POPULATION, initial=initial, **options)
        else:
            settings = VARIANTS[method] if method in VARIANTS else SENSITIVITY[method]
            reference(ev, rng, ReferenceConfig(**settings), initial=initial, callback=observe)
        elapsed = time.perf_counter() - started
        if ev.evaluations != budget or np.any(np.diff(ev.trace) > 0):
            raise ValueError(f"budget or trace error for {block} {method}")
        key = (block.suite, case, dim, budget, method, block.trial)
        spread = multi = ""
        if states:
            stamps, spreads, groups = np.array(states).T
            durations = np.diff(np.r_[stamps, budget])
            if np.any(durations <= 0):
                raise ValueError("generation starts must be increasing")
            spread = np.average(spreads, weights=durations)
            multi = np.average(groups >= 2, weights=durations)
        rows.append((*key, ev.best_value, elapsed, ev.trace[POPULATION-1], spread, multi))
        if keep_trace:
            for nfe in checkpoints(budget):
                state = ("", "")
                if states and nfe >= states[0][0]:
                    state = states[np.searchsorted(stamps, nfe, side="right") - 1][1:]
                traces.append((*key, int(nfe), ev.trace[nfe-1], *state))
    return rows, traces


def control_rows(rows):
    for suite, case_names, methods, repeats in (
        ("ablation", FOCUS, ("reference", "modified"), 30),
        ("sensitivity", ("sphere", "rastrigin"), ("reference",), 12),
    ):
        for row in rows:
            if (row[0] == "main" and row[1] in case_names and row[2] == 100
                    and row[4] in methods and row[5] < repeats):
                yield (suite, *row[1:])


def summarize(rows, output):
    groups = defaultdict(dict)
    for row in rows:
        key, trial = row[:5], row[5]
        if trial in groups[key]:
            raise ValueError(f"duplicate study record {key}, {trial}")
        groups[key][trial] = row
    summaries, tests = [], []
    for key, records in groups.items():
        suite, case, dim, budget, method = key
        scores = [r[6] for r in records.values()]
        diagnostics = [np.median([r[j] for r in records.values()]) if next(iter(records.values()))[j] != ""
                       else "" for j in (9, 10)]
        summaries.append((*key, len(records), *np.quantile(scores, [.25, .5, .75]),
                          np.mean(scores), np.std(scores, ddof=1) if len(scores) > 1 else "",
                          np.median([r[7] for r in records.values()]), *diagnostics))
        if method == "reference":
            continue
        control = groups[suite, case, dim, budget, "reference"]
        if control.keys() != records.keys() or any(control[i][8] != v[8] for i, v in records.items()):
            raise ValueError(f"unmatched design: {key}")
        delta = np.array([control[i][6] - v[6] for i, v in records.items()])
        w, l, t, p = sign_test(delta)
        tests.append([suite, case, dim, budget, "reference", method, w, l, t, np.median(delta), p])
    for family in dict.fromkeys(r[0] for r in tests):
        subset = [r for r in tests if r[0] == family]
        for row, p in zip(subset, holm([r[-1] for r in subset])):
            row.append(p)
    _write_csv(output / "summary.csv", (*KEY[:5], "trials", "q1", "median", "q3", "mean", "sd",
                                         "median_seconds", "diversity", "multi_share"), summaries)
    _write_csv(output / "comparisons.csv", (*KEY[:4], "first", "second", "wins", "losses",
                                              "ties", "median_difference", "p_exact", "p_holm"), tests)
    return groups


def parity(groups, output):
    by_case = defaultdict(list)
    with (Path(__file__).resolve().parents[1] / "results/author-paired.csv").open() as stream:
        for record in csv.DictReader(stream):
            name, d, trial = record["case"], int(record["dimension"]), int(record["trial"])
            key = ("main", name, d, int(record["budget"]))
            if trial not in groups[(*key, "reference")]:
                continue
            row = groups[(*key, "reference")][trial]
            if not np.isclose(row[8], float(record["initial_best"]), rtol=2e-13, atol=1e-12):
                raise ValueError("MATLAB and Python initial values disagree")
            if not np.isclose(groups[(*key, "ga")][trial][6], float(record["ga"]),
                              rtol=2e-12, atol=1e-12):
                raise ValueError("GA replay changed")
            by_case[name, d].append([float(record["matlab"]), row[6],
                                     float(record["ga"]), float(record["python"])])
    rows = []
    for (name, d), data in by_case.items():
        values = np.asarray(data)
        rows.append([name, d, len(data), *np.median(values, axis=0),
                     *sign_test(values[:, 1] - values[:, 0])])
    for row, p in zip(rows, holm([r[-1] for r in rows])):
        row.append(p)
    _write_csv(output / "parity.csv", ("case", "dimension", "trials", "octave_median",
               "reference_median", "ga_median", "legacy_median", "reference_wins", "octave_wins",
               "ties", "p_exact", "p_holm"), rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--limit", type=int, help="cap repetitions per condition for a smoke run")
    parser.add_argument("--output", type=Path, default=Path("results/reference"))
    args = parser.parse_args()
    if args.jobs < 1 or (args.limit is not None and (args.limit < 1 or args.output == Path("results/reference"))):
        parser.error("use positive jobs and a separate output directory for pilot runs")
    tasks = list(design(args.limit))
    runs, traces = [], []
    with ProcessPoolExecutor(max_workers=args.jobs) as executor:
        for i, (records, series) in enumerate(executor.map(solve, tasks), 1):
            runs.extend(records)
            traces.extend(series)
            if i % 30 == 0 or i == len(tasks):
                print(f"{i}/{len(tasks)} blocks, {len(runs)} optimizations, {records[0][0]}", flush=True)
    output = args.output
    output.mkdir(exist_ok=True, parents=True)
    runs.extend(list(control_rows(runs)))
    groups = summarize(runs, output)
    parity(groups, output)
    _write_csv(output / "runs.csv", ROWS, runs)
    _write_csv(output / "dynamics.csv.gz", DYNAMICS, traces)
    _write_csv(output / "protocol.csv", ("field", "value"), (
        ("python", platform.python_version()), ("numpy", np.__version__), ("system", platform.system()),
        ("machine", platform.machine()), ("jobs", args.jobs), ("population", POPULATION),
        ("main_seed", MASTER_SEED), ("extended_seed", SEED), ("limit", args.limit or "full"),
    ))


if __name__ == "__main__":
    main()
