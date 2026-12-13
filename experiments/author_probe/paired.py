"""Match the release's MATLAB loop to the archived 10,000-evaluation Python runs."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from itertools import product
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from run import HERE, octave_environment, verify_checkout
from runtime import instrument, replace_once

from experiments.extended import EXTENDED_CASES, RADIUS_CASES, REPEATS, SEED
from experiments.run import MASTER_SEED, POPULATION, REFERENCE_CASES
from gsais.benchmarks import benchmark
from gsais.robot import CASES, _TOL

# Deterministic intersection of Table 11, the MATLAB release and the Python suite.
FUNCTIONS = {2: "sphere", 3: "sum_squares", 5: "schwefel222", 8: "rastrigin",
             9: "rosenbrock", 11: "ackley"}
MAP_IDS = {12: "island", 13: "slalom", 14: "gates"}
BUDGET = 10_000
COLUMNS = ("function", "case", "dimension", "trial", "octave_seed", "budget",
           "initial_best", "matlab", "python", "ga", "generation_starts",
           "all_noise_starts", "multiple_before_filter", "multiple_after_filter",
           "local_probes", "phase2_mutations", "best_x")


def prepare(checkout, work, single_group, robot=False):
    instrument(checkout, work)
    cost_file = work / "Cost.m"
    cost = replace_once(cost_file.read_text(), "global audit_cap audit_count audit_best;",
                        "global audit_cap audit_count audit_best winner first_values;")
    cost = replace_once(cost, "audit_best = min(audit_best, Ans);", """
if audit_count <= 100
    first_values(audit_count) = Ans;
end
if Ans < audit_best
    audit_best = Ans;
    winner = Input;
end""")
    if robot:
        cost = replace_once(cost, "if(strcmp(Model.Name,'Beale'))",
                            """if strcmp(Model.Name, 'Robot')
    Ans = robot_cost(Input, Model);
elseif strcmp(Model.Name, 'Beale')""")
        # RandomSolution.m assumes a symmetric box and subtracts abs(Min).
        # Robot heights have positive lower bounds, including the safety margin.
        (work / "RandomSolution.m").write_text(
            "function x = RandomSolution(model)\n"
            "    x = model.Min + rand(1, model.Dimension) * (model.Max - model.Min);\nend\n"
        )
    cost_file.write_text(cost)

    # Replace the elapsed fraction only in the time-dependent mutation.
    mutation = checkout / "Algorithm/Mutation/Mutation_Continious.m"
    (work / mutation.name).write_text(replace_once(
        mutation.read_text(), "progress = min(1, current_time / timelimit);",
        "global audit_count audit_cap;\n    progress = min(1, audit_count / audit_cap);",
    ))
    algorithm_file = work / "Algorithm_GSAIS_DBSCAN_Benchmark.m"
    algorithm = replace_once(algorithm_file.read_text(), "audit_setup = audit_count;",
                             "audit_setup = audit_count;\nglobal started multi_before multi_after;")
    algorithm = replace_once(algorithm, "popMatrix = vertcat(pop.Position);",
                             "started += 1;\n    popMatrix = vertcat(pop.Position);")
    algorithm = replace_once(algorithm, "[Clusters, updatedAvgCosts] = UpdateClusterFitnessAndFilter(Clusters, Info);",
                             """multi_before += (numel(Clusters) >= 2);
    [Clusters, updatedAvgCosts] = UpdateClusterFitnessAndFilter(Clusters, Info);
    multi_after += (numel(Clusters) >= 2);""")
    algorithm_file.write_text(algorithm)

    clustering = checkout / "Algorithm/Clustering"
    dbscan = clustering / "PerformDBSCANWithSilhouette.m"
    grouping = replace_once(
        dbscan.read_text(), "uniqueClusters = unique(idx);\nif any",
        "global all_noise;\nall_noise += all(idx == -1);\nuniqueClusters = unique(idx);\nif any",
    )
    if single_group:
        # Treat the same clustered population as a single mating pool.
        grouping = replace_once(grouping, "bestLabels = zeros(size(idx));",
                                "idx(:) = 1;\nuniqueClusters = 1;\nbestLabels = zeros(size(idx));")
    (work / dbscan.name).write_text(grouping)
    offspring = clustering / "GenerateClusterOffspring.m"
    (work / offspring.name).write_text(replace_once(
        offspring.read_text(), "cost = costfunction(child);",
        "global phase_two;\n            phase_two += 1;\n            cost = costfunction(child);",
    ))


def initial_sample(name, dimension, trial):
    main_cases = (*REFERENCE_CASES, "sphere_shifted", *CASES)
    if name in main_cases:
        components = (MASTER_SEED, main_cases.index(name), dimension, trial)
    else:
        cases = tuple(dict.fromkeys(case for case, _ in (*RADIUS_CASES, *EXTENDED_CASES)))
        components = (SEED, tuple(REPEATS).index("adaptive"), cases.index(name), dimension, trial)
    rng = np.random.default_rng(np.random.SeedSequence((*components, 0)))
    normalized = rng.random((POPULATION, dimension))
    bounds = CASES[name].bounds if name in CASES else benchmark(name, dimension).bounds
    return (1 - normalized) * bounds[:, 0] + normalized * bounds[:, 1]


def archived_results(root):
    results = {}
    for file, names in ((root / "runs.csv", (*REFERENCE_CASES, *CASES)),
                        (root / "extended/adaptive/runs.csv", ("sum_squares", "ackley"))):
        with file.open(newline="") as stream:
            for r in csv.DictReader(stream):
                if r["method"] not in ("gsais", "ga") or r["case"] not in names:
                    continue
                if int(r["nfe"]) != BUDGET:
                    raise ValueError(f"unmatched budget in {file}")
                key = (r["case"], int(r["dimension"]), int(r["trial"]), r["method"])
                if key in results:
                    raise ValueError(f"duplicate {key}")
                results[key] = float(r["best"])
    return results


def run_pair(case, octave, environment, cwd, archived):
    fid, dimension, trial = case
    name = MAP_IDS[fid] if fid in MAP_IDS else FUNCTIONS[fid]
    seed = 750000 + 10000 * fid + 50 * dimension + trial
    points = initial_sample(name, dimension, trial)
    problem = CASES[name] if name in CASES else benchmark(name, dimension)
    with TemporaryDirectory(dir=cwd) as directory:
        folder = Path(directory)
        if name in CASES:
            disks = np.array(problem.obstacles, dtype=float)
            disks[:, 2] += problem.robot_radius + problem.safety_margin
            geometry = [*problem.bounds[0], problem.start[1], problem.goal[1], _TOL,
                        problem.start[0], *problem.stations, problem.goal[0]]
            np.savetxt(folder / "map.csv", [geometry], fmt="%.17g", delimiter=",")
            np.savetxt(folder / "disks.csv", disks, fmt="%.17g", delimiter=",")
        np.savetxt(folder / "points.csv", points, fmt="%.17g", delimiter=",")
        command = [octave, "-H", "-f", "--quiet", HERE / "paired_one.m", str(fid + 15),
                   str(dimension), str(seed), "Inf", "evaluations", str(BUDGET), "5"]
        result = subprocess.run(command, cwd=folder, env=environment, capture_output=True,
                                text=True, timeout=600)
        if result.returncode:
            raise RuntimeError(f"{case}: {result.stderr[-1800:]}")
        first = np.loadtxt(folder / "initial.csv", delimiter=",")
        np.testing.assert_allclose(first, problem.objective(points), rtol=2e-13, atol=1e-12)
        best_x = np.loadtxt(folder / "winner.csv", delimiter=",")
        stats = np.loadtxt(folder / "stats.csv", delimiter=",")
    budget, score, generations, noise, before, after, local, mutants = stats
    if budget != BUDGET or not 0 <= after <= before <= generations or noise > generations:
        raise ValueError(f"{case}: inconsistent counters")
    if np.any(best_x < problem.bounds[:, 0]) or np.any(best_x > problem.bounds[:, 1]):
        raise ValueError(f"{case}: invalid candidate")
    np.testing.assert_allclose(problem.objective(best_x[None])[0], score, rtol=2e-12, atol=1e-12)
    return (fid if fid in FUNCTIONS else "", name, dimension, trial, seed, int(budget), float(min(first)), float(score),
            archived[name, dimension, trial, "gsais"], archived[name, dimension, trial, "ga"],
            *map(int, (generations, noise, before, after, local, mutants)),
            " ".join(map(str, best_x)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--octave", type=Path, required=True)
    parser.add_argument("--checkout", type=Path, required=True)
    parser.add_argument("--statistics", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--single-group", action="store_true",
                        help="force one mating pool for an operator-matched control")
    parser.add_argument("--robot", action="store_true", help="evaluate the three path-planning cases")
    parser.add_argument("--repeats", type=int, default=12)
    parser.add_argument("--functions", type=int, choices=FUNCTIONS, nargs="+", default=list(FUNCTIONS))
    parser.add_argument("--dimensions", type=int, choices=(30, 100), nargs="+", default=[30, 100])
    args = parser.parse_args()
    if args.robot and args.single_group:
        parser.error("choose either robot or single-group")
    if args.output is None:
        target = "author-single.csv" if args.single_group else "author-paired.csv"
        args.output = args.results / ("author-robot.csv" if args.robot else target)
    if not 1 <= args.repeats <= 25 or args.jobs < 1:
        parser.error("require 1–25 repetitions and positive jobs")
    verify_checkout(args.checkout)
    octave = args.octave.resolve(strict=True)
    cases = list(product(args.functions, args.dimensions, range(args.repeats)))
    if args.robot:
        cases = [(fid, len(CASES[name].bounds), trial)
                 for fid, name in MAP_IDS.items() for trial in range(args.repeats)]
    base = archived_results(args.results)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    pending = args.output.with_suffix(".partial")
    with TemporaryDirectory(prefix="gsais-paired-") as directory:
        work = Path(directory)
        environment, empty = octave_environment(octave, args.checkout, args.statistics.resolve(), work)
        prepare(args.checkout, work, args.single_group, args.robot)
        with ThreadPoolExecutor(max_workers=args.jobs) as executor, pending.open("w", newline="") as stream:
            rows = executor.map(lambda case: run_pair(case, octave, environment, empty, base), cases)
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(COLUMNS)
            for i, row in enumerate(rows, 1):
                writer.writerow(row)
                stream.flush()
                if i % 4 == 0 or i == len(cases):
                    print(f"{i}/{len(cases)} paired blocks", flush=True)
    pending.replace(args.output)


if __name__ == "__main__":
    main()
