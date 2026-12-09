"""Count public GSAIS evaluations and ablate its local probes in Octave."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from itertools import product
from math import isfinite
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from run import HERE, octave_environment, verify_checkout

COLUMNS = (
    "function_id", "dimension", "seed", "stop", "budget", "local_probes",
    "best_seen", "author_best", "evaluations", "setup_evaluations",
    "generations", "wall_seconds", "probe_evaluations", "probe_improvements",
)


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"unexpected author source: expected one instance of {old!r}")
    return source.replace(old, new)


def instrument(checkout, work):
    cost = (checkout / "Problem/Functions/Cost.m").read_text().rstrip()
    header = "function Ans=Cost(Input,Model)"
    cost = replace_once(cost, header, header + """
global audit_cap audit_count audit_best;
if audit_count >= audit_cap
    error('GSAIS:EvaluationCap', 'Requested objective evaluations completed');
end
""")
    before_end, marker, after_end = cost.rpartition("\nend")
    if not marker or after_end:
        raise ValueError("unexpected author Cost.m ending")
    (work / "Cost.m").write_text(
        before_end + "\naudit_count = audit_count + 1;\naudit_best = min(audit_best, Ans);\nend\n"
    )

    name = "Algorithm_GSAIS_DBSCAN_Benchmark.m"
    algorithm = (checkout / "Algorithm" / name).read_text()
    algorithm = replace_once(algorithm, "NFE=0;", """NFE=0;
global audit_count audit_setup audit_generations audit_probes;
global audit_probe_calls audit_probe_improvements;
audit_setup = audit_count;""")
    algorithm = replace_once(algorithm, "for k = 1:5   % small local refinement",
                             "for k = 1:audit_probes")
    algorithm = replace_once(algorithm, "newCost = costfunction(newPos);",
                             "newCost = costfunction(newPos);\n        audit_probe_calls = audit_probe_calls + 1;")
    algorithm = replace_once(algorithm, "if newCost < BestSol.Cost",
                             "if newCost < BestSol.Cost\n            audit_probe_improvements = audit_probe_improvements + 1;")
    algorithm = replace_once(algorithm, "BestCost(It,1) = BestSol.Cost;",
                             "BestCost(It,1) = BestSol.Cost;\n    audit_generations = It;")
    (work / name).write_text(algorithm)


def run_case(case, octave, environment, cwd):
    function, dimension, seed, mode, budget, probes = case
    seconds = float(budget) if mode == "seconds" else float("inf")
    command = [octave, "-H", "-f", "--quiet", HERE / "runtime_one.m",
               str(function + 15), str(dimension), str(seed), str(seconds),
               mode, str(budget), str(probes)]
    timeout = int(budget) + 60 if mode == "seconds" else 300
    result = subprocess.run(command, env=environment, cwd=cwd, text=True, capture_output=True,
                            timeout=timeout)
    records = [line.split(",")[1:] for line in result.stdout.splitlines()
               if line.startswith("AUDIT_RUNTIME,")]
    if result.returncode or len(records) != 1:
        raise RuntimeError(f"{case}: Octave status {result.returncode}\n{result.stderr[-2000:]}")
    row = records[0]
    if len(row) != len(COLUMNS):
        raise ValueError(f"{case}: invalid measurement record {row}")
    key = (*map(int, row[:3]), row[3], float(row[4]), int(row[5]))
    best_seen, author_best = float(row[6]), row[7]
    evaluations, setup, generations = map(int, row[8:11])
    elapsed = float(row[11])
    local_calls, improvements = map(int, row[12:14])
    if (key != case or not isfinite(best_seen) or not isfinite(elapsed) or elapsed <= 0
            or setup != 110 or evaluations <= setup or not 0 <= improvements <= local_calls
            or not generations * probes <= local_calls <= (generations + 1) * probes):
        raise ValueError(f"{case}: inconsistent measurements {row}")
    if mode == "seconds":
        if (not author_best or not isfinite(float(author_best))
                or best_seen > float(author_best) or elapsed < budget):
            raise ValueError(f"{case}: invalid timed run {row}")
    elif evaluations != budget or author_best:
        raise ValueError(f"{case}: incorrect evaluation cutoff {row}")
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--octave", type=Path, required=True, help="path to octave-cli")
    parser.add_argument("--checkout", type=Path, required=True, help="author GSAIS Git checkout")
    parser.add_argument("--statistics", type=Path, required=True,
                        help="inst directory of octave-statistics release 1.8.3")
    parser.add_argument("--output", type=Path, default=Path("results/author-runtime.csv"))
    parser.add_argument("--time-budgets", type=float, nargs="+", default=[10, 25])
    parser.add_argument("--eval-budget", type=int, default=12000)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    if (min(args.repeats, args.jobs) < 1 or args.eval_budget <= 110
            or any(t <= 0 or not isfinite(t) for t in args.time_budgets)):
        parser.error("budgets and repeat counts must be positive, with an evaluation cap above 110")
    verify_checkout(args.checkout)

    common = list(product((2, 9), (100,), range(args.repeats)))
    timed = [(f, d, seed, "seconds", limit, 5) for f, d, seed in common for limit in args.time_budgets]
    capped = [(f, d, seed, "evaluations", args.eval_budget, n) for f, d, seed in common for n in (0, 5)]
    cases = timed + capped
    octave = args.octave.resolve(strict=True)
    stats = args.statistics.resolve(strict=True)
    with TemporaryDirectory(prefix="gsais-author-runtime-") as directory:
        work = Path(directory)
        environment, empty = octave_environment(octave, args.checkout, stats, work)
        instrument(args.checkout, work)
        with ThreadPoolExecutor(max_workers=args.jobs) as executor:
            runs = executor.map(lambda case: run_case(case, octave, environment, empty), cases)
            rows = []
            for index, row in enumerate(runs, 1):
                rows.append(row)
                print(f"{index}/{len(cases)} runs complete", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(COLUMNS)
        writer.writerows(rows)


if __name__ == "__main__":
    main()
