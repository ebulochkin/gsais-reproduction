"""Feed the same real generation snapshots to Python and the released .m functions."""

import argparse
import csv
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from run import HERE, octave_environment, verify_checkout
from experiments.reference_study import CASES, start
from gsais.benchmarks import benchmark
from gsais.core import Evaluator
from gsais.reference import ReferenceConfig, _allocation, reference


def compare(octave, checkout, stats, work):
    environment, folder = octave_environment(octave, checkout, stats, work)
    expected = []
    config = ReferenceConfig()
    for name in CASES:
        for dimension in (30, 100):
            problem = benchmark(name, dimension)
            seed, points = start(name, dimension, 0)
            ev = Evaluator(problem.objective, problem.bounds, 10_000)
            rng = np.random.default_rng((*seed, 1))
            sampled = []

            def capture(nfe, population, labels):
                generation = len(sampled)
                sampled.append(nfe)
                if generation not in (0, 5, 20, 60):
                    return
                x = ev.decode(population)
                values = problem.objective(x)
                members = _allocation(labels, values, rng, config)
                assigned = np.full(len(population), -1)
                for indices, quota in members:
                    assigned[indices] = quota
                np.savetxt(folder / f"input-{len(expected)}.csv",
                           np.column_stack((x, values)), delimiter=",", fmt="%.17g")
                expected.append(((name, dimension, generation, nfe, len(np.unique(labels)), len(members)),
                                 np.column_stack((labels, assigned))))

            reference(ev, rng, config, initial=points, callback=capture)
    subprocess.run([octave, "-H", "-f", "--quiet", HERE / "stages.m"],
                   cwd=folder, env=environment, timeout=120, check=True)
    records = []
    for i, (key, python) in enumerate(expected):
        released = np.loadtxt(folder / f"output-{i}.csv", delimiter=",")
        np.testing.assert_array_equal(python, released, err_msg=str(key))
        records.append((*key, len(python)))
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--octave", type=Path, required=True)
    parser.add_argument("--checkout", type=Path, required=True)
    parser.add_argument("--statistics", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("results/reference/stages.csv"))
    args = parser.parse_args()
    verify_checkout(args.checkout)
    with TemporaryDirectory() as work:
        records = compare(args.octave.resolve(), args.checkout, args.statistics.resolve(), Path(work))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("case", "dimension", "generation", "nfe", "groups", "eligible", "matched_members"))
        writer.writerows(records)
    print(f"{len(records)} identical partitions and quotas checked")


if __name__ == "__main__":
    main()
