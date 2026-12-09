"""Run the public GSAIS MATLAB artifact in GNU Octave, with a timed budget."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from itertools import product
from math import isfinite
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
AUTHOR_REVISION = "b3bb56743206ad751b02c228671a37638c751268"
COLUMNS = ("function_id", "dimension", "seed", "best", "iterations", "wall_seconds", "author_nfe")


def run_case(case, seconds, octave, environment, cwd):
    function, dimension, seed = case
    command = [octave, "-H", "-f", "--quiet", HERE / "run_one.m",
               str(function + 15), str(dimension), str(seed), str(seconds)]
    result = subprocess.run(command, env=environment, cwd=cwd, text=True, capture_output=True,
                            timeout=seconds + 30)
    records = [line.split(",")[1:] for line in result.stdout.splitlines()
               if line.startswith("AUDIT,")]
    if result.returncode or len(records) != 1:
        raise RuntimeError(f"{case}: Octave status {result.returncode}\n{result.stderr[-2000:]}")
    row = records[0]
    if (len(row) != len(COLUMNS) or tuple(map(int, row[:3])) != case
            or not isfinite(float(row[3])) or int(row[4]) < 1 or float(row[5]) < seconds):
        raise ValueError(f"{case}: invalid author-run record {row}")
    return row


def verify_checkout(checkout):
    revision = subprocess.check_output(["git", "-C", checkout, "rev-parse", "HEAD"], text=True).strip()
    changes = subprocess.check_output(
        ["git", "-C", checkout, "status", "--porcelain", "--untracked-files=no"], text=True
    )
    if revision != AUTHOR_REVISION or changes:
        raise ValueError(f"expected unmodified author sources at {AUTHOR_REVISION}")


def octave_environment(octave, checkout, stats, work):
    source = (stats / "silhouette.m").read_text()
    default_plot = "DisplayPlot = true;"
    if "DoNotPlot" not in source or source.count(default_plot) != 1:
        raise ValueError("use octave-statistics release 1.8.3")
    empty = work / "empty"
    empty.mkdir()
    # With one output, MATLAB returns the values without creating a plot.
    (work / "silhouette.m").write_text(source.replace(default_plot, "DisplayPlot = (nargout == 0);"))
    prefix = str(octave.parent.parent)
    environment = dict(
        os.environ, OCTAVE_HOME=prefix, OCTAVE_EXEC_HOME=prefix,
        OCTAVE_IMAGE_PATH=str(empty), OCTAVE_PATH=str(empty), OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1", GSAIS_AUTHOR_CHECKOUT=str(checkout.resolve()),
        GSAIS_STATISTICS_PATH=str(stats), GSAIS_SILHOUETTE_PATH=str(work),
    )
    return environment, empty


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--octave", type=Path, required=True, help="path to octave-cli")
    parser.add_argument("--checkout", type=Path, required=True, help="author GSAIS Git checkout")
    parser.add_argument("--statistics", type=Path, required=True,
                        help="inst directory of octave-statistics release 1.8.3")
    parser.add_argument("--output", type=Path, default=Path("results/author-probe.csv"))
    parser.add_argument("--functions", type=int, nargs="+", choices=range(1, 12),
                        default=list(range(1, 12)))
    parser.add_argument("--dimensions", type=int, nargs="+", choices=(30, 100), default=[30, 100])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seconds", type=float, default=10)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    if not isfinite(args.seconds) or args.seconds <= 0 or min(args.repeats, args.jobs) < 1:
        parser.error("seconds, repeats and jobs must be positive")
    verify_checkout(args.checkout)

    octave = args.octave.resolve(strict=True)
    stats = args.statistics.resolve(strict=True)
    cases = list(product(args.functions, args.dimensions, range(args.repeats)))
    with TemporaryDirectory(prefix="gsais-author-") as directory:
        environment, empty = octave_environment(octave, args.checkout, stats, Path(directory))
        with ThreadPoolExecutor(max_workers=args.jobs) as executor:
            runs = executor.map(lambda case: run_case(case, args.seconds, octave, environment, empty), cases)
            rows = []
            for index, row in enumerate(runs, 1):
                rows.append(row)
                if index % 6 == 0 or index == len(cases):
                    print(f"{index}/{len(cases)} runs complete", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(COLUMNS)
        writer.writerows(sorted(rows, key=lambda row: tuple(map(int, row[:3]))))


if __name__ == "__main__":
    main()
