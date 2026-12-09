"""Evaluate literal Appendix B, canonical references and public MATLAB objectives."""

import argparse
import csv
from math import cos, floor, fsum, isfinite, prod, sqrt
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from run import verify_checkout


PUBLIC_NAMES = {"F1": "Step", "F6": "Schwefell12", "F7": "DixonPrice", "F10": "Griewank"}
COLUMNS = (
    "function_id", "dimension", "point_id", "point_recipe",
    "table11_literal", "canonical_reference", "public_octave",
)


def fixture_points(dimension):
    zero = [0.0] * dimension
    yield "F1", "zero", "x_j = 0 for all j", zero
    yield "F1", "literal_minimum", "x_j = -0.5 for all j", [-0.5] * dimension
    yield "F6", "zero", "x_j = 0 for all j", zero
    yield "F6", "cancel_pair", "x_1 = 1, x_2 = -1, x_j = 0 for j >= 3", [1.0, -1.0, *zero[2:]]
    yield "F7", "ones", "x_j = 1 for all j", [1.0] * dimension
    yield "F7", "canonical_minimum", "x_j = 2^(-1 + 2^(1-j)) for all j", [
        2.0 ** (-1 + 2.0 ** (1 - j)) for j in range(1, dimension + 1)
    ]
    yield "F10", "shifted_minimum", "x_j = 100 for all j", [100.0] * dimension
    yield "F10", "cancel_pair", "x_1 = 101, x_2 = 99, x_j = 100 for j >= 3", [
        101.0, 99.0, *([100.0] * (dimension - 2))
    ]


def references(function, point):
    if function == "F1":
        return fsum((x + 0.5) ** 2 for x in point), sum(floor(x + 0.5) ** 2 for x in point)
    if function == "F6":
        prefix = 0.0
        terms = []
        for x in point:
            prefix += x
            terms.append(prefix**2)
        value = fsum(terms)
        return value, value
    if function == "F7":
        first = (point[0] - 1) ** 2
        literal = fsum(j * (2 * x**2 - x - 1) ** 2 for j, x in enumerate(point, 1))
        canonical = fsum(
            j * (2 * x**2 - previous) ** 2
            for j, (previous, x) in enumerate(zip(point, point[1:]), 2)
        )
        return first + literal, first + canonical

    # Table 11 and the canonical shifted Griewank agree on these terms.
    z = [x - 100 for x in point]
    periodic = 1 - prod(cos(x / sqrt(j)) for j, x in enumerate(z, 1))
    value = fsum(x**2 for x in z) / 4000 + periodic
    return value, value


def read_public_values(octave, checkout, fixtures):
    with TemporaryDirectory(prefix="gsais-objectives-") as directory:
        work = Path(directory)
        lines = ['addpath(getenv("GSAIS_OBJECTIVE_FUNCTIONS"));']
        for function, _, _, point in fixtures:
            vector = " ".join(format(x, ".17g") for x in point)
            lines.append(f"printf('VALUE,%.17g\\n', {PUBLIC_NAMES[function]}([{vector}]));")
        script = work / "audit.m"
        script.write_text("\n".join(lines) + "\n")
        prefix = str(octave.parent.parent)
        env = dict(
            os.environ, OCTAVE_HOME=prefix, OCTAVE_EXEC_HOME=prefix,
            OCTAVE_IMAGE_PATH=str(work), OCTAVE_PATH=str(work),
            GSAIS_OBJECTIVE_FUNCTIONS=str(checkout / "Problem" / "Functions"),
        )
        result = subprocess.run(
            [octave, "-H", "-f", "--quiet", script], cwd=work, env=env,
            text=True, capture_output=True, timeout=30,
        )
        values = [float(line.split(",", 1)[1]) for line in result.stdout.splitlines()
                  if line.startswith("VALUE,")]
        if result.returncode or len(values) != len(fixtures) or not all(isfinite(x) for x in values):
            raise RuntimeError(f"unable to evaluate public objectives: {result.stderr[-2000:]}")
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--octave", type=Path, required=True, help="path to octave-cli")
    parser.add_argument("--checkout", type=Path, required=True, help="author GSAIS Git checkout")
    parser.add_argument("--output", type=Path, default=Path("results/author-objectives.csv"))
    args = parser.parse_args()
    checkout = args.checkout.resolve(strict=True)
    verify_checkout(checkout)
    dimensions = (30, 100)
    fixtures = [fixture for d in dimensions for fixture in fixture_points(d)]
    public_values = read_public_values(args.octave.resolve(strict=True), checkout, fixtures)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(COLUMNS)
        for (function, point_id, recipe, point), public in zip(fixtures, public_values):
            literal, canonical = references(function, point)
            writer.writerow((function, len(point), point_id, recipe, literal, canonical, public))
    print(f"{len(fixtures)} objective evaluations verified and written to {args.output}")


if __name__ == "__main__":
    main()
