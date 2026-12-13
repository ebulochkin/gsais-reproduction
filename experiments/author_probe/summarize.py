"""Recalculate the matched benchmark, robot and one-group comparisons."""

import argparse
from collections import defaultdict
import csv
from pathlib import Path

import numpy as np

from experiments.report import _save, holm, sign_test
from gsais.benchmarks import benchmark
from gsais.robot import CASES


def read_cases(file):
    groups = defaultdict(dict)
    with file.open(newline="") as stream:
        for record in csv.DictReader(stream):
            trial = int(record["trial"])
            key = record["case"], int(record["dimension"])
            if trial in groups[key] or int(record["budget"]) != 10_000:
                raise ValueError(f"{file}: duplicate trial or incorrect budget for {key}")
            groups[key][trial] = record
    if not groups:
        raise ValueError(f"{file}: missing cases")
    return groups


def validate(record):
    name = record["case"]
    dim = int(record["dimension"])
    objective = CASES[name] if name in CASES else benchmark(name, dim)
    x = np.fromstring(record["best_x"], sep=" ")
    if (len(x) != dim or not np.isfinite(x).all()
            or np.any(x < objective.bounds[:, 0]) or np.any(x > objective.bounds[:, 1])):
        raise ValueError(f"invalid candidate for {name}, d={dim}")
    score = float(record["matlab"])
    if not np.isclose(objective.objective(x[None])[0], score, rtol=2e-12, atol=1e-12):
        raise ValueError(f"inconsistent objective value for {name}, d={dim}")
    if name in CASES:
        return bool(objective.metrics(x)["feasible"])
    return None


def comparison(case, dim, a, b, values):
    scores = np.asarray(values, dtype=float)
    if not np.isfinite(scores).all():
        raise ValueError(f"nonfinite values for {case}")
    difference = scores[:, 0] - scores[:, 1]
    wins, losses, ties, p = sign_test(difference)
    return dict(case=case, dimension=dim, first=a, second=b, trials=len(values),
                wins=wins, losses=losses, ties=ties,
                median_difference=np.median(difference), p_exact=p)


def collect(groups, family, original=None):
    results, comparisons = [], []
    for (case, dimension), by_trial in groups.items():
        rows = [by_trial[trial] for trial in sorted(by_trial)]
        flags = [validate(r) for r in rows]
        if original is not None:
            control = original[case, dimension]
            if set(by_trial) != set(control):
                raise ValueError(f"unmatched one-group control for {case}")
            rows = []
            for trial, r in sorted(by_trial.items()):
                reference = control[trial]
                if any(r[k] != reference[k] for k in ("initial_best", "octave_seed", "budget", "ga", "python")):
                    raise ValueError(f"unmatched start for {case}, trial {trial}")
                if int(r["multiple_before_filter"]) or int(r["multiple_after_filter"]):
                    raise ValueError("one-group mode unexpectedly produced multiple groups")
                rows.append(dict(r, single=r["matlab"], matlab=reference["matlab"]))
            methods = ("matlab", "single")
            pairs = [("matlab", "single")]
        else:
            methods = ("matlab", "python", "ga")
            pairs = [("matlab", "ga"), ("matlab", "python"), ("python", "ga")]

        for first, second in pairs:
            pairs_of_scores = [(float(r[first]), float(r[second])) for r in rows]
            comparisons.append(comparison(case, dimension, first, second, pairs_of_scores))
        for method in methods:
            scores = [float(r[method]) for r in rows]
            q1, median, q3 = np.quantile(scores, [0.25, 0.5, 0.75])
            valid = median_length = ""
            if case in CASES:
                # The feasibility-first penalty puts all invalid costs above any possible length.
                problem = CASES[case]
                height_span = np.ptp(problem.bounds[0])
                max_length = np.hypot(np.diff(problem._x), height_span).sum()
                feasible = [score <= max_length + 1e-7 for score in scores]
                if method == "matlab" and feasible != flags:
                    raise ValueError(f"feasibility mismatch for {case}")
                valid = sum(feasible)
                if valid:
                    median_length = np.median(np.asarray(scores)[feasible])
            results.append(dict(family=family, case=case, dimension=dimension, method=method,
                                trials=len(rows), q1=q1, median=median, q3=q3, feasible=valid,
                                median_feasible_length=median_length))
    adjusted = holm([row["p_exact"] for row in comparisons])
    for row, p in zip(comparisons, adjusted):
        row["family"] = family
        row["p_holm"] = p
    return results, comparisons


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def plot_errors(rows, target):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator

    labels = {"sphere": "F2   Sphere", "sum_squares": "F3   Sum Squares",
              "schwefel222": "F5   Schwefel 2.22", "rastrigin": "F8   Rastrigin",
              "rosenbrock": "F9   Rosenbrock", "ackley": "F11  Ackley"}
    by_case = {(r["case"], r["dimension"], r["method"]): r["median"]
               for r in rows if r["family"] == "benchmark"}
    with plt.rc_context({"svg.hashsalt": "gsais-paired", "font.size": 12,
                         "axes.spines.top": False, "axes.spines.right": False}):
        figure, axes = plt.subplots(1, 2, sharex=True, sharey=True, figsize=(12, 4.7))
        y = np.arange(len(labels))
        for axis, dimension in zip(axes, (30, 100)):
            for name, legend, color, marker, offset in (
                ("matlab", "Авторский код в Octave", "#006a67", "o", -0.11),
                ("python", "Реконструкция на Python*", "#ad5228", "D", 0.11),
            ):
                ratios = [by_case[key, dimension, name] / by_case[key, dimension, "ga"]
                          for key in labels]
                axis.scatter(ratios, y + offset, label=legend, color=color, marker=marker, s=48, zorder=3)
            axis.axvline(1, color="#26333c", linewidth=1.3, label="GA")
            axis.set_xscale("log")
            axis.set_yticks(y, labels=labels.values())
            axis.set_title(f"d = {dimension}")
            axis.grid(color="#dce3e4", linewidth=0.7)
            axis.set_axisbelow(True)
        axes[0].invert_yaxis()
        axes[0].xaxis.set_major_locator(FixedLocator(10.0 ** np.arange(-4, 5, 2)))
        figure.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
        figure.text(0.56, 0.13, "Медианная ошибка метода / медианная ошибка GA", ha="center")
        figure.subplots_adjust(left=0.19, right=0.98, top=0.89, bottom=0.28, wspace=0.10)
        _save(figure, target)
        plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    root = parser.parse_args().results
    original = read_cases(root / "author-paired.csv")
    summary, tests = collect(original, "benchmark")
    for filename, family, reference in (("author-single.csv", "ablation", original),
                                        ("author-robot.csv", "robot", None)):
        rows, tests_in_family = collect(read_cases(root / filename), family, reference)
        summary.extend(rows)
        tests.extend(tests_in_family)
    write_csv(root / "author-summary.csv", summary)
    write_csv(root / "author-comparisons.csv", tests)
    plot_errors(summary, root / "author-comparison.svg")


if __name__ == "__main__":
    main()
