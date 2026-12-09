"""Regenerate tables and slide figures from recorded experiment data."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import gzip
from math import comb
from pathlib import Path

import numpy as np


DISPLAY = {
    "gsais": "GSAIS", "ga": "GA", "de": "DE", "uniform": "Случайный поиск",
    "grid": "Сеточный ДП", "no_interaction": "Без взаимодействия",
    "repulsion": "Отталкивание", "random_roles": "Роли без учёта размера",
    "no_cross_species": "Без обмена", "no_speciation": "Без видообразования",
}
COLORS = {
    "gsais": "#007877", "ga": "#9b491f", "de": "#3559a0", "uniform": "#666d77",
    "grid": "#202833", "no_interaction": "#8f603c", "repulsion": "#716522",
    "random_roles": "#55478d", "no_cross_species": "#3559a0", "no_speciation": "#686b72",
}
NAMES = {
    "sphere": "Сфера", "rastrigin": "Растригин", "rosenbrock": "Розенброк",
    "schwefel222": "Швефель 2.22", "griewank": "Гриванк",
    "sphere_shifted": "Сдвинутая сфера",
    "island": "Остров", "slalom": "Слалом", "gates": "Ворота",
}
MAIN = ("gsais", "ga", "de", "uniform")
ABLATION = ("gsais", "no_interaction", "repulsion", "random_roles",
            "no_cross_species", "no_speciation")
PANELS = ("sphere", "rastrigin", "rosenbrock")


def _read(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _write(path, rows):
    if not rows:
        raise ValueError(f"no records for {path.name}")
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _problem(row):
    return row["domain"], row["case"], int(row["dimension"])


def _loss(row):
    reference = float(row["optimum"]) if row["optimum"] else 0
    return float(row["best"]) - reference


def _groups(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(*_problem(row), row["method"])].append(row)
    return groups


def _island_below(feasible):
    from gsais.robot import CASES

    problem = CASES["island"]
    x, y, _ = problem.obstacles[0]
    return sum(float(row["waypoint_y"].split()[problem.stations.index(x)]) < y
               for row in feasible)


def final_summary(groups):
    summaries = []
    for (domain, case, dimension, method), rows in groups.items():
        scores = np.array([_loss(row) for row in rows])
        q1, median, q3 = np.quantile(scores, (0.25, 0.5, 0.75))
        feasible = [row for row in rows if row["feasible"] == "1"]
        lengths = [float(row["length"]) for row in feasible]
        length_q1, length_median, length_q3 = np.quantile(lengths, (0.25, 0.5, 0.75)) \
            if lengths else ("", "", "")
        below = _island_below(feasible) if case == "island" else ""
        above = len(feasible) - below if case == "island" else ""
        summaries.append({
            "domain": domain, "case": case, "dimension": dimension,
            "method": method, "trials": len(rows), "nfe": int(rows[0]["nfe"]),
            "best": scores.min(), "q1": q1, "median": median, "q3": q3,
            "worst": scores.max(), "mean": np.mean(scores),
            "sd": np.std(scores, ddof=1) if len(scores) > 1 else "",
            "median_wall_seconds": np.median([float(row["wall_seconds"]) for row in rows]),
            "median_cpu_seconds": np.median([float(row["cpu_seconds"]) for row in rows]),
            "feasible": len(feasible) if domain == "robot" else "",
            "q1_feasible_length": length_q1, "median_feasible_length": length_median,
            "q3_feasible_length": length_q3,
            "median_feasible_clearance": np.median([float(row["clearance"]) for row in feasible])
            if feasible else "",
            "edge_checks": rows[0]["edge_checks"],
            "island_below": below, "island_above": above,
        })
    return summaries


def corridor_summary(groups):
    """Count sign signatures of feasible paths at the obstacle-center abscissae."""
    from gsais.robot import CASES

    summaries = []
    for (domain, case, dimension, method), rows in groups.items():
        if domain != "robot" or case not in ("island", "slalom"):
            continue
        problem = CASES[case]
        obstacle_x, obstacle_y, _ = np.asarray(problem.obstacles).T
        lengths = defaultdict(list)
        for row in rows:
            if row["feasible"] != "1":
                continue
            path = problem.waypoints(np.fromstring(row["waypoint_y"], sep=" "))
            above = np.interp(obstacle_x, path[:, 0], path[:, 1]) > obstacle_y
            signature = "".join("↑" if flag else "↓" for flag in above)
            lengths[signature].append(float(row["length"]))
        for signature, values in sorted(lengths.items()):
            summaries.append({
                "case": case, "dimension": dimension, "method": method,
                "signature": signature, "runs": len(values),
                "median_length": np.median(values),
            })
    return summaries


def sign_test(differences):
    """Two-sided exact test, conditional on the number of non-ties."""
    wins = int(np.count_nonzero(differences < 0))
    losses = int(np.count_nonzero(differences > 0))
    non_ties = wins + losses
    p_value = min(1.0, sum(2 * comb(non_ties, k) for k in range(min(wins, losses) + 1))
                  / (2 ** non_ties))
    return wins, losses, len(differences) - non_ties, p_value


def holm(p_values):
    adjusted = [0.0] * len(p_values)
    high = 0.0
    for rank, index in enumerate(sorted(range(len(p_values)), key=p_values.__getitem__)):
        high = max(high, (len(p_values) - rank) * p_values[index])
        adjusted[index] = min(1.0, high)
    return adjusted


def comparisons(groups):
    tests = []
    for (domain, case, dimension, method), rows in groups.items():
        if method not in ("ga", "de", *ABLATION[1:]):
            continue
        control = groups[(domain, case, dimension, "gsais")]
        paired = {int(row["trial"]): _loss(row) for row in rows}
        if set(paired) != {int(row["trial"]) for row in control}:
            raise ValueError("unmatched trials")
        differences = np.array([_loss(row) - paired[int(row["trial"])] for row in control])
        wins, losses, ties, p_value = sign_test(differences)
        family = "ablation" if method in ABLATION[1:] else domain
        tests.append({
            "family": family, "domain": domain, "case": case, "dimension": dimension,
            "control": "gsais", "comparison": method,
            "wins": wins, "losses": losses, "ties": ties,
            "median_difference": np.median(differences), "p_exact": p_value,
        })
    for name in ("benchmark", "ablation", "robot"):
        family = [row for row in tests if row["family"] == name]
        for row, adjusted in zip(family, holm([row["p_exact"] for row in family])):
            row["p_holm"] = adjusted
    return tests


def _save(figure, path):
    figure.savefig(path, facecolor="white", metadata={"Date": None})
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text("\n".join(line.rstrip() for line in lines) + "\n", encoding="utf-8")


def _legend(figure, methods, *, y=0.01):
    from matplotlib.lines import Line2D

    items = [Line2D([], [], color=COLORS[method], lw=2,
                    linestyle="--" if method == "grid" else "-",
                    label=DISPLAY[method]) for method in methods]
    figure.legend(handles=items, loc="lower center", bbox_to_anchor=(0.5, y),
                  frameon=False, ncol=len(items), fontsize=11)


def _error_floor(values):
    minimum = np.min(values[values > 0], initial=np.inf)
    return minimum / 2 if np.isfinite(minimum) else 1e-16


def convergence_figure(traces, groups, output):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    trace_groups = _groups(row for row in traces if row["domain"] == "benchmark")
    figure, axes = plt.subplots(2, 3, figsize=(11.5, 4.65))
    for axis, (dimension, case) in zip(axes.flat, ((d, c) for d in (30, 100) for c in PANELS)):
        series = []
        for method in MAIN:
            key = ("benchmark", case, dimension, method)
            if key not in trace_groups:
                continue
            evaluations = sorted({int(row["nfe"]) for row in trace_groups[key] if int(row["nfe"]) >= 100})
            by_eval = defaultdict(list)
            optimum = float(groups[key][0]["optimum"])
            for row in trace_groups[key]:
                by_eval[int(row["nfe"])].append(float(row["best"]) - optimum)
            values = np.array([by_eval[nfe] for nfe in evaluations])
            series.append((method, np.asarray(evaluations), values))
        if not series:
            axis.set_axis_off()
            continue
        floor = _error_floor(np.concatenate([values.ravel() for _, _, values in series]))
        for method, evaluations, values in series:
            q1, median, q3 = np.quantile(np.maximum(values, floor), (0.25, 0.5, 0.75), axis=1)
            q1, median, q3 = np.log10((q1, median, q3))
            axis.plot(evaluations / 1000, median, color=COLORS[method], lw=1.8)
            axis.fill_between(evaluations / 1000, q1, q3, color=COLORS[method], alpha=0.12, lw=0)
        axis.yaxis.set_major_locator(MaxNLocator(nbins=4))
        axis.set_title(f"{NAMES[case]}, d = {dimension}", loc="left")
        if case == PANELS[0]:
            axis.set_ylabel("log₁₀(f − f*)")
        if dimension == 100:
            axis.set_xlabel("Оценки f, тыс.")
        axis.grid(axis="y", alpha=0.18)
    figure.subplots_adjust(left=0.083, right=0.98, bottom=0.19, top=0.94, wspace=0.37, hspace=0.41)
    _legend(figure, MAIN, y=0)
    _save(figure, output)
    plt.close(figure)


def ablation_figure(groups, output):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    figure, axes = plt.subplots(1, 3, figsize=(11.5, 3.65), sharey=True)
    for axis, case in zip(axes, PANELS):
        data, methods = [], []
        for method in ABLATION:
            rows = groups.get(("benchmark", case, 100, method), [])
            if rows:
                methods.append(method)
                data.append(np.array([_loss(row) for row in rows]))
        if not data:
            axis.set_axis_off()
            continue
        floor = _error_floor(np.concatenate(data))
        positions = np.arange(len(data), 0, -1)
        for position, row, method in zip(positions, data, methods):
            color = COLORS[method]
            plotted = np.log10(np.maximum(row, floor))
            axis.scatter(plotted, np.full(len(row), position), s=11, color=color, alpha=0.34)
            q1, median, q3 = np.quantile(plotted, (0.25, 0.5, 0.75))
            axis.hlines(position, q1, q3, color=color, lw=5)
            axis.scatter(median, position, s=22, facecolor="white", edgecolor=color, zorder=5)
        axis.set_yticks(positions, labels=[DISPLAY[method] for method in methods])
        axis.xaxis.set_major_locator(MaxNLocator(nbins=4))
        axis.set_xlabel("log₁₀(f − f*)")
        axis.set_title(NAMES[case], loc="left")
        axis.grid(axis="x", alpha=0.18)
    figure.subplots_adjust(left=0.22, right=0.97, bottom=0.17, top=0.91, wspace=0.27)
    _save(figure, output)
    plt.close(figure)


def robot_figure(groups, output):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Rectangle

    from gsais.robot import CASES

    figure, axes = plt.subplots(1, len(CASES), figsize=(11.5, 3.65))
    for axis, (case, problem) in zip(axes, CASES.items()):
        xmin, xmax, ymin, ymax = problem.workspace
        margin = problem.robot_radius + problem.safety_margin
        frame = Rectangle((xmin + margin, ymin + margin), xmax - xmin - 2 * margin,
                          ymax - ymin - 2 * margin, color="#e2e8ea", fill=False,
                          lw=0.8, linestyle="--")
        axis.add_patch(frame)
        for x, y, radius in problem.obstacles:
            axis.add_patch(Circle((x, y), radius + margin,
                                  facecolor="#e9e9e4", edgecolor="#93938a", lw=0.8, linestyle=":"))
            axis.add_patch(Circle((x, y), radius, facecolor="#c5c6c1", edgecolor="none"))
        for method in ("uniform", "ga", "de", "gsais", "grid"):
            key = ("robot", case, len(problem.bounds), method)
            feasible = [r for r in groups.get(key, []) if r["feasible"] == "1"]
            if not feasible:
                continue
            feasible.sort(key=lambda r: (float(r["length"]), int(r["trial"])))
            selected = feasible[(len(feasible) - 1) // 2]
            path = problem.waypoints(np.fromstring(selected["waypoint_y"], sep=" "))
            axis.plot(path[:, 0], path[:, 1], "--" if method == "grid" else "-",
                      lw=1.7 if method in ("gsais", "grid") else 1.05, color=COLORS[method])
        axis.scatter(*zip(problem.start, problem.goal), s=19, color="#202833", zorder=6)
        axis.set(xlim=(xmin, xmax), ylim=(ymin, ymax), aspect="equal")
        axis.set_title(NAMES[case], loc="left")
        axis.set_xlabel("x, м")
        axis.set_ylabel("y, м")
    figure.subplots_adjust(left=0.06, right=0.985, top=0.92, bottom=0.24, wspace=0.28)
    _legend(figure, (*MAIN, "grid"), y=0.015)
    _save(figure, output)
    plt.close(figure)


def robot_robustness_figure(groups, tests, output):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from matplotlib.ticker import MaxNLocator

    from gsais.robot import CASES

    outcomes = {"wins": ("GSAIS лучше", COLORS["gsais"]), "ties": ("Ничья", "#b8c2c7"),
                "losses": ("Вариант лучше", COLORS["ga"])}
    tests_by_case = {(row["case"], row["comparison"]): row for row in tests if row["domain"] == "robot"}
    methods = ABLATION[1:]
    positions = np.arange(len(methods))
    figure, axes = plt.subplots(1, len(CASES), figsize=(12.2, 4.25), sharey=True)
    for axis, (case, problem) in zip(axes, CASES.items()):
        dimension = len(problem.bounds)
        control = groups[("robot", case, dimension, "gsais")]
        control_feasible = sum(row["feasible"] == "1" for row in control)
        left = np.zeros(len(methods), dtype=int)
        for field, (_, color) in outcomes.items():
            counts = np.array([tests_by_case[case, method][field] for method in methods])
            axis.barh(positions, counts, left=left, color=color, height=0.56)
            left += counts
        for position, method in zip(positions, methods):
            rows = groups[("robot", case, dimension, method)]
            feasible = sum(row["feasible"] == "1" for row in rows)
            star = "*" if tests_by_case[case, method]["p_holm"] < 0.05 else ""
            axis.text(1.02, position, f"{feasible}/{len(rows)}{star}", va="center", fontsize=10,
                      transform=axis.get_yaxis_transform())
        axis.set(xlim=(0, len(control)), xlabel="Парные сравнения",
                 title=f"{NAMES[case]} · GSAIS {control_feasible}/{len(control)}")
        axis.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        axis.grid(axis="x", alpha=0.20)
        axis.set_axisbelow(True)
    axes[0].set_yticks(positions, labels=[DISPLAY[method] for method in methods])
    axes[0].invert_yaxis()
    figure.legend(handles=[Patch(color=color, label=label) for label, color in outcomes.values()],
                  loc="lower center", bbox_to_anchor=(0.5, 0.075), frameon=False, ncol=3)
    figure.text(0.5, 0.025, "Справа — допустимые пути. Звёздочка означает p < 0,05 для штрафного критерия после поправки Холма.",
                ha="center", color="#4a575d", fontsize=10)
    figure.subplots_adjust(left=0.21, right=0.93, bottom=0.26, top=0.88, wspace=0.55)
    _save(figure, output)
    plt.close(figure)


def diagnostics_summary_and_figure(diagnostics, runs, output):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    diagnostic_groups = _groups(diagnostics)
    panels = [key for key in diagnostic_groups if key[-1] == "gsais"]
    if not panels:
        return []
    figure, axes = plt.subplots(2, len(panels), figsize=(11.5, 4.25), squeeze=False,
                                sharey="row")
    summaries = []
    for (domain, case, dimension, method), group in diagnostic_groups.items():
        by_trial = defaultdict(list)
        for row in group:
            by_trial[int(row["trial"])].append(row)
        budget = int(runs[(domain, case, dimension, method)][0]["nfe"])
        counts = np.linspace(100, budget, 80).astype(int)
        clusters, noise, activations, sizes = [], [], [], []
        for rows in by_trial.values():
            evaluation_counts = np.array([int(row["nfe"]) for row in rows])
            cluster_counts = np.array([int(row["clusters"]) for row in rows])
            sample_positions = np.maximum(0, np.searchsorted(evaluation_counts, counts, side="right") - 1)
            clusters.append(cluster_counts[sample_positions])
            noise.append([int(rows[i]["noise"]) / 100 for i in sample_positions])
            spans = np.diff(np.r_[evaluation_counts, budget])
            if evaluation_counts[0] != 100 or np.any(spans <= 0):
                raise ValueError("invalid generation boundaries")
            activations.append(np.sum(spans[cluster_counts >= 2]) / spans.sum())
            sizes.append(len(rows))
        summaries.append({
            "domain": domain, "case": case, "dimension": dimension, "method": method,
            "trials": len(by_trial), "median_generations": np.median(sizes),
            "median_share_evals_multi_species": np.median(activations),
        })
        if method != "gsais":
            continue
        column = panels.index((domain, case, dimension, method))
        title = NAMES[case] if domain == "robot" else f"{NAMES[case]}, d = {dimension}"
        axes[0, column].set_title(title, loc="left")
        for axis, values, label in zip(axes[:, column], (clusters, noise), ("Число видов", "Доля шума")):
            q1, median, q3 = np.quantile(values, (0.25, 0.5, 0.75), axis=0)
            axis.plot(counts / 1000, median, color=COLORS[method], lw=1.8)
            axis.fill_between(counts / 1000, q1, q3, color=COLORS[method], alpha=0.16, lw=0)
            axis.grid(axis="y", alpha=0.18)
            if column == 0:
                axis.set_ylabel(label)
        axes[1, column].set_xlabel("Оценки f, тыс.")
    axes[0, 0].set_ylim(bottom=-0.35)
    axes[0, 0].yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
    axes[1, 0].set_ylim(-0.02, 1.02)
    figure.subplots_adjust(left=0.08, right=0.98, bottom=0.14, top=0.93, wspace=0.3, hspace=0.31)
    _save(figure, output)
    plt.close(figure)
    return summaries


def report(args):
    groups = _groups(_read(args.results / "runs.csv"))
    traces = _read(args.results / "traces.csv.gz")
    diagnostics = _read(args.results / "species.csv.gz")
    _write(args.results / "summary.csv", final_summary(groups))
    tests = comparisons(groups)
    if tests:
        _write(args.results / "comparisons.csv", tests)
    corridors = corridor_summary(groups)
    if corridors:
        _write(args.results / "corridors.csv", corridors)
    if args.tables_only:
        return

    args.assets.mkdir(parents=True, exist_ok=True)
    import matplotlib

    matplotlib.use("Agg")
    matplotlib.rcParams.update({
        "font.family": ["Arial", "DejaVu Sans", "sans-serif"], "font.size": 11,
        "svg.fonttype": "none",
        "svg.hashsalt": "gsais", "axes.spines.top": False, "axes.spines.right": False,
        "axes.labelcolor": "#202833", "text.color": "#202833",
    })
    if any(key[0] == "benchmark" and key[3] == "ga" for key in groups):
        convergence_figure(traces, groups, args.assets / "benchmark-convergence.svg")
    if any(key[0] == "benchmark" and key[3] in ABLATION[1:] for key in groups):
        ablation_figure(groups, args.assets / "ablation.svg")
    robot_robustness = any(key[0] == "robot" and key[3] == "no_speciation" for key in groups)
    if robot_robustness:
        robot_robustness_figure(groups, tests, args.assets / "robot-robustness.svg")
    elif any(key[0] == "robot" for key in groups):
        robot_figure(groups, args.assets / "robot-paths.svg")
    dynamics_asset = "robot-species-dynamics.svg" if robot_robustness else "population-dynamics.svg"
    stats = diagnostics_summary_and_figure(diagnostics, groups, args.assets / dynamics_asset)
    if stats:
        _write(args.results / "species-summary.csv", stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--assets", type=Path, default=Path("presentation/assets"))
    parser.add_argument("--tables-only", action="store_true", help="skip plots for partial suites")
    report(parser.parse_args())


if __name__ == "__main__":
    main()
