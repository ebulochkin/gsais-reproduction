"""Rebuild paired planning summaries, map-level tests and plots."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from experiments.planning import METHODS, TITLES, problem_for
from experiments.report import _read, _save, _write, holm, sign_test
from gsais.scenarios import GAP_WIDTHS, NAMED, blocked_island


COLORS = {"reference": "#007877", "modified": "#3559a0", "ga": "#9b491f", "grid": "#37434b"}
LABELS = {"reference": "GSAIS Reference", "modified": "GSAIS Modified", "ga": "GA", "grid": "Граф"}


def _first(row):
    return int(row["first_fe"]) if row["first_fe"] else int(row["budget"]) + 1


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        key = row["map"], row["phase"], row["method"]
        groups[key].append(row)
        if row["map"].startswith("random-"):
            groups["holdout", "static", row["method"]].append(row)
    summaries = []
    for (name, phase, method), group in groups.items():
        valid = [r for r in group if r["feasible"] == "1"]
        lengths = [float(r["length"]) for r in valid]
        q1, median, q3 = np.quantile(lengths, (0.25, 0.5, 0.75)) if valid else ("", "", "")
        summary = {
            "map": name, "phase": phase, "method": method, "trials": len(group),
            "feasible": len(valid), "success_rate": len(valid) / len(group),
            "capped_first_fe_mean": np.mean([_first(r) for r in group]),
            "median_ms": np.median([float(r["elapsed_ms"]) for r in group]),
            "median_signatures": np.median([int(r["signatures"]) for r in group]),
            "length_q1": q1, "median_length": median, "length_q3": q3,
            "blocked": sum(r["incumbent_blocked"] == "1" for r in group) if phase != "static" else "",
            "median_best": np.median([float(r["best"]) for r in group]),
        }
        for key, field in (("first_fe", "first_fe_median"), ("first_ms", "first_ms_median"),
                           ("gap_percent", "median_gap_percent"), ("clearance", "median_clearance")):
            summary[field] = np.median([float(r[key]) for r in valid]) if valid else ""
        summaries.append(summary)
    return summaries


def comparisons(rows):
    groups = defaultdict(dict)
    for r in rows:
        key = r["map"], r["phase"], r["method"]
        trial = int(r["trial"])
        if trial in groups[key]:
            raise ValueError(f"duplicate trial {trial}: {key}")
        groups[key][trial] = r
    tests = []
    holdout = sorted({key[0] for key in groups if key[0].startswith("random-")})

    def add(family, name, phase, first, second, second_phase):
        for metric, measure in (("best", lambda r: float(r["best"])), ("capped_first_fe", _first)):
            differences = []
            for map_name in (holdout if family == "holdout" else [name]):
                a = groups[map_name, phase, first]
                b = groups[map_name, second_phase, second]
                if not a or set(a) != set(b):
                    raise ValueError(f"unmatched trials for {map_name} {first}/{second}")
                deltas = [measure(a[i]) - measure(b[i]) for i in a]
                if family == "holdout":
                    # One signed effect per map. Several starts on a map are correlated.
                    differences.append(np.median(deltas))
                else:
                    differences.extend(deltas)
            wins, losses, ties, p = sign_test(np.asarray(differences))
            tests.append({
                "family": family, "map": name, "phase": phase, "first": first,
                "second": second, "second_phase": second_phase, "metric": metric,
                "wins": wins, "losses": losses, "ties": ties,
                "median_difference": np.median(differences), "p_exact": p,
            })

    for name in NAMED:
        if (name, "static", "reference") in groups:
            for other in ("ga", "modified"):
                add("named", name, "static", "reference", other, "static")
    if holdout:
        for other in ("ga", "modified"):
            add("holdout", "holdout", "static", "reference", other, "static")
    if ("island", "warm", "reference") in groups:
        for other in ("ga", "modified"):
            for phase in ("warm", "restart"):
                add("closure", "island", phase, "reference", other, phase)
        for method in METHODS:
            add("closure", "island", "warm", method, method, "restart")
    for name in ("named", "holdout", "closure"):
        family = [row for row in tests if row["family"] == name]
        for row, adjusted in zip(family, holm([row["p_exact"] for row in family])):
            row["p_holm"] = adjusted
    return tests


def terrain(axis, problem):
    from matplotlib.patches import Circle, Rectangle

    xmin, xmax, ymin, ymax = problem.workspace
    m = problem.robot_radius + problem.safety_margin
    axis.add_patch(Rectangle((xmin + m, ymin + m), xmax - xmin - 2 * m, ymax - ymin - 2 * m,
                             facecolor="none", edgecolor="#ccd3d3", linestyle="--"))
    for x, y, radius in problem.obstacles:
        axis.add_patch(Circle((x, y), radius + m, facecolor="#e8ecec",
                              edgecolor="#8e999b", linestyle=":", lw=0.9))
        axis.add_patch(Circle((x, y), radius, facecolor="#bdc7c7", edgecolor="none"))
    axis.scatter(*zip(problem.start, problem.goal), s=19, color="#263340", zorder=6)
    axis.set(xlim=(xmin, xmax), ylim=(ymin, ymax), aspect="equal")
    axis.set(xlabel="x, м", ylabel="y, м")


def route(axis, problem, row, method, caption, **kwargs):
    path = problem.waypoints(np.fromstring(row["waypoint_y"], sep=" "))
    axis.plot(*path.T, label=caption, color=COLORS[method], **kwargs)


def routes_figure(rows, grids, output):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(11.6, 4))
    labels = {}
    for axis, name in zip(axes, ("slalom", "gates", "corridors")):
        problem = NAMED[name]
        terrain(axis, problem)
        axis.set_title(TITLES[name], loc="left")
        for method in ("ga", "reference", "grid"):
            if method == "grid":
                row = grids[name, "static"]
            else:
                valid = [r for r in rows if r["map"] == name and r["method"] == method
                         and r["phase"] == "static" and r["feasible"] == "1"]
                if not valid:
                    continue
                valid.sort(key=lambda r: (float(r["length"]), int(r["trial"])))
                row = valid[(len(valid) - 1) // 2]
            route(axis, problem, row, method, LABELS[method],
                  lw={"ga": 3.5, "reference": 2.0, "grid": 1.2}[method],
                  linestyle="--" if method == "grid" else "-")
            labels[LABELS[method]] = axis.lines[-1]
    fig.subplots_adjust(left=0.057, right=0.982, bottom=0.21, top=0.97, wspace=0.34)
    fig.legend(labels.values(), labels.keys(), frameon=False, loc="lower center", ncol=3)
    _save(fig, output)
    plt.close(fig)


def performance_figure(summary, tests, output):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(11.6, 4.1))
    by_key = {(r["map"], r["method"]): r for r in summary if r["phase"] == "static"}
    for index, method in enumerate(("reference", "modified", "ga")):
        records = [by_key[f"gap{round(100*w)}", method] for w in GAP_WIDTHS]
        for axis, metric in zip(axes, ("median_gap_percent", "capped_first_fe_mean")):
            values = [r[metric] if r[metric] != "" else np.nan for r in records]
            axis.plot(GAP_WIDTHS, values, label=LABELS[method], color=COLORS[method],
                      marker=("o", "s", "^")[index], linestyle=("-", "--", ":")[index], lw=1.8)
    for axis in axes[:2]:
        axis.set_xticks(GAP_WIDTHS, labels=[f"{w:.2f}".replace(".", ",") for w in GAP_WIDTHS])
        axis.set_xlabel("Ширина прохода, м")
        axis.grid(axis="y", alpha=0.22)
    axes[0].set(title="Длина пути", ylabel="Медиана отклонения от сетки, %")
    axes[0].axhline(0, color="#75898e", lw=1.0, zorder=-1)
    axes[1].set(title="До первого пути", ylabel="Среднее число оценок")
    axes[1].set_ylim(bottom=0)
    axis = axes[2]
    selected = [r for r in tests if r["family"] == "holdout" and r["metric"] == "best"]
    for i, row in enumerate(selected):
        left = 0
        for key, color in (("wins", COLORS["reference"]), ("ties", "#bfcacc"), ("losses", COLORS[row["second"]])):
            n = row[key]
            if n:
                axis.barh(i, n, left=left, color=color, height=0.43)
                axis.text(left + n / 2, i, str(n), ha="center", va="center",
                          color="white" if key != "ties" else "#182e31", fontsize=11)
            left += n
    axis.set_yticks(range(len(selected)), labels=[r["second"].upper() if r["second"] == "ga"
                                                else "Mod." for r in selected])
    axis.set(xlim=(0, left), ylim=(-0.7, len(selected) - 0.3), xlabel="Число карт",
             title="Победы на новых картах")
    axis.invert_yaxis()
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", frameon=False, ncol=3)
    fig.subplots_adjust(left=0.065, right=0.975, bottom=0.26, top=0.86, wspace=0.43)
    _save(fig, output)
    plt.close(fig)


def replanning_figure(rows, grids, output):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(11.6, 4.05), gridspec_kw={"width_ratios": [1.32, 1, 1]})
    problem = blocked_island()
    terrain(axes[0], problem)
    axes[0].set_title("Смена обхода на графе")
    for key, label, style, color in (("static", "До", "--", "ga"), ("closed", "После", "-", "reference")):
        route(axes[0], problem, grids["island", key], color, label, lw=2, linestyle=style)
    axes[0].legend(frameon=False, loc="upper left", ncol=2, fontsize=9)
    for axis, phase, title in zip(axes[1:], ("warm", "restart"), ("Архив", "Новый старт")):
        for idx, method in enumerate(("reference", "modified", "ga")):
            group = [r for r in rows if r["phase"] == phase and r["method"] == method]
            budget = int(group[0]["budget"])
            hits = sorted(_first(r) for r in group if r["feasible"] == "1")
            counts = np.arange(len(hits) + 1) / len(group)
            axis.step([1, *hits, budget], 100 * np.r_[counts, counts[-1]], where="post",
                      label=LABELS[method], color=COLORS[method], lw=1.9, linestyle=("-", "--", ":")[idx])
        axis.set(xscale="log", xlim=(1, budget), ylim=(-2, 103),
                 xlabel="Оценки после перекрытия", title=title)
        axis.grid(axis="y", alpha=0.22)
    axes[1].set_ylabel("Нашли путь, %")
    fig.legend(*axes[1].get_legend_handles_labels(), loc="lower center", frameon=False, ncol=3)
    fig.subplots_adjust(left=0.055, right=0.985, top=0.86, bottom=0.27, wspace=0.37)
    _save(fig, output)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results/planning"))
    parser.add_argument("--assets", type=Path, default=Path("presentation/assets"))
    parser.add_argument("--tables-only", action="store_true")
    args = parser.parse_args()
    rows = _read(args.results / "runs.csv")
    summary, tests = summarize(rows), comparisons(rows)
    _write(args.results / "summary.csv", summary)
    _write(args.results / "comparisons.csv", tests)
    if args.tables_only:
        return
    grids = {(row["map"], row["phase"]): row for row in _read(args.results / "grid.csv")}
    args.assets.mkdir(exist_ok=True, parents=True)
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 11, "axes.titlesize": 13,
        "svg.fonttype": "path", "svg.hashsalt": "planning",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.labelcolor": "#273641", "text.color": "#273641",
    })
    if ("island", "closed") in grids:
        routes_figure(rows, grids, args.assets / "planning-routes.svg")
        replanning_figure(rows, grids, args.assets / "planning-replanning.svg")
    if any(row["map"] == "holdout" for row in summary) and ("gap50", "static") in grids:
        performance_figure(summary, tests, args.assets / "planning-performance.svg")


if __name__ == "__main__":
    main()
