"""Short, projector-sized views of the measured series for the oral presentation."""

import csv
from collections import defaultdict
import gzip
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle
from matplotlib.ticker import MaxNLocator

from experiments.planning import NAMED, blocked_island
from experiments.report import _save
from gsais.robot import grid_plan

ASSETS = Path(__file__).resolve().parent / "assets"
RESULTS = ASSETS.parents[1] / "results"
TEAL, RUST, INK, GRAY = "#006a67", "#a14b20", "#172936", "#485f69"


def read(path):
    opener = gzip.open if path.endswith(".gz") else open
    with opener(RESULTS / path, "rt", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def clean(axis):
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color("#8da2aa")
    axis.grid(axis="y", color="#dce4e4", linewidth=0.8)
    axis.set_axisbelow(True)


def role_density():
    """Equations (8)–(9) of the paper, before any assignment of discrete roles."""
    population, species, omega = 100, 5, 0.5
    q = np.linspace(0, 1, 401)
    fig, axis = plt.subplots(figsize=(6, 3.5))
    clean(axis)
    for size, color, line in ((20, TEAL, "-"), (40, RUST, "--")):
        delta = size * species / population * (1 + 1 / omega)
        density = delta * np.exp(-delta * q) / -np.expm1(-delta)
        axis.plot(q, density, color=color, ls=line, lw=2.8, label=f"{size} особей")
    axis.set(xlim=(0, 1), ylim=(0, 6.4), xlabel="Доля хищников q", ylabel="Плотность pᵢ(q)")
    axis.set_xticks(np.linspace(0, 1, 6), ["0", "0,2", "0,4", "0,6", "0,8", "1"])
    axis.set_yticks([0, 2, 4, 6])
    axis.legend(loc="upper right", frameon=False, fontsize=14)
    fig.subplots_adjust(left=.14, right=.965, bottom=.22, top=.94)
    _save(fig, ASSETS / "talk-role-density.svg")
    plt.close(fig)


def version_comparison():
    """Match the current port to exactly the trials used in the Octave comparison."""
    def key(row):
        return row["case"], int(row["dimension"]), int(row["trial"])

    cases = {"sphere": "F2   Sphere", "sum_squares": "F3   Sum Squares",
             "schwefel222": "F5   Schwefel 2.22", "rastrigin": "F8   Rastrigin",
             "rosenbrock": "F9   Rosenbrock", "ackley": "F11  Ackley"}
    main = {(key(r), r["method"]): r for r in read("reference/runs.csv")
            if r["suite"] == "main" and int(r["budget"]) == 10_000}
    pairs = {}
    for row in read("author-paired.csv"):
        k = key(row)
        ref = main[k, "reference"]
        if (k in pairs or int(row["budget"]) != 10_000
                or float(row["ga"]) != float(main[k, "ga"]["best"])
                or not np.isclose(float(row["initial_best"]), float(ref["initial_best"]),
                                  rtol=2e-13, atol=1e-12)):
            raise ValueError(f"Unmatched or duplicate trial: {k}")
        pairs[k] = (float(row["python"]), float(row["matlab"]), float(ref["best"]), float(row["ga"]))

    if set(pairs) != {(c, d, t) for c in cases for d in (30, 100) for t in range(12)}:
        raise ValueError("Expected 12 shared starts for each of the 12 tasks")
    runs = np.array(list(pairs.values()))
    wins = (runs[:, :3] < runs[:, 3:]).sum(axis=0)
    series = [("Первая версия Python*", RUST, "D"), ("Код авторов в Octave", TEAL, "o"),
              ("Python Reference по MATLAB", INK, "s")]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.85))
    fig.subplots_adjust(left=.177, right=.975, bottom=.18, top=.73, wspace=.125)
    for i, (x, (label, color, marker)) in enumerate(zip((.027, .352, .651), series)):
        fig.add_artist(Line2D([x], [.943], marker=marker, ls="none", color=color, ms=9, mew=2,
                              mfc="white" if i == 1 else color, transform=fig.transFigure))
        fig.text(x+.016, .943, label, fontsize=15, weight="bold", va="center", color=color)
        fig.text(x+.016, .877, f"Победы над GA — {wins[i]} из {len(pairs)}", va="center",
                 fontsize=14, color=INK)
    for axis, d in zip(axes, (30, 100)):
        medians = np.array([np.median([pairs[c, d, t] for t in range(12)], axis=0) for c in cases])
        ratios = medians[:, :3] / medians[:, 3:]
        axis.set(xscale="log", xlim=(6e-6, 2600), ylim=(5.5, -.5))
        axis.set_title(f"{d} переменных", loc="left", fontsize=14, weight="bold", pad=6)
        axis.set_xticks([1e-5, 1e-4, .001, .01, .1, 1, 10, 100, 1000],
                        ["10⁻⁵", "10⁻⁴", "10⁻³", "0,01", "0,1", "1", "10", "100", "1 000"])
        axis.set_yticks(range(6), list(cases.values()) if d == 30 else [])
        axis.tick_params(which="both", length=0, pad=6, labelsize=12)
        axis.spines[:].set_visible(False)
        axis.grid(axis="x", color="#ccd7d6", ls=":", lw=.9)
        axis.set_axisbelow(True)
        for y in np.arange(-.5, 6):
            axis.axhline(y, color="#dce4e4", lw=.9)
        axis.axvline(1, color=GRAY, lw=1.5)
        axis.text(1, -.58, "GA", color=GRAY, ha="center", va="bottom", weight="bold")
        for i, (_, color, marker) in enumerate(series):
            axis.scatter(ratios[:, i], np.arange(6)+(i-1)*.25, marker=marker, s=48, zorder=3,
                         edgecolor=color, facecolor="white" if i == 1 else color, lw=1.8 if i == 1 else .6)
    fig.text(.57, .025, "Медиана ошибки метода / медиана ошибки GA    ·    Левее 1 — лучше GA",
             ha="center", fontsize=14)
    _save(fig, ASSETS / "talk-versions.svg")
    plt.close(fig)


def island():
    problem = NAMED["island"]
    cx, cy, r = problem.obstacles[0]
    fig, axis = plt.subplots(figsize=(5.4, 2.95))
    axis.set(xlim=(0, 12), ylim=(1, 7.4), aspect="equal")
    axis.axis("off")
    axis.add_patch(Circle((cx, cy), r, fc="#dbe3e1", ec=GRAY))
    axis.add_patch(Circle((cx, cy), r+problem.robot_radius+problem.safety_margin,
                          ls="--", fc="none", ec=GRAY))
    runs = {r["trial"]: r for r in read("planning/runs.csv")
            if r["map"] == "island" and r["method"] == "reference" and r["phase"] == "static"}
    for seed, color, y in (("0", RUST, 1.65), ("7", TEAL, 6.72)):
        row = runs[seed]
        route = problem.waypoints(np.fromstring(row["waypoint_y"], sep=" "))
        axis.plot(*route.T, color=color, lw=2.7, marker="o", markersize=5)
        axis.text(cx, y, f'{float(row["length"]):.3f} м'.replace(".", ","),
                  ha="center", va="center", color=color, weight="bold", size=16)
    axis.scatter(*route[[0,-1]].T, color=INK, s=60, zorder=4)
    for x, label in ((problem.start[0], "А"), (problem.goal[0], "Б")):
        axis.text(x, 4.55, label, ha="center", weight="bold")
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    _save(fig, ASSETS / "talk-island.svg")
    plt.close(fig)


def graph():
    problem = NAMED["island"]
    levels = 7
    best, _ = grid_plan(problem, levels)
    ys = np.linspace(*problem.bounds[0], levels)
    fig, axis = plt.subplots(figsize=(6, 4))
    cx, cy, r = problem.obstacles[0]
    axis.add_patch(Circle((cx, cy), r+problem.robot_radius+problem.safety_margin,
                          fc="#e4e9e9", ec=GRAY, ls="--"))
    layers = [np.array([problem.start])]
    for x in problem.stations:
        layer = np.column_stack((np.full(levels, x), ys))
        safe = np.hypot(x-cx, ys-cy) >= r+problem.robot_radius+problem.safety_margin
        layers.append(layer[safe])
    layers.append(np.array([problem.goal]))
    for left, right in zip(layers, layers[1:]):
        for a in left:
            for b in right:
                # Show a subset of feasible edges for clarity. The solver checks them all.
                if abs(a[1]-b[1]) <= 2.5 and np.min(problem._obstacle_clearance(a, b-a)) >= 0:
                    axis.plot(*np.stack([a, b]).T, color="#b4c3c6", lw=.85, zorder=1)
    axis.scatter(*np.vstack(layers).T, color=GRAY, s=22, zorder=2)
    axis.plot(*problem.waypoints(best).T, marker="o", color=TEAL, lw=3, zorder=3)
    axis.set(xlim=(0, 12), ylim=(0, 8), aspect="equal", xlabel="x, м", ylabel="y, м")
    axis.set_xticks([0, 3, 6, 9, 12])
    axis.set_yticks([0, 2, 4, 6, 8])
    for spine in axis.spines.values():
        spine.set_color("#92a5ad")
    fig.subplots_adjust(left=.1, right=.97, top=.94, bottom=.18)
    _save(fig, ASSETS / "talk-graph.svg")
    plt.close(fig)


def scaling():
    records = defaultdict(dict)
    for row in read("reference/runs.csv"):
        if row["suite"] in ("main", "scale", "budget") and row["case"] == "rastrigin":
            key = row["method"], int(row["dimension"]), int(row["budget"])
            records[key][int(row["trial"])] = float(row["best"])
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.2))
    panels = [
        ([10, 30, 50, 100], "Размерность", "10 000 оценок", 30),
        ([5, 10, 25, 50], "Бюджет, тыс. оценок", "100 переменных", 12),
    ]
    for i, (axis, (xs, name, fixed, n)) in enumerate(zip(axes, panels)):
        clean(axis)
        for method, color, label, marker in (("reference", TEAL, "Reference", "o"),
                                             ("ga", RUST, "GA", "s")):
            data = [records[method, x, 10000] if i == 0 else records[method, 100, x*1000]
                    for x in xs]
            values = [np.median([group[t] for t in range(n)]) for group in data]
            axis.plot(xs, values, color=color, marker=marker, lw=2.4, ms=7, label=label)
        axis.set(xlabel=name, xticks=xs, yscale="log", ylim=(1e-13, 1e5))
        axis.set_yticks([1e-12, 1e-8, 1e-4, 1, 1e4])
        axis.set_title(f"{fixed}  ·  {n} стартов", loc="left", fontsize=16, weight="semibold")
    axes[0].set_ylabel("Медиана ошибки")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False)
    fig.subplots_adjust(left=.1, right=.98, bottom=.3, top=.84, wspace=.28)
    _save(fig, ASSETS / "talk-scaling.svg")
    plt.close(fig)


def convergence():
    groups = defaultdict(lambda: defaultdict(list))
    for r in read("reference/dynamics.csv.gz"):
        if r["dimension"] == "100" and int(r["nfe"]) >= 100:
            groups[r["case"], r["method"]][int(r["nfe"])].append(float(r["best"]))
    figure, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, (case, name) in zip(axes, (("sphere", "Сфера"), ("rastrigin", "Растригин"),
                                       ("rosenbrock", "Розенброк"))):
        clean(ax)
        ax.set_title(name, loc="left", fontsize=16, fontweight="semibold")
        for method, label, color, line in (("ga", "GA", RUST, "--"),
                                          ("modified", "Modified", "#635193", ":"),
                                          ("reference", "Reference", TEAL, "-")):
            runs = groups[case, method]
            counts = sorted(runs)
            series = np.array([runs[n] for n in counts])
            q1, median, q3 = np.quantile(series, [.25, .5, .75], axis=1)
            x = np.asarray(counts) / 1000
            ax.fill_between(x, q1, q3, color=color, alpha=.12, lw=0)
            ax.plot(x, median, line, color=color, linewidth=2.3, label=label)
        ax.set_yscale("log")
        ax.set_xlim(0, 10)
        ax.set_xticks([0, 2, 4, 6, 8, 10])
        ax.set_xlabel("Оценки функции, тыс.")
    axes[0].set_ylabel("Лучшая ошибка")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles[::-1], labels[::-1], loc="lower center", ncol=3, frameon=False)
    figure.subplots_adjust(top=.85, bottom=.31, left=.08, right=.985, wspace=.34)
    _save(figure, ASSETS / "talk-convergence.svg")
    plt.close(figure)


def map_differences():
    pairs = defaultdict(dict)
    for r in read("planning/runs.csv"):
        if r["map"].startswith("random-") and r["method"] in ("ga", "reference"):
            if r["feasible"] != "1":
                raise ValueError("Length comparison requires feasible paths for both solvers")
            pairs[r["map"], r["trial"]][r["method"]] = float(r["length"])
    by_map = defaultdict(list)
    for (name, _), pair in pairs.items():
        by_map[name].append(1000 * (pair["ga"] - pair["reference"]))
    if len(by_map) != 30 or any(len(group) != 3 for group in by_map.values()):
        raise ValueError("Expected three shared starts on each of 30 maps")
    values = np.sort([np.median(group) for group in by_map.values()])
    mid = np.median(values)
    fig, axis = plt.subplots(figsize=(11.6, 3.9))
    clean(axis)
    axis.bar(np.arange(1, len(values) + 1), values, width=.78,
             color=[TEAL if v > 0 else RUST for v in values])
    axis.axhline(0, color=INK, lw=1.1)
    axis.axhline(mid, color=INK, lw=1.25, ls="--")
    axis.set(xlim=(.35, 30.65), ylim=(-25, 82), ylabel="Длина GA − длина Reference, мм",
             xlabel="Карты по возрастанию разности длин")
    axis.set_xticks([1, 5, 10, 15, 20, 25, 30])
    axis.text(1, 65, f"Reference короче на {sum(values > 0)} картах", color=TEAL,
              fontsize=16, fontweight="semibold")
    axis.text(1, 49, f"GA короче на {sum(values < 0)} картах", color=RUST, fontsize=15)
    axis.text(1, mid+3, f"Медиана {mid:.1f} мм".replace(".", ","), color=INK, fontsize=14)
    fig.subplots_adjust(left=.085, right=.98, bottom=.23, top=.97)
    _save(fig, ASSETS / "talk-holdout.svg")
    plt.close(fig)


def gates():
    problem = NAMED["gap50"]
    runs = [r for r in read("planning/runs.csv") if r["map"] == "gap50"
            and r["method"] == "reference" and r["feasible"] == "1"]
    row = sorted(runs, key=lambda x: float(x["length"]))[(len(runs) - 1) // 2]
    route = problem.waypoints(np.fromstring(row["waypoint_y"], sep=" "))
    fig, axis = plt.subplots(figsize=(5.4, 3.95))
    for x, y, radius in problem.obstacles:
        axis.add_patch(Circle((x, y), radius, fc="#d2dada", ec=GRAY))
        axis.add_patch(Circle((x, y), radius+problem.robot_radius+problem.safety_margin,
                              ls="--", fc="none", ec=GRAY))
    axis.plot(*route.T, color=TEAL, lw=2.5, marker="o", markersize=4)
    axis.scatter(*route[[0,-1]].T, color=INK, s=35, zorder=4)
    axis.set(xlim=(0, 12), ylim=(0, 8), aspect="equal", xlabel="x, м", ylabel="y, м")
    axis.set_xticks([0, 3, 6, 9, 12])
    axis.set_yticks([0, 2, 4, 6, 8])
    for spine in axis.spines.values():
        spine.set_color("#92a5ad")
    fig.subplots_adjust(left=.13, right=.97, top=.96, bottom=.18)
    _save(fig, ASSETS / "talk-gates.svg")
    plt.close(fig)


def archive_steps():
    """Reconstruct both archives from one run, before any post-closure search."""
    from experiments.archive import route_archives
    from experiments.planning import _phase, stream, Trial, POPULATION, STATIC_BUDGET, POST_BUDGET

    trial = Trial("island", 31, STATIC_BUDGET, POST_BUDGET)
    problem = NAMED["island"]
    init = stream(trial, "static", 0).random((POPULATION, len(problem.stations)))
    _, memory, _ = _phase(trial, "static", "reference", problem, init, archive_fn=route_archives)
    lo, hi = problem.bounds.T
    for stage, norm, closed in [("before",memory[0],False), ("closed",memory[0],True),
                                ("both",memory[1],True)]:
        ys = (1-norm)*lo + norm*hi
        world = blocked_island() if closed else problem
        valid = world.metrics(ys)["feasible"]
        assert valid.sum() == {"before":100,"closed":0,"both":1}[stage]
        svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 600 400">',
               '<rect width="600" height="400" fill="#eaf1f1"/>']
        for j,(x,y,radius) in enumerate(world.obstacles):
            fill = "#deb19c" if j else "#9bb0b7"
            svg.append(f'<circle cx="{50*x}" cy="{400-50*y}" r="{50*radius}" fill="{fill}"/>'
                       f'<circle cx="{50*x}" cy="{400-50*y}" r="{50*(radius+.35)}" '
                       'fill="none" stroke="#607883" stroke-dasharray="7 6" stroke-width="2"/>')
        for path in problem.waypoints(ys)[::-1]:
            high = path[3,1]>4.2
            line = " ".join(f"{50*x:.3f},{400-50*y:.3f}" for x,y in path)
            svg.append(f'<polyline points="{line}" fill="none" stroke="{TEAL if high else RUST}" '
                       f'stroke-width="{6 if high else 4}" opacity="{1 if high else .18}"/>')
        for x,label in ((30,'А'),(570,'Б')):
            svg.append(f'<circle cx="{x}" cy="200" r="18" fill="{INK}"/>'
                       f'<text x="{x}" y="208" font-family="Arial" font-size="24" text-anchor="middle" fill="white">{label}</text>')
        if closed:
            svg.append(f'<path d="M288 265l24 24m0-24l-24 24" stroke="{INK}" stroke-width="6"/>')
        (ASSETS/f"archive-{stage}.svg").write_text("".join(svg)+"</svg>\n", encoding="utf-8")



def backup_routes():
    """Draw the actual 100 stored paths in the demo before the new disk is added."""
    data = (ASSETS.parent / "demo/replays.js").read_text(encoding="utf-8")
    runs = json.loads(data.removeprefix("window.REPLAYS = ").rstrip(";\n"))
    trial = next(run for run in runs if run["id"] == "backup" and run["seed"] == 31)
    frame = trial["phases"][1]["gsais"][0]
    routes = NAMED["island"].waypoints(frame["points"])
    cx, cy, r = NAMED["island"].obstacles[0]
    center = trial["xs"].index(cx) + 1
    above = routes[:, center, 1] > cy
    if len(routes) != 100 or above.sum() != 1 or frame["feasible"] != 1:
        raise ValueError("Unexpected archive for Reference, trial 31")
    fig, axis = plt.subplots(figsize=(5.5, 3.95))
    margin = trial["robotRadius"] + trial["margin"]
    axis.add_patch(Circle((cx, cy), r, fc="#d2dada", ec=GRAY))
    axis.add_patch(Circle((cx, cy), r+margin, fc="none", ec=GRAY, ls="--"))
    for route in routes[~above]:
        axis.plot(*route.T, color=RUST, lw=1.5, alpha=.19)
    axis.plot(*routes[above][0].T, color=TEAL, lw=2.6, marker="o", markersize=4)
    axis.scatter(*routes[0, [0, -1]].T, color=INK, s=35, zorder=4)
    axis.text(cx, 7.35, "1 путь сверху", color=TEAL, ha="center", va="center", weight="bold")
    axis.text(cx, 1.05, "99 путей снизу", color=RUST, ha="center", va="center", weight="bold")
    axis.set(xlim=(0, 12), ylim=(0, 8), aspect="equal", xlabel="x, м", ylabel="y, м")
    axis.set_xticks([0, 3, 6, 9, 12])
    axis.set_yticks([0, 2, 4, 6, 8])
    for spine in axis.spines.values():
        spine.set_color("#92a5ad")
    fig.subplots_adjust(left=.13, right=.97, top=.96, bottom=.18)
    _save(fig, ASSETS / "talk-reserve.svg")
    plt.close(fig)


def closure(examples=False):
    paths = {r["phase"]: r for r in read("planning/grid.csv") if r["map"] == "island"}
    panels = [(NAMED["island"], paths["static"], "До перекрытия"),
              (blocked_island(), paths["closed"], "После перекрытия")]
    if examples:
        runs = {r["trial"]: r for r in read("planning/runs.csv")
                if r["map"] == "island" and r["phase"] == "warm" and r["method"] == "reference"}
        panels = [(blocked_island(), runs[n], f"Запуск {n}") for n in ("1", "0")]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.95))
    for ax, (problem, row, title) in zip(axes, panels):
        route = problem.waypoints(np.fromstring(row["waypoint_y"], sep=" "))
        valid = bool(problem.metrics(route[1:-1, 1])["feasible"])
        for i, (cx, cy, r) in enumerate(problem.obstacles):
            color = RUST if i else "#60747e"
            ax.add_patch(Circle((cx, cy), r, fc="#edc0a3" if i else "#d2dada", ec=color, lw=1.4))
            ax.add_patch(Circle((cx, cy), r+problem.robot_radius+problem.safety_margin,
                                fc="none", ec=color, ls="--", lw=1.4))
        ax.plot(*route.T, color=TEAL if valid else RUST, lw=2.8, marker="o", markersize=5,
                ls="-" if valid else "--")
        ax.scatter(*route[[0,-1]].T, color=INK, s=42, zorder=4)
        ax.set(xlim=(0, 12), ylim=(0, 8), aspect="equal", xlabel="x, м", ylabel="y, м")
        status = f'{float(row["length"]):.3f} м'.replace(".", ",") if valid else "путь недопустим"
        ax.set_title(f"{title}   ·   {status}", fontsize=15, color=INK, fontweight="semibold")
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
        for spine in ax.spines.values():
            spine.set_color("#92a5ad")
    fig.subplots_adjust(left=.05, right=.99, top=.86, bottom=.18, wspace=.12)
    _save(fig, ASSETS / ("talk-examples.svg" if examples else "talk-closure.svg"))
    plt.close(fig)


if __name__ == "__main__":
    with plt.rc_context({"svg.hashsalt": "gsais-talk", "font.size": 13, "text.color": INK,
                         "axes.labelcolor": INK, "axes.titlecolor": INK,
                         "xtick.color": GRAY, "ytick.color": GRAY}):
        role_density()
        version_comparison()
        island()
        graph()
        scaling()
        convergence()
        map_differences()
        gates()
        backup_routes()
        archive_steps()
        closure()
        closure(examples=True)
