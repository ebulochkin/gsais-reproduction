"""Generate the five GSAIS reference-study figures from saved trial data."""

import argparse
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

from experiments.report import COLORS, NAMES, PANELS, _read, _save

SIZE = (11.6, 4.3)
INK = "#172936"
TEAL = COLORS["gsais"]
BLUE = COLORS["de"]
RUST = COLORS["ga"]
METHODS = {
    "reference": ("Reference", TEAL, "-", "o"),
    "modified": ("Modified", "#785484", "--", "^"),
    "ga": ("GA", RUST, "-", "s"),
    "de": ("DE", BLUE, ":", "D"),
    "jde": ("jDE", "#9b7400", "-.", "v"),
    "uniform": ("Случайный поиск", "#69727b", (0, (5, 2)), "P"),
}
VARIANTS = {
    "single": "Одна группа",
    "no_interaction": "Без поправок",
    "no_exchange": "Без обмена элит",
    "no_local": "Без локальных проб",
    "random_roles": "Случайные роли",
    "blx": "Только BLX",
    "gaussian": "Только Гаусс",
    "modified": "Modified",
}
PARAMETERS = {
    "radius_0.35": "0,35", "radius_0.75": "0,75", "radius_0.90": "0,90",
    "alpha_0.05": "0,05", "alpha_0.75": "0,75",
    "gamma_0.05": "0,05", "gamma_0.75": "0,75",
}
TITLES = {case: f"F{fid} · {NAMES[case]}" for case, fid in zip(PANELS, (2, 8, 9))}


def style_axis(axis):
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color("#aebdbc")
    axis.set_axisbelow(True)
    axis.grid(axis="y", color="#dce4e4", lw=0.8)
    axis.tick_params(length=3, pad=3)
    axis.yaxis.set_major_locator(MaxNLocator(nbins=3))


def panel_grid():
    figure, axes = plt.subplots(2, 3, figsize=SIZE)
    for column, case in enumerate(PANELS):
        axes[0, column].set_title(TITLES[case], loc="left", fontweight="semibold")
    for axis in axes.flat:
        style_axis(axis)
    figure.subplots_adjust(left=0.088, right=0.982, top=0.91, bottom=0.22, wspace=0.25, hspace=0.38)
    return figure, axes


def finish_grid(figure, methods, output, markers=False):
    items = [Line2D([], [], lw=2, color=color, linestyle=style, label=label,
                    marker=marker if markers else None, markersize=5)
             for name, (label, color, style, marker) in METHODS.items() if name in methods]
    figure.legend(handles=items, loc="lower center", ncol=len(items), frameon=False,
                  handlelength=2.1, handletextpad=0.45, columnspacing=1.6, borderaxespad=0.2)
    _save(figure, output)
    plt.close(figure)


def as_logs(axis, values, *, horizontal=False):
    """Transform quantiles of actual errors; show exact zero on a dedicated tick."""
    values = np.asarray(values)
    if np.any(values < 0) or not np.all(np.isfinite(values)):
        raise ValueError("expected finite nonnegative errors")
    if np.all(values > 0):
        return np.log10(values)
    set_ticks = axis.set_xticks if horizontal else axis.set_yticks
    positive = values[values > 0]
    if not len(positive):
        set_ticks([0], labels=["−∞"])
        return np.zeros_like(values)
    logs = np.log10(positive)
    start, end = np.floor(logs.min()), np.ceil(logs.max())
    zero_level = start - max(1, (end - start) / 3)
    ticks = np.unique([zero_level, start, end])
    set_ticks(ticks, labels=["−∞", *(f"{value:g}" for value in ticks[1:])])
    result = np.full(values.shape, zero_level)
    result[values > 0] = logs
    return result


def trajectories(data, output, diversity=False):
    groups = defaultdict(lambda: defaultdict(list))
    for row in data:
        if row["suite"] != "main" or row["case"] not in PANELS:
            continue
        key = (row["case"], int(row["dimension"]), row["method"])
        if int(row["nfe"]) >= 100 and (not diversity or row["groups"]):
            groups[key][int(row["nfe"])].append(row)

    figure, axes = panel_grid()
    methods = ("reference", "modified", "ga") if diversity else tuple(METHODS)
    for column, case in enumerate(PANELS):
        for i, axis in enumerate(axes[:, column]):
            dimension = 100 if diversity else (30, 100)[i]
            field = ("groups", "diversity")[i] if diversity else "best"
            selected = methods[:2] if field == "groups" else methods
            curves = []
            for method in selected:
                by_nfe = groups[case, dimension, method]
                if not by_nfe:
                    raise ValueError(f"missing trajectory: {case}, d={dimension}, {method}")
                steps = sorted(by_nfe)
                samples = [[float(r[field]) for r in by_nfe[step]] for step in steps]
                curves.append(np.quantile(samples, (0.25, 0.5, 0.75), axis=1))
            if field == "best":
                curves = as_logs(axis, curves)
            for method, (q1, middle, q3) in zip(selected, curves):
                _, color, style, _ = METHODS[method]
                x = np.asarray(sorted(groups[case, dimension, method])) / 1000
                axis.plot(x, middle, color=color, linestyle=style, lw=1.85,
                          zorder=4 if method == "reference" else 3)
                axis.fill_between(x, q1, q3, color=color, lw=0, alpha=0.11)
            if field == "groups":
                axis.yaxis.set_major_locator(MaxNLocator(nbins=3, integer=True))
            if diversity:
                axis.set_ylim(bottom=0)
            axis.set_xticks(np.arange(0, 11, 2))
            if not column:
                if diversity:
                    axis.set_ylabel("Число групп" if i == 0 else "Радиус RMS")
                else:
                    axis.set_ylabel(f"d = {dimension}\n" + r"$\log_{10}(f-f^*)$")
    caption = "Число оценок функции, тыс."
    if diversity:
        caption += "   ·   d = 100"
    figure.text(0.535, 0.089, caption, ha="center")
    finish_grid(figure, methods, output)


def scaling(runs, output):
    dimensions = (10, 30, 50, 100)
    budgets = (5000, 10000, 25000, 50000)
    methods = ("reference", "modified", "ga", "de", "jde")
    groups = defaultdict(dict)
    for row in runs:
        if row["case"] not in PANELS or row["method"] not in methods:
            continue
        if row["suite"] not in ("main", "scale", "budget"):
            continue
        key = (row["case"], row["method"], int(row["dimension"]), int(row["budget"]))
        trial = int(row["trial"])
        if trial in groups[key]:
            raise ValueError(f"duplicate trial {trial}: {key}")
        groups[key][trial] = float(row["best"])

    figure, axes = panel_grid()
    for column, case in enumerate(PANELS):
        for i, axis in enumerate(axes[:, column]):
            series = []
            for method in methods:
                if i == 0:
                    series.append([np.median(list(groups[case, method, d, 10000].values()))
                                   for d in dimensions])
                else:
                    # Use the long-budget trial IDs also at 10k, a subset of the main runs.
                    trials = groups[case, method, 100, budgets[0]].keys()
                    series.append([np.median([groups[case, method, 100, b][t] for t in trials])
                                   for b in budgets])
            x = np.array(dimensions) if i == 0 else np.array(budgets) / 1000
            for method, medians in zip(methods, as_logs(axis, series)):
                _, color, style, marker = METHODS[method]
                axis.plot(x, medians, color=color, linestyle=style, lw=1.6, marker=marker,
                          markersize=4.8, zorder=4 if method == "reference" else 3)
            axis.set_xticks(x)
            axis.set_xlabel("Размерность" if i == 0 else "Бюджет, тыс. оценок", labelpad=1.5)
            if not column:
                axis.set_ylabel(r"$\log_{10}(f-f^*)$")
    figure.subplots_adjust(left=0.073, bottom=0.235, hspace=0.59)
    finish_grid(figure, methods, output, markers=True)


def ablation(tests, output):
    rows = {(r["case"], r["second"]): r for r in tests if r["suite"] == "ablation"
            and r["first"] == "reference" and int(r["dimension"]) == 100}
    colors = {"wins": TEAL, "ties": "#bbc7c9", "losses": RUST}
    y = np.arange(len(VARIANTS))
    figure, axes = plt.subplots(1, 3, sharey=True, figsize=SIZE)
    for axis, case in zip(axes, PANELS):
        style_axis(axis)
        axis.grid(axis="y", visible=False)
        axis.set_title(TITLES[case], loc="left", fontweight="semibold")
        cases = [rows[case, variant] for variant in VARIANTS]
        width = np.zeros(len(y), dtype=int)
        for field, color in colors.items():
            counts = np.array([int(r[field]) for r in cases])
            axis.barh(y, counts, left=width, height=0.72, color=color)
            for j, count in enumerate(counts):
                if count and count / sum(int(cases[j][field]) for field in colors) >= 0.095:
                    axis.text(width[j] + count / 2, j, str(count), va="center", ha="center",
                              color=INK if field == "ties" else "white", fontsize=10.5)
            width += counts
        if np.any(width != width[0]):
            raise ValueError("different numbers of ablation blocks")
        for j, row in enumerate(cases):
            if float(row["p_holm"]) < 0.05:
                axis.text(1.02, j, "*", fontsize=16, va="center", transform=axis.get_yaxis_transform())
        axis.set_xlim(0, width[0])
        axis.set_xticks(np.unique(np.linspace(0, width[0], 4).round().astype(int)))
        axis.grid(axis="x", color="#dce4e4", lw=0.8)
    axes[0].set_yticks(y, labels=VARIANTS.values())
    axes[0].invert_yaxis()
    items = [Patch(color=color, label=label) for color, label in
             zip(colors.values(), ("Reference лучше", "Ничья", "Вариант лучше"))]
    figure.legend(handles=items, loc="lower center", ncol=3, frameon=False,
                  bbox_to_anchor=(0.5, 0.046))
    figure.text(0.5, 0.026, "Число парных запусков при d = 100. Звёздочка означает p < 0,05 после поправки Холма.",
                fontsize=11, ha="center")
    figure.subplots_adjust(left=0.208, right=0.968, top=0.91, bottom=0.20, wspace=0.17)
    _save(figure, output)
    plt.close(figure)


def sensitivity(summary, output):
    medians = {(r["case"], r["method"]): float(r["median"]) for r in summary
               if r["suite"] == "sensitivity" and int(r["dimension"]) == 100}
    y = np.array([0, 1, 2, 3.6, 4.6, 6.2, 7.2])
    figure, axes = plt.subplots(1, 2, sharex=True, sharey=True, figsize=SIZE)
    ratios = []
    for case in PANELS[:2]:
        default = medians[case, "reference"]
        if not default > 0:
            raise ValueError(f"ratio undefined for {case}: default error is {default}")
        ratios.append([medians[case, method] / default for method in PARAMETERS])
    values = as_logs(axes[0], ratios, horizontal=True)
    for axis, case, series in zip(axes, PANELS, values):
        axis.set_title(TITLES[case] + ", d = 100", loc="left", fontweight="semibold")
        axis.axvline(0, lw=1.2, color=INK)
        axis.grid(axis="x", color="#dce4e4", lw=0.8)
        axis.set_axisbelow(True)
        axis.spines[["top", "right", "left"]].set_visible(False)
        for j, score in enumerate(series):
            color = TEAL if score < 0 else RUST
            axis.hlines(y[j], 0, score, color=color, linewidth=2.4)
            axis.scatter(score, y[j], color=color, s=50, zorder=3)
        axis.set_ylim(y[-1] + 0.6, -0.6)
        for sep in (2.8, 5.4):
            axis.axhline(sep, color="#dce4e4", lw=1)
    if np.min(ratios) > 0:
        axes[0].xaxis.set_major_locator(MaxNLocator(nbins=5))
    labels = [f"{label} = {value}" for label, value in
              zip((r"$α_ε$",) * 3 + ("α",) * 2 + ("γ",) * 2, PARAMETERS.values())]
    axes[0].set_yticks(y, labels=labels)
    figure.text(0.56, 0.101, r"$\log_{10}$ (медианная ошибка варианта / медианная ошибка Reference)", ha="center")
    figure.text(0.56, 0.026, "Левее нуля — меньше ошибка. Исходный множитель радиуса 0,55, α = 0,25, γ = 0,33.",
                fontsize=11, ha="center")
    figure.subplots_adjust(left=0.17, right=0.976, top=0.91, bottom=0.215, wspace=0.1)
    _save(figure, output)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results/reference"))
    parser.add_argument("--assets", type=Path, default=Path("presentation/assets"))
    args = parser.parse_args()
    args.assets.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": ["DejaVu Sans"], "font.size": 11.8, "axes.titlesize": 13,
        "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK, "ytick.color": INK,
        "svg.fonttype": "path", "svg.hashsalt": "gsais-reference",
    })
    dynamics = _read(args.results / "dynamics.csv.gz")
    trajectories(dynamics, args.assets / "ref-convergence.svg")
    trajectories(dynamics, args.assets / "ref-diversity.svg", diversity=True)
    scaling(_read(args.results / "runs.csv"), args.assets / "ref-scaling.svg")
    ablation(_read(args.results / "comparisons.csv"), args.assets / "ref-ablation.svg")
    sensitivity(_read(args.results / "summary.csv"), args.assets / "ref-sensitivity.svg")


if __name__ == "__main__":
    main()
