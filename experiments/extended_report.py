"""Generate presentation figures from the extended experiment CSVs."""

import argparse
import csv
from pathlib import Path

import numpy as np

from experiments.extended import EXTENDED_CASES, RATIOS
from experiments.report import _save

TEAL = "#007877"
ORANGE = "#9b491f"
BLUE = "#3559a0"
PURPLE = "#59488f"
INK = "#26333c"
NAMES = {
    "sphere": "Сфера", "rosenbrock": "Розенброк", "sum_squares": "Сумма квадратов",
    "schwefel12": "Швефель 1.2", "ackley": "Экли",
}


def read(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def style(axis):
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="y", alpha=0.2)
    axis.set_axisbelow(True)


def radius_figure(data, output):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    geometry = read(data / "initial-geometry.csv")
    results = read(data / "summary.csv")
    values = {(r["case"], int(r["dimension"]), r["method"], float(r["parameter"])): r
              for r in results}
    dimensions = sorted({int(row["dimension"]) for row in geometry})
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 4.65))
    initial, interaction, sphere, rastrigin = axes.flat
    for radius, color, marker in zip(RATIOS, (INK, ORANGE, TEAL, BLUE), ("o", "s", "^", "D")):
        fractions = [
            np.median([float(row["isolated_share"]) for row in geometry
                       if int(row["dimension"]) == dim and float(row["radius_ratio"]) == radius])
            for dim in dimensions
        ]
        initial.plot(dimensions, fractions, marker=marker, color=color, label=f"{radius:g}")
    initial.set(xscale="log", xlabel="Размерность", ylabel="Доля шума",
                title="50 равномерных стартовых популяций")
    initial.set_xticks(dimensions, labels=dimensions)
    initial.legend(title="Множитель радиуса", frameon=False, loc="upper left", ncol=2, fontsize=9)

    for name, label, color, axis in (("sphere", "Сфера", TEAL, sphere),
                                     ("rastrigin", "Растригин", BLUE, rastrigin)):
        actual = [values[name, 100, "roles", ratio] for ratio in RATIOS]
        interaction.plot(RATIOS, [float(row["multi_cluster_fe_median"]) for row in actual],
                         marker="o", color=color, label=label)
        for mode, line, hue, caption in (("roles", "-", TEAL, "Роли"),
                                         ("none", "--", ORANGE, "Без поправок")):
            subset = [values[name, 100, mode, ratio] for ratio in RATIOS]
            median = np.array([float(row["median"]) for row in subset])
            q1 = np.array([float(row["q1"]) for row in subset])
            q3 = np.array([float(row["q3"]) for row in subset])
            axis.plot(RATIOS, np.maximum(median, 1e-14), linestyle=line, marker="o",
                      color=hue, label=caption)
            axis.fill_between(RATIOS, np.maximum(q1, 1e-14), np.maximum(q3, 1e-14),
                              alpha=0.12, color=hue)
        axis.set(xlabel="Множитель радиуса", ylabel="Финальная ошибка", title=label + ", d = 100")
        if name == "sphere":
            axis.set_yscale("log")
        else:
            axis.yaxis.set_major_locator(MaxNLocator(4))
        axis.legend(frameon=False, fontsize=10)
    interaction.set(xlabel="Множитель радиуса", ylabel="Доля оценок",
                    title="Поколения с ≥ 2 кластерами, d = 100")
    interaction.legend(frameon=False, fontsize=10)
    for axis in (interaction, sphere, rastrigin):
        axis.set_xticks(RATIOS, labels=[f"{x:g}".replace(".", ",") for x in RATIOS])
    for axis in (initial, interaction):
        axis.set_ylim(-0.02, 1.04)
    for axis in axes.flat:
        style(axis)
    fig.subplots_adjust(left=0.085, right=0.985, top=0.93, bottom=0.12, wspace=0.29, hspace=0.68)
    _save(fig, output)
    plt.close(fig)


def adaptive_figure(data, output):
    import matplotlib.pyplot as plt

    rows = read(data / "summary.csv")
    values = {(r["case"], int(r["dimension"]), r["method"]): float(r["median"]) for r in rows}
    keys = list(EXTENDED_CASES)
    y = np.arange(len(keys))
    fig, axis = plt.subplots(figsize=(11.5, 4.25))
    for method, name, color, marker, shift in (
        ("gsais", "GSAIS", TEAL, "o", -0.21), ("de", "DE", BLUE, "s", 0.0),
        ("jde", "jDE", PURPLE, "^", 0.21),
    ):
        scores = [np.log10(max(values[case, d, method], 1e-14)
                           / max(values[case, d, "ga"], 1e-14)) for case, d in keys]
        axis.scatter(scores, y + shift, label=name, color=color, marker=marker, s=39, zorder=3)
    axis.axvline(0, color=INK, linewidth=1.1, label="GA")
    axis.set_yticks(y, labels=[f"{NAMES[case]}, d = {d}" for case, d in keys])
    axis.invert_yaxis()
    axis.set_xlabel("log10(медианная ошибка метода / медианная ошибка GA)")
    axis.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.12))
    style(axis)
    axis.grid(axis="x", alpha=0.2)
    fig.subplots_adjust(left=0.22, right=0.975, top=0.87, bottom=0.17)
    _save(fig, output)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results/extended"))
    parser.add_argument("--assets", type=Path, default=Path("presentation/assets"))
    args = parser.parse_args()
    args.assets.mkdir(parents=True, exist_ok=True)

    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 11, "svg.fonttype": "none", "svg.hashsalt": "gsais-additional",
        "text.color": INK, "axes.labelcolor": INK,
    })
    radius_figure(args.results / "radius", args.assets / "radius-sensitivity.svg")
    adaptive_figure(args.results / "adaptive", args.assets / "adaptive-de.svg")


if __name__ == "__main__":
    main()
