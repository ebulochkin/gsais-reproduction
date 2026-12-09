"""Refresh the deck's experimental tables from the committed result summaries."""

import csv
from html import escape
from pathlib import Path
import re
from statistics import median


HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
BENCHMARKS = {
    "sphere": "Sphere",
    "schwefel222": "Schwefel 2.22",
    "rastrigin": "Rastrigin",
    "rosenbrock": "Rosenbrock",
    "griewank": "Griewank",
    "sphere_shifted": "Sphere со сдвигом",
}
MAPS = {"island": "Остров", "slalom": "Слалом", "gates": "Ворота"}
METHODS = {"gsais": "GSAIS", "ga": "ГА", "de": "DE", "uniform": "Случайный",
           "grid": "Граф", "no_interaction": "Без взаимодействия",
           "no_cross_species": "Без обмена между видами"}


def read(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def keyed(rows):
    return {(r["domain"], r["case"], int(r["dimension"]), r["method"]): r for r in rows}


def number(value, digits=None):
    if digits is not None:
        return f"{float(value):.{digits}f}".replace(".", ",")
    mantissa, _, exponent = f"{float(value):.3g}".partition("e")
    text = mantissa.replace(".", ",")
    return text if not exponent else f"{text} × 10<sup>{int(exponent)}</sup>"


def table(head, body):
    columns = []
    for index, label in enumerate(head):
        class_attr = ' class="num"' if index else ""
        columns.append(f'<th scope="col"{class_attr}>{escape(label)}</th>')
    header = "".join(columns)
    lines = ['      <div class="table-scroll"><table class="table-tight table-compact">',
             f"        <thead><tr>{header}</tr></thead>", "        <tbody>"]
    for row in body:
        title, *values = row
        values_html = "".join(f'<td class="num">{v}</td>' for v in values)
        lines.append(f'          <tr><th scope="row">{escape(title)}</th>{values_html}</tr>')
    lines.extend(["        </tbody>", "      </table></div>"])
    return "\n" + "\n".join(lines) + "\n      "


def update(html, name, value):
    fragment = rf"(<!-- BEGIN {name} -->).*?(<!-- END {name} -->)"
    result, count = re.subn(fragment, lambda m: m[1] + value + m[2], html, flags=re.S)
    if count != 1:
        raise ValueError(f"expected exactly one marker for {name}")
    return result


def benchmark_table(summary):
    methods = ["gsais", "ga", "de", "uniform"]
    rows = []
    for case, label in BENCHMARKS.items():
        medians = [float(summary["benchmark", case, 100, m]["median"]) for m in methods]
        cells = [f'<strong class="emph">{number(x)}</strong>' if x == min(medians)
                 else number(x) for x in medians]
        rows.append([label, *cells])
    return table(["Функция, d = 100", *(METHODS[m] for m in methods)], rows)


def robot_table(summary):
    methods = ["gsais", "ga", "de", "uniform", "grid"]
    rows = []
    for case, label in MAPS.items():
        by_method = {method: value for (domain, name, _, method), value in summary.items()
                     if domain == "robot" and name == case}
        cells = []
        for method in methods:
            item = by_method[method]
            length = item["median_feasible_length"]
            metric = number(length, 3) if length else "—"
            cells.append(f'{item["feasible"]}/{item["trials"]}<br>{metric}')
        rows.append([label, *cells])
    return table(["Карта", *(METHODS[m] for m in methods)], rows)


def slalom_table():
    trials = {r["method"]: r for r in read(RESULTS / "robot-ablation/summary.csv")}
    corridors = {r["method"]: r["runs"] for r in read(RESULTS / "robot-ablation/corridors.csv")
                 if r["signature"] == "↑↓↑"}
    rows = []
    for method in ("gsais", "no_interaction", "no_cross_species"):
        data = trials[method]
        rows.append([METHODS[method], f'{data["feasible"]}/{data["trials"]}',
                     number(data["median_feasible_length"], 3) if data["median_feasible_length"] else "—",
                     corridors.get(method, "0")])
    return table(["Вариант", "Допустимы", "Длина, м", "Обход ↑↓↑"], rows)


def offset_table():
    summary = {(r["method"], float(r["parameter"])): r
               for r in read(RESULTS / "extended/offset/summary.csv")}
    rows = []
    for offset in sorted({offset for _, offset in summary}):
        cells = []
        for method in ("gsais", "ga"):
            record = summary[method, offset]
            length = record["median_feasible_length"]
            value = number(length, 3) if length else "—"
            cells.append(f'{value} м<br>{record["valid_paths"]}/{record["repeats"]}')
        rows.append([number(offset), *cells])
    return table(["Добавка b к стоимости", "GSAIS", "ГА"], rows)


def objectives_table():
    points = {"F1": ("zero", "все 0"), "F6": ("cancel_pair", "1, −1, далее 0"),
              "F7": ("ones", "все 1"), "F10": ("shifted_minimum", "все 100")}
    records = {(r["function_id"], r["point_id"]): r
               for r in read(RESULTS / "author-objectives.csv") if r["dimension"] == "100"}
    rows = []
    for function, (point_id, description) in points.items():
        record = records[function, point_id]
        columns = ("table11_literal", "canonical_reference", "public_octave")
        rows.append([f"{function} · {description}", *(number(record[c]) for c in columns)])
    return table(["Функция и точка", "Таблица 11", "Каноническая формула", "MATLAB-архив"], rows)


def runtime_table():
    data = [r for r in read(RESULTS / "author-runtime.csv") if r["stop"] == "seconds"]
    rows = []
    for function in (2, 9):
        entries = [r for r in data if int(r["function_id"]) == function]
        calls, quality = [], []
        for seconds in (10, 25):
            batch = [r for r in entries if float(r["budget"]) == seconds]
            calls.append(number(median(int(r["evaluations"]) for r in batch), 0))
            quality.append(number(median(float(r["best_seen"]) for r in batch)))
        rows.append([f"F{function}, d = 100", *calls, *quality])
    return table(["Функция", "Оценок за 10 с", "Оценок за 25 с",
                  "Ошибка за 10 с", "Ошибка за 25 с"], rows)


def main():
    summary = keyed(read(RESULTS / "summary.csv"))
    tests = [r for r in read(RESULTS / "comparisons.csv") if r["family"] == "benchmark"]
    ga = [r for r in tests if r["comparison"] == "ga"]
    differential = [r for r in tests if r["comparison"] == "de"]
    ga_wins = sum(int(r["losses"]) for r in ga)
    ga_pairs = sum(int(r[k]) for r in ga for k in ("losses", "wins", "ties"))
    de_wins = sum(float(r["p_holm"]) < .05 and int(r["wins"]) > int(r["losses"])
                  for r in differential)
    benchmark_finding = (f"На всех размерностях ГА выигрывает у GSAIS в {ga_wins}/{ga_pairs} пар. "
                         f"У GSAIS меньше ошибка, чем у DE, в {de_wins} из {len(differential)} случаев "
                         "по парному тесту знаков с поправкой Холма.")
    robot_tests = read(RESULTS / "robot-ablation/comparisons.csv")
    comparison_strings = []
    for row in robot_tests:
        wins = int(row["wins"])
        total = sum(int(row[key]) for key in ("wins", "losses", "ties"))
        competitor = escape(METHODS[row["comparison"]].lower())
        p_value = number(row["p_holm"], 4)
        comparison_strings.append(
            f"{wins}/{total} против варианта «{competitor}» "
            f"(<i>p</i><sub>Холм</sub> = {p_value})"
        )
    slalom_finding = ("Доли побед полной версии по штрафной цели: "
                      + " и ".join(comparison_strings) + ".")
    path = HERE / "index.html"
    html = path.read_text(encoding="utf-8")
    for marker, value in {
        "benchmark-table": benchmark_table(summary), "benchmark-finding": benchmark_finding,
        "robot-table": robot_table(summary), "slalom-table": slalom_table(), "slalom-finding": slalom_finding,
        "offset-table": offset_table(), "objectives-table": objectives_table(),
        "runtime-table": runtime_table(),
    }.items():
        html = update(html, marker, value)
    path.write_text(html, encoding="utf-8")


if __name__ == "__main__":
    main()
