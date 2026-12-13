"""Refresh the offline seminar deck from the final data files."""

import csv
from html import escape
from pathlib import Path
import re


HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
CASES = {
    "sphere": "F2 Sphere", "sum_squares": "F3 Sum Squares", "schwefel222": "F5 Schwefel 2.22",
    "rastrigin": "F8 Rastrigin", "rosenbrock": "F9 Rosenbrock", "ackley": "F11 Ackley",
}
METHODS = {"reference": "Reference", "modified": "Modified", "ga": "GA",
           "de": "DE", "jde": "jDE", "uniform": "Случайный"}
ROBOT = ("reference", "modified", "ga")


def read(path):
    with (RESULTS / path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def number(value, digits=None):
    if value == "":
        return "—"
    if digits is not None:
        return f"{float(value):.{digits}f}".replace(".", ",")
    mantissa, _, exponent = f"{float(value):.3g}".partition("e")
    text = mantissa.replace(".", ",")
    return text if not exponent else f"{text} × 10<sup>{int(exponent)}</sup>"


def table(head, body):
    columns = []
    for index, label in enumerate(head):
        class_attr = ' class="num"' if index else ""
        columns.append(f'<th{class_attr} scope="col">{escape(label)}</th>')
    header = "".join(columns)
    lines = ['<div class="table-scroll"><table class="table-tight table-compact">',
             f"<thead><tr>{header}</tr></thead>", "<tbody>"]
    for row in body:
        title, *values = row
        values_html = "".join(f'<td class="num">{v}</td>' for v in values)
        lines.append(f'<tr><th scope="row">{escape(title)}</th>{values_html}</tr>')
    lines.extend(["</tbody>", "</table></div>"])
    return "\n" + "\n".join(lines) + "\n"


def update(html, name, value):
    fragment = rf"(<!-- BEGIN {name} -->).*?(<!-- END {name} -->)"
    result, count = re.subn(fragment, lambda m: m[1] + value + m[2], html, flags=re.S)
    if count != 1:
        raise ValueError(f"expected exactly one marker for {name}")
    return result


def benchmark_table(summary, dim):
    rows = []
    for case, label in CASES.items():
        scores = [float(summary["main", case, dim, method]["median"]) for method in METHODS]
        cells = [f'<strong class="emph">{number(value)}</strong>' if value == min(scores)
                 else number(value) for value in scores]
        rows.append([label, *cells])
    return table([f"Функция, d = {dim}", *METHODS.values()], rows)


def parity_table():
    records = {r["case"]: r for r in read("reference/parity.csv") if r["dimension"] == "100"}
    rows = []
    for name, label in CASES.items():
        record = records[name]
        rows.append([label, *(number(record[k]) for k in ("octave_median", "reference_median", "ga_median")),
                     f'{record["reference_wins"]}/{record["trials"]}', number(record["p_holm"])])
    return table(["Функция", "Octave", "Reference", "GA", "Reference лучше Octave", "p Холма"], rows)


def group_table(summary, tests):
    rows = []
    for case in ("sphere", "rastrigin", "rosenbrock"):
        statistics = next(r for r in tests if r["suite"] == "ablation" and r["case"] == case
                          and r["second"] == "single")
        values = [number(summary["ablation", case, 100, m]["median"]) for m in ("reference", "single")]
        rows.append([CASES[case], *values, f'{statistics["wins"]}/30', number(statistics["p_holm"])])
    return table(["Медиана, d = 100", "Reference", "Одна группа", "Победы Reference", "p Холма"], rows)


def map_table(planning, grid, maps):
    rows = []
    for name, label in maps.items():
        cells = []
        for method in ROBOT:
            row = planning[name, "static", method]
            cells.append(f'{row["feasible"]}/{row["trials"]}<br/>{number(row["median_length"], 3)}')
        rows.append([label, *cells, number(grid[name], 3)])
    heading = "Ширина прохода" if "gap50" in maps else "Карта"
    return table([heading, *(METHODS[m] for m in ROBOT), "Граф, м"], rows)


def holdout_table(planning):
    rows = []
    for method in ROBOT:
        r = planning["holdout", "static", method]
        rows.append([METHODS[method], f'{r["feasible"]}/{r["trials"]}',
                     number(r["capped_first_fe_mean"], 1), number(r["median_length"], 3),
                     number(r["median_ms"], 1)])
    return table(["Метод", "Допустимы", "До пути, оценок в среднем", "Медиана, м", "Время, мс"], rows)


def recovery_table(planning):
    rows = []
    for method in ROBOT:
        warm = planning["island", "warm", method]
        fresh = planning["island", "restart", method]
        rows.append([METHODS[method], f'{warm["blocked"]}/{warm["trials"]}',
                     f'{warm["feasible"]}/{warm["trials"]}', f'{fresh["feasible"]}/{fresh["trials"]}',
                     number(warm["capped_first_fe_mean"], 1), number(fresh["capped_first_fe_mean"], 1)])
    return table(["Метод", "Перекрыто", "Архив", "Новый старт",
                  "Оценок с архивом", "С нуля"], rows)


def backup_table():
    data = {(r["method"], r["policy"]): r for r in read("planning/archive-summary.csv")}
    rows = []
    for method in ROBOT:
        cells = [METHODS[method]]
        for policy in ("warm", "diverse", "restart"):
            record = data[method, policy]
            cells.append(f'{record["feasible"]}/{record["trials"]}')
        kept = data[method, "diverse"]
        cells.append(f'{kept["valid_at_100"]}/{kept["trials"]}')
        rows.append(cells)
    return table(["Метод", "100 лучших", "Оба обхода", "С нуля", "Оба обхода к 100-й оценке"], rows)


def prior_results():
    comparison = [r for r in read("author-comparisons.csv") if r["family"] == "benchmark"
                  and r["first"] == "matlab" and r["second"] == "ga"]
    wins = sum(int(r["wins"]) for r in comparison)
    total = sum(int(r["trials"]) for r in comparison)
    paired = (f'<p class="small quiet">Слева от единицы ошибка ниже, чем у GA. '
              f'Код авторов в Octave выиграл у GA {wins} из {total} пар. '
              'Оранжевым показана первая реконструкция по формулам статьи.</p>')
    first = [r for r in read("comparisons.csv") if r["family"] == "benchmark" and r["comparison"] == "ga"]
    wins = sum(int(r["losses"]) for r in first)
    total = sum(int(r[k]) for r in first for k in ("wins", "losses", "ties"))
    label = (f'<p class="small quiet">В первой серии GA выиграл {wins} из {total} пар у нашей '
             'ранней реализации. Одиночные точки шума там мутировали отдельно. '
             'При сплошном шуме скрещивание исчезало.</p>')
    values = {(r["case"], r["method"]): r["median"] for r in read("summary.csv")
              if r["dimension"] == "100" and r["domain"] == "benchmark"}
    rows = [[CASES[k], *(number(values[k, m]) for m in ("gsais", "ga", "de"))]
            for k in ("sphere", "schwefel222", "rastrigin", "rosenbrock")]
    return paired, label, table(["Примеры при d = 100", "Первая версия", "GA", "DE"], rows)


def count_improvements(tests, suite, other):
    matched = [r for r in tests if r["suite"] == suite and r["second"] == other]
    return sum(int(r["wins"]) > int(r["losses"]) and float(r["p_holm"]) < 0.05 for r in matched)


def main():
    summary = {(r["suite"], r["case"], int(r["dimension"]), r["method"]): r
               for r in read("reference/summary.csv") if r["budget"] == "10000"}
    tests = read("reference/comparisons.csv")
    planning = {(r["map"], r["phase"], r["method"]): r for r in read("planning/summary.csv")}
    grid = {r["map"]: r["length"] for r in read("planning/grid.csv") if r["phase"] == "static"}
    map_tests = read("planning/comparisons.csv")
    holdout = next(r for r in map_tests if r["family"] == "holdout" and r["metric"] == "best"
                   and r["first"] == "reference" and r["second"] == "ga")
    paired, legacy, old_table = prior_results()
    ga_pairs = [r for r in tests if r["suite"] == "main" and r["second"] == "ga"]
    victories = sum(int(r["wins"]) for r in ga_pairs)
    pairs = sum(int(r[k]) for r in ga_pairs for k in ("wins", "losses", "ties"))
    narrow = next(r for r in map_tests if r["map"] == "gap50" and r["metric"] == "best"
                  and r["first"] == "reference" and r["second"] == "ga")
    gap = (float(planning["gap50", "static", "ga"]["median_length"])
           - float(planning["gap50", "static", "reference"]["median_length"]))
    gate_finding = (f'<p class="callout small">В проходе 0,50 м разность медиан GA и Reference равна '
                    f'{number(100 * gap, 1)} см. Победы Reference по штрафной стоимости — '
                    f'{narrow["wins"]}/30.</p>')
    reference_ms = number(planning["holdout", "static", "reference"]["median_ms"], 1)
    ga_ms = number(planning["holdout", "static", "ga"]["median_ms"], 1)
    stages = read("reference/stages.csv")
    stage_note = (f'Разбиения и отбор групп совпали с Octave на {len(stages)} снимках. '
                  'Для первых 12 стартов сравниваем и конечную ошибку.')
    ga = count_improvements(tests, "main", "ga")
    modified = count_improvements(tests, "main", "modified")
    mutation_pairs = [r for r in tests if r["suite"] == "main" and r["budget"] == "10000"
                      and r["first"] == "reference" and r["second"] == "modified"]
    if not mutation_pairs:
        raise ValueError("No paired Reference and Modified runs at 10,000 evaluations")
    mutation_wins = sum(int(r["wins"]) for r in mutation_pairs)
    mutation_total = sum(int(r[k]) for r in mutation_pairs for k in ("wins", "losses", "ties"))
    mutation_result = (f'В нашем эксперименте Reference дал меньшую ошибку, чем Modified, '
                       f'<strong>в {mutation_wins} из {mutation_total} пар запусков</strong>. '
                       'На каждый запуск мы дали 10 000 оценок функции.')
    single = count_improvements(tests, "ablation", "single")
    roles = count_improvements(tests, "ablation", "no_interaction")
    warm = planning["island", "warm", "reference"]
    fresh = planning["island", "restart", "reference"]
    benchmark_result = (f'<p class="callout small">С учётом обеих размерностей Reference обходит GA '
                        f'в {victories} из {pairs} пар. Преимущество перед Modified подтверждается в {modified} из 12 постановок после поправки Холма.</p>')
    ablation = (f'<p class="small quiet">У Reference преимущество перед режимом без поправок стоимости '
                f'в {roles} из 3 постановок по тесту знаков с поправкой Холма. По 30 парных стартов, d = 100.</p>')
    holdout_result = (f'<p class="small quiet">При неудаче учитываем 5 001 оценку. Справа сравниваем '
                      f'медиану парных разностей по трём стартам на карту. Reference выиграл у GA на {holdout["wins"]} картах '
                      f'из 30, <i>p</i><sub>Холм</sub> = {number(holdout["p_holm"])}. Медиана времени — {reference_ms} мс у Reference и {ga_ms} мс у GA.</p>')
    hits = [int(r["first_fe"]) for r in read("planning/runs.csv")
            if r["map"] == "island" and r["phase"] == "warm"
            and r["method"] == "reference" and r["first_fe"]]
    kept = sum(hit == 1 for hit in hits)
    archive = sum(1 < hit <= 100 for hit in hits)
    reserve = sum(100 < hit <= 110 for hit in hits)
    later = sum(hit > 110 for hit in hits)
    recovery_result = (
        f'<p class="small quiet">С архивом у Reference {len(hits)}/{warm["trials"]} успехов. '
        f'Прежний путь сохранился в {kept} случаях, другие пути архива дали {archive}, '
        f'случайный резерв — {reserve}, дальнейший поиск — {later}. '
        f'С новой популяцией успешны {fresh["feasible"]}/{fresh["trials"]} запусков.</p>'
    )
    difference = float(holdout["median_difference"])
    delta_caption = f'Медианная разность длин Reference и GA равна {number(1000 * difference, 1)} мм.'
    if any(planning["holdout", "static", m]["trials"] != planning["holdout", "static", m]["feasible"]
           for m in ("reference", "ga")):
        delta_caption = f'Медианная разность штрафных стоимостей равна {number(difference)}.'
    conclusions = f"""<dl class="definition">
<dt>Качество</dt><dd>При 10 000 оценок преимущество Reference перед GA подтверждается в {ga} из 12 постановок.</dd>
<dt>Виды</dt><dd>С теми же операторами Reference превосходит режим с одной группой в {single} из 3 постановок после поправки Холма.</dd>
<dt>Робот</dt><dd>Reference выиграл на {holdout["wins"]} из 30 новых карт. {delta_caption} После перекрытия помогло сохранение разных обходов.</dd>
</dl>"""
    markers = {
        "mutation-result": mutation_result,
        "stage-check": stage_note, "paired-finding": paired, "main-bench": benchmark_table(summary, 100),
        "main-tests": benchmark_result, "small-bench": benchmark_table(summary, 30),
        "parity-table": parity_table(), "single-table": group_table(summary, tests),
        "ablation-note": ablation,
        "gate-note": gate_finding, "named-table": map_table(planning, grid, {"gap50": "0,50 м", "gap80": "0,80 м", "gap110": "1,10 м"}),
        "anchors-table": map_table(planning, grid, {"island": "Остров", "slalom": "Слалом",
                                                    "gates": "Ворота", "corridors": "Три коридора"}),
        "holdout-table": holdout_table(planning), "holdout-note": holdout_result,
        "recovery-table": recovery_table(planning), "recovery-note": recovery_result,
        "backup-table": backup_table(),
        "legacy-text": legacy, "legacy-table": old_table, "conclusions": conclusions,
    }
    path = HERE / "index.html"
    html = path.read_text(encoding="utf-8")
    for marker, value in markers.items():
        html = update(html, marker, value)
    path.write_text(html, encoding="utf-8")


if __name__ == "__main__":
    main()
