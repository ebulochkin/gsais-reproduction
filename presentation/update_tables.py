"""Refresh the offline seminar deck from the final data files."""

import csv
from html import escape
from pathlib import Path
import re
from statistics import mean, median

if __package__:
    from .robot_views import views
else:
    from robot_views import views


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
    heading = "Просвет" if "gap50" in maps else "Карта"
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


def closure_table(planning, runs):
    rows = [[], [], []]
    for method in ("reference", "ga"):
        warm = planning["island", "warm", method]
        fresh = planning["island", "restart", method]
        blocked = [r for r in runs if r["map"] == "island" and r["phase"] == "warm"
                   and r["method"] == method and r["incumbent_blocked"] == "1"]
        if len(blocked) != int(warm["blocked"]):
            raise ValueError(f"Inconsistent number of blocked paths for {method}")
        restored = sum(r["feasible"] == "1" for r in blocked)
        rows[0].append(f'{warm["feasible"]}/{warm["trials"]}')
        rows[1].append(f'<strong class="emph">{restored}/{len(blocked)}</strong>')
        rows[2].append(f'{fresh["feasible"]}/{fresh["trials"]}')
    return table(["Путь найден", "Reference", "GA"], [
        ["С архивом · все старты", *rows[0]],
        ["С архивом · путь перекрыт", *rows[1]],
        ["С новой популяцией", *rows[2]],
    ])


def backup_table(data, *, detail=False):
    rows = []
    for method in ROBOT:
        warm, diverse = data[method, "warm"], data[method, "diverse"]
        if diverse["valid_at_100"] != diverse["trials"]:
            raise ValueError("Recheck the claim about a feasible path within the first 100 evaluations")
        row = [METHODS[method], f'{warm["feasible"]}/{warm["trials"]}',
               f'{diverse["feasible"]}/{diverse["trials"]}']
        if detail:
            row.append(f'{warm["restored"]}/{warm["blocked"]} → {diverse["restored"]}/{diverse["blocked"]}')
        rows.append(row)
    header = ["Метод", "100 лучших", "Оба обхода"]
    if detail:
        header.append("Восстановлено при блокировке")
    return table(header, rows)


def compact_benchmarks(summary):
    rows = []
    for case, label in CASES.items():
        ref = summary["main", case, 100, "reference"]
        cells = [number(summary["main", case, 100, m]["median"]) for m in ROBOT]
        interval = f'{number(ref["q1"])} – {number(ref["q3"])}'
        rows.append([label, *cells, interval])
    return table(["Функция", "Reference", "Modified", "GA", "Q₁ – Q₃ у Reference"], rows)


def mechanism_table(tests):
    data = {(t["case"], t["second"]): t for t in tests if t["suite"] == "ablation"}
    variants = [("no_interaction", "Без поправок к стоимости"),
                ("gaussian", "Только гауссова мутация"),
                ("random_roles", "Случайные роли"),
                ("no_local", "Без локальных проб")]
    rows = []
    for variant, name in variants:
        cells = [name]
        for case in ("sphere", "rastrigin", "rosenbrock"):
            t = data[case, variant]
            total = sum(int(t[k]) for k in ("wins", "ties", "losses"))
            label = f'{t["wins"]}/{total}'
            if float(t["p_holm"]) < 0.05:
                label = f'<strong class="emph">{label}*</strong>'
            cells.append(label)
        rows.append(cells)
    return table(["Изменение в контроле", "Сфера", "Растригин", "Розенброк"], rows)


def objectives_table():
    records = {(r["function_id"], r["point_id"]): r for r in read("author-objectives.csv")
               if r["dimension"] == "100"}
    rows = []
    for fid, point, desc in (("F1", "zero", "все 0"), ("F6", "cancel_pair", "1, −1, далее 0"),
                             ("F7", "ones", "все 1"), ("F10", "shifted_minimum", "все 100")):
        r = records[fid, point]
        def value(key):
            v = float(r[key])
            return str(int(v)) if v.is_integer() else number(v, 3)
        rows.append([f"{fid}, {desc}", value("table11_literal"), value("public_octave")])
    return table(["Функция и точка", "Формула из таблицы 11", "Функция из архива MATLAB"], rows)


def prior_results():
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
    return label, table(["Примеры при d = 100", "Первая версия", "GA", "DE"], rows)


def count_improvements(tests, suite, other):
    matched = [r for r in tests if r["suite"] == suite and r["second"] == other]
    return sum(int(r["wins"]) > int(r["losses"]) and float(r["p_holm"]) < 0.05 for r in matched)


def rover_results(runs):
    methods = ("reference", "ga")
    data = read("planning/rover-gap50.csv")
    plans = {(r["method"], int(r["trial"])): float(r["length"]) for r in runs
             if r["map"] == "gap50" and r["phase"] == "static" and r["method"] in methods}
    by_id = {(r["method"], int(r["trial"])): r for r in data}
    if len(data) != 60 or len(by_id) != 60 or plans.keys() != by_id.keys():
        raise ValueError("Expected 30 paired traces on the narrow gate map")
    for key, row in by_id.items():
        if float(row["plan_length"]) != plans[key] or row["completed"] != "1" or row["hit"] != "0":
            raise ValueError(f"Check rover run {key} before reporting successful drives")

    def values(field, method):
        return [float(by_id[method, trial][field]) for trial in range(30)]

    def line(label, field, unit, decimals, scale=1):
        return [label, *(number(median(values(field, m)) * scale, decimals) + unit for m in methods)]

    yaw = [values("actual_yaw", m) for m in methods]
    wins = sum(r < g for r, g in zip(*yaw))
    driving = [line("Суммарный поворот", "actual_yaw", "°", 1),
               line("Время проезда", "sim_time", " с", 2)]
    stats = table(["Показатель", "GSAIS", "GA"], [
        *driving,
        line("Пройденный путь", "length", " м", 2),
        line("Макс. отклонение", "max_error", " см", 2, 100),
    ])
    times = [values("sim_time", m) for m in methods]
    faster = sum(r < g for r, g in zip(*times))
    return stats, wins, driving, faster


def main():
    summary = {(r["suite"], r["case"], int(r["dimension"]), r["method"]): r
               for r in read("reference/summary.csv") if r["budget"] == "10000"}
    tests = read("reference/comparisons.csv")
    planning = {(r["map"], r["phase"], r["method"]): r for r in read("planning/summary.csv")}
    grid = {r["map"]: r["length"] for r in read("planning/grid.csv") if r["phase"] == "static"}
    map_tests = read("planning/comparisons.csv")
    holdout = next(r for r in map_tests if r["family"] == "holdout" and r["metric"] == "best"
                   and r["first"] == "reference" and r["second"] == "ga")
    legacy, old_table = prior_results()
    ga_pairs = [r for r in tests if r["suite"] == "main" and r["second"] == "ga"]
    victories = sum(int(r["wins"]) for r in ga_pairs)
    pairs = sum(int(r[k]) for r in ga_pairs for k in ("wins", "losses", "ties"))
    narrow = next(r for r in map_tests if r["map"] == "gap50" and r["metric"] == "best"
                  and r["first"] == "reference" and r["second"] == "ga")
    gap = (float(planning["gap50", "static", "ga"]["median_length"])
           - float(planning["gap50", "static", "reference"]["median_length"]))
    gate_finding = (f'<p class="lead">При просвете 0,50 м у GSAIS {narrow["wins"]} побед из 30 над GA. '
                    f'Разность медиан — {number(100 * gap, 1)} см.</p>')
    reference_ms = number(planning["holdout", "static", "reference"]["median_ms"], 1)
    ga_ms = number(planning["holdout", "static", "ga"]["median_ms"], 1)
    gate_lengths = [number(planning["gap50", "static", m]["median_length"], 3) + " м"
                    for m in ("reference", "ga")]
    stages = read("reference/stages.csv")
    probe = [float(r["best"]) for r in read("author-probe.csv")
             if r["function_id"] == "2" and r["dimension"] == "100"]
    timed_probe = (f'Сфера, <i>d</i> = 100. Средняя ошибка в статье — 1,01 × 10<sup>−23</sup> '
                   f'за 30 запусков. В нашей проверке в Octave — {number(mean(probe), 2)} '
                   f'за {len(probe)} запуска.')
    stage_note = (f'Совпали группы, допуск и квоты на {len(stages)} снимках. '
                  'По четыре снимка первого старта каждой задачи.')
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
    benchmark_result = (f'<p class="lead">При <i>d</i> = 30 и 100 у Reference {victories} побед из {pairs} пар против GA.</p>'
                        f'<p class="small quiet">Преимущество перед GA значимо в {ga} из 12 постановок, '
                        f'перед Modified — в {modified} из 12. Парный тест знаков с поправкой Холма.</p>')
    ablation = (f'<p class="lead">Поправки к стоимости помогли в {roles} из 3 задач. '
                'Они меняют и квоты, и отсев групп по знаку стоимости.</p>')
    holdout_result = (f'<p class="small quiet">На каждой карте — медиана трёх парных разностей длины (GA − GSAIS). '
                      f'<i>p</i> после поправки Холма = {number(holdout["p_holm"])}. '
                      f'Медиана времени поиска у GSAIS {reference_ms} мс, у GA {ga_ms} мс.</p>')
    runs = read("planning/runs.csv")
    archives = {(r["method"], r["policy"]): r for r in read("planning/archive-summary.csv")}
    hits = [int(r["first_fe"]) for r in runs
            if r["map"] == "island" and r["phase"] == "warm"
            and r["method"] == "reference" and r["first_fe"]]
    kept = sum(hit == 1 for hit in hits)
    archive = sum(1 < hit <= 100 for hit in hits)
    reserve = sum(100 < hit <= 110 for hit in hits)
    later = sum(hit > 110 for hit in hits)
    categories = [(kept, "старый путь сохранился"), (archive, "другой путь из архива"),
                  (reserve, "случайный резерв"), (later, "дальнейший поиск")]
    recovery_result = (f'<p class="lead">Источники решений в {len(hits)} успешных запусках из 30</p>'
                        + '<div class="recovery-breakdown">'
                        + ''.join(f'<div><strong>{count}</strong><span>{label}</span></div>'
                                  for count, label in categories) + '</div>')
    difference = float(holdout["median_difference"])
    if any(planning["holdout", "static", m]["trials"] != planning["holdout", "static", m]["feasible"]
           for m in ("reference", "ga")):
        raise ValueError("The length comparison requires feasible paths on all held-out maps")
    rover_table, turns, driving, faster = rover_results(runs)
    routes = table(["Медиана", "GSAIS", "GA", "У GSAIS меньше"], [
        ["Длина пути", *gate_lengths, f'{narrow["wins"]}/30'],
        ["Сумма углов", *driving[0][1:], f'{turns}/30'],
        ["Время проезда", *driving[1][1:], f'{faster}/30'],
    ])
    route_note = f'Разность медиан длины — <b>{number(100 * gap, 1)} см</b>.'
    other_maps = (f'<b>На {holdout["wins"]} из 30 новых карт путь GSAIS короче</b>'
                  f'<span>Медианный выигрыш — {number(-1000 * difference, 1)} мм</span>'
                  f'<span>Поиск — {reference_ms} мс у GSAIS и {ga_ms} мс у GA</span>')
    conclusions = f"""<dl class="definition">
<dt>Реализация</dt><dd>Для всех {len(stages)} проверенных популяций наша реализация на Python и авторская в Octave дали одинаковые группы, отбор видов и квоты.</dd>
<dt>Видообразование</dt><dd>GSAIS выиграл у GA <b>{victories} из {pairs} пар</b>. При тех же операторах эффект разбиения значим на <b>{single} из 3 функций</b>.</dd>
<dt>Маршрут</dt><dd>В воротах суммарный угол поворота был меньше у GSAIS <b>в {turns} из 30 пар</b>. На «Развилке» выигрыш от разделения на виды значим при старте с A*.</dd>
<dt>Архив</dt><dd>На «Острове» все три метода сохранили запасной маршрут <b>в 30 случаях из 30</b>, когда в архиве оставляли оба обхода.</dd>
</dl>"""
    markers = {
        "timed-probe": timed_probe, "stage-check": stage_note,
        "main-bench": compact_benchmarks(summary),
        "detailed-bench": benchmark_table(summary, 100),
        "mechanisms": mechanism_table(tests),
        "objectives-table": objectives_table(),
        "mutation-result": mutation_result,
        "main-tests": benchmark_result, "small-bench": benchmark_table(summary, 30),
        "parity-table": parity_table(), "single-table": group_table(summary, tests),
        "ablation-note": ablation,
        "gate-note": gate_finding, "named-table": map_table(planning, grid, {"gap50": "0,50 м", "gap80": "0,80 м", "gap110": "1,10 м"}),
        "anchors-table": map_table(planning, grid, {"island": "Остров", "slalom": "Слалом",
                                                    "gates": "Ворота", "corridors": "Три коридора"}),
        "holdout-table": holdout_table(planning), "holdout-note": holdout_result,
        "recovery-table": recovery_table(planning), "recovery-note": recovery_result,
        "rover-table": rover_table,
        "rover-note": (f'На пути GSAIS поворот меньше в {turns} парах, время проезда — в {faster}. '
                       'Все 60 заездов прошли без столкновений.'),
        **views(RESULTS / "planning/free", runs, table, number),
        "other-maps": other_maps, "routes-table": routes, "routes-note": route_note,
        "closure-table": closure_table(planning, runs),
        "backup-table": backup_table(archives), "backup-detail": backup_table(archives, detail=True),
        "legacy-text": legacy, "legacy-table": old_table, "conclusions": conclusions,
    }
    path = HERE / "index.html"
    html = path.read_text(encoding="utf-8")
    for marker, value in markers.items():
        html = update(html, marker, value)
    path.write_text(html, encoding="utf-8")


if __name__ == "__main__":
    main()
