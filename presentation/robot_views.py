"""Data views for the route comparison. Inputs are the two experiment exports."""
import csv
from io import TextIOWrapper
from math import hypot
from statistics import median
from zipfile import ZipFile

TEAL, RUST, BLUE = "#006a67", "#a14b20", "#535b8f"
MAPS = {"snake": "Змейка", "spiral": "Спираль", "fork": "Развилка"}
METHODS = {"reference": "GSAIS", "ga": "GA", "single": "Без видов"}
SPIRAL = ((0, 1.85, 9.3, 2.15), (9, 1.85, 9.3, 5.9),
          (2.5, 5.6, 9.3, 5.9), (2.5, 3.95, 2.8, 5.9))


WALLS = {
    "spiral": SPIRAL,
    "snake": ((0, 2.35, 8, 2.65), (4, 5.35, 12, 5.65)),
    "fork": ((3, 2.45, 7, 2.75), (3, 5.25, 7, 5.55),
             (6.7, 2.45, 7, 5.55), (8.8, 2.5, 9.2, 5.3)),
}


def records(archive, name):
    with ZipFile(archive) as z, z.open(name + ".csv") as data:
        return list(csv.DictReader(TextIOWrapper(data, encoding="utf-8")))


def points(row):
    coord = list(map(float, row["xy"].split()))
    return list(zip(coord[::2], coord[1::2]))


def draw(path, color=TEAL, *, room="spiral", initial=None, arrows=False, alternative=None):
    """Use the same linear scale on both axes. Coordinates are in metres."""
    def xy(x, y):
        return f"{50*x:.2f},{400-50*y:.2f}"

    def line(route):
        return " ".join(xy(x, y) for x, y in route)

    svg = ['<svg viewBox="0 0 600 400" aria-hidden="true">',
           '<rect width="600" height="400" fill="#eaf1f1"/>']
    for t in range(50, 600, 50):
        svg.append(f'<path d="M{t} 0v400 M0 {t}h600" stroke="#d4e0e0"/>')
    if room == "gates":
        for x, y in ((3, 4.5), (6, 3.2), (9, 4.5)):
            for center, r in ((1.5, y-2.1), (6.5, 5.9-y)):
                svg.append(f'<circle cx="{50*x}" cy="{400-center*50}" r="{50*r}" fill="#9bb0b7"/>')
    else:
        for x, y, a, b in WALLS[room]:
            svg.append(f'<rect x="{50*x}" y="{400-50*b}" width="{50*(a-x)}" '
                       f'height="{50*(b-y)}" fill="#405968"/>')
    if initial is not None:
        svg.append(f'<polyline points="{line(initial)}" fill="none" stroke="#607c88" '
                   'stroke-dasharray="10 7" stroke-width="4"/>')
    if alternative is not None:
        svg.append(f'<polyline points="{line(alternative)}" fill="none" stroke="{RUST}" '
                   'stroke-width="6" stroke-linejoin="round"/>')
    svg.append(f'<polyline points="{line(path)}" fill="none" stroke="{color}" '
               f'stroke-width="6" stroke-linejoin="round"/>')
    for x, y in path[1:-1]:
        svg.append(f'<circle cx="{50*x}" cy="{400-50*y}" r="6" fill="{color}"/>')
    if arrows:
        for (x,y),(a,b) in zip(path,path[1:]):
            norm = hypot(a-x,b-y)
            if norm < 1.35:
                continue
            u,v = (a-x)/norm,(b-y)/norm
            h,k = (x+a)/2,(y+b)/2
            triangle = [(h+.25*u,k+.25*v), (h-.15*u-.17*v,k-.15*v+.17*u),
                        (h-.15*u+.17*v,k-.15*v-.17*u)]
            svg.append(f'<polygon points="{line(triangle)}" fill="{color}"/>')
    for (x,y),label in [(path[0],"А"), (path[-1],"Б")]:
        svg.append(f'<circle cx="{50*x}" cy="{400-50*y}" r="19" fill="#172936"/>'
                   f'<text x="{50*x}" y="{408-50*y}" font-size="24" text-anchor="middle" '
                   f'fill="white" font-weight="bold">{label}</text>')
    return "".join(svg) + "</svg>"


def views(folder, runs, table, number):
    original = folder / "results.zip"
    control = folder / "seed-results.zip"
    all_runs = records(control,"runs")
    by_key = {(r["room"],r["setup"],r["method"],int(r["trial"])):r for r in all_runs}
    if len(all_runs) != len(by_key) or len(by_key) != 810:
        raise ValueError("Expected 810 runs with all three initializations")
    s = {(r["room"],r["setup"],r["method"]):r for r in records(control,"summary")}
    grid = {r["room"]:r for r in records(original,"graphs")}
    seeds = records(control,"seeds")
    initial = next(points(r) for r in seeds if r["room"]=="spiral" and r["trial"]=="0")
    checks = records(control,"checkpoints")
    counts = [median(int(r["distinct_after_100"]) for r in checks
                     if r["room"]=="spiral" and r["method"]==m and r["fe"]=="10000")
              for m in METHODS]
    test = {(r["room"],r["first"],r["second"]):r for r in records(control,"comparisons")}
    comparisons = {(r["room"],r["setup"],r["other"]):r for r in records(original,"comparisons")}
    gate = next(r for r in runs if r["map"]=="gap50" and r["method"]=="reference" and r["trial"]=="1")
    gate_y = [4,*map(float,gate["waypoint_y"].split()),4]
    gate_x = [.6,1.8,3,4.2,5.25,6,6.75,7.8,9,10.2,11.4]
    markers = {
        "gates-map": draw(list(zip(gate_x,gate_y)),room="gates",arrows=True),
        "free-map": draw(points(by_key["spiral","cold","reference",6]), arrows=True),
    }
    examples = []
    for name, title in MAPS.items():
        sample = next(by_key[name, "cold", "reference", t] for t in range(30)
                      if by_key[name, "cold", "reference", t]["valid"] == "1")
        hits = [[label, str(s[name,"cold",m]["solved"]) + "/30"] for m,label in METHODS.items()]
        examples.append(
            f'<figure><h3>{title}</h3>{draw(points(sample), room=name, arrows=True)}'
            + table(["Метод", "Путь найден"], hits) + '</figure>')
    markers["maze-cases"] = '<div class="maze-plans">' + "".join(examples) + '</div>'

    markers["fork-map"] = draw(
        points(by_key["fork", "cold", "reference", 0]), room="fork",
        alternative=points(by_key["fork", "cold", "ga", 0]))
    rivals = (("ga", "GA"), ("single", "GSAIS без видов"))
    markers["fork-wins"] = table(["Соперник", "С нуля", "С путём A*"], [
        [label, *[comparisons["fork", mode, method]["wins"] + "/30" for mode in ("cold", "seed")]]
        for method, label in rivals])
    adjusted = [float(comparisons["fork", "seed", m]["holm"]) for m, _ in rivals]
    if adjusted[0] != adjusted[1]:
        raise ValueError("Check both adjusted p-values for the fork comparison.")
    markers["fork-sign"] = (f'Для обоих сравнений с начальным путём A* <i>p</i> ≈ {number(adjusted[0],6)} '
                            'после поправки Холма на 12 проверок.')
    markers["fork-lengths"] = (
        f'Путь A* — {number(grid["fork"]["seed"],3)} м. '
        f'Медиана длины у GSAIS — <b>{number(s["fork","seed","reference"]["median"],3)} м</b>, '
        f'у GA — {number(s["fork","seed","ga"]["median"],3)} м.')
    for mode in ("seed", "random"):
        figures = []
        for j, ((m,title),color) in enumerate(zip(METHODS.items(), (TEAL,RUST,BLUE))):
            result = s["spiral",mode,m]
            score = number(result["median"], 3) + " м"
            example = by_key["spiral",mode,m,0]
            panel = draw(points(example), color, initial=initial if mode == "random" else None)
            score = f"Медиана длины <b>{score}</b>"
            if mode == "random":
                count = f"{counts[j]:,.0f}" if counts[j] == int(counts[j]) else f"{counts[j]:,.1f}"
                count = count.replace(",", " ").replace(".", ",")
                score += f'<small>Новых путей (медиана) — {count}</small>'
            figures.append(f'<figure><h3 style="color:{color}">{title}</h3>{panel}'
                           f'<figcaption>{score}</figcaption></figure>')
        markers["spiral-"+mode] = "".join(figures)

    g = test["spiral","random-reference","random-ga"]
    ng = test["spiral","random-reference","random-single"]
    markers["seed-note"] = (
        f'Путь A* удалось сократить в {s["spiral","seed","reference"]["shorter_than_start"]} из 30 запусков GSAIS '
        f'и в {s["spiral","seed","ga"]["shorter_than_start"]} из 30 запусков GA.')
    markers["spiral-note"] = (
        '<b>Победы по длине</b>'
        f'<span>GSAIS и GA <b>{g["wins"]} : {g["losses"]}</b> (p = {number(g["holm"],6)})</span>'
        f'<span>GSAIS и версия без видов <b>{ng["wins"]} : {ng["losses"]}</b> (p = {number(ng["holm"],3)})</span>')
    markers["spiral-counts"] = ('Медиана числа новых допустимых путей на «Спирали» — '
                                f'GSAIS {int(counts[0]):_}, GA {int(counts[1])}, одна группа {number(counts[2],1)}.').replace("_"," ")
    markers["free-table"] = table(["Карта","Старт A*","GSAIS","GA","Без видов","Граф видимости"],[
        [title,number(grid[n]["seed"],3),*[number(s[n,"seed",m]["median"],3) for m in METHODS],
         number(grid[n]["visibility"],3)] for n,title in MAPS.items()])
    markers["free-wins"] = table(["Победы GSAIS",*MAPS.values()], [
        [label,*[comparisons[n,"seed",m]["wins"]+"/30" for n in MAPS]]
        for m,label in (("ga","Против GA"),("single","Против версии без видов"))])
    markers["control-table"] = table(["Карта","До поиска","GSAIS","GA","Без видов","Победы над GA"],[
        [title,number(s[n,"random","reference"]["start_median"],3),
         *[number(s[n,"random",m]["median"],3) for m in METHODS],
         test[n,"random-reference","random-ga"]["wins"]+"/30"] for n,title in MAPS.items()])
    markers["cold-table"] = table(["Путь с нуля",*METHODS.values()], [
        [title,*[s[n,"cold",m]["solved"]+"/30" for m in METHODS]] for n,title in MAPS.items()])
    drives = {(r["method"],int(r["trial"])):r for r in records(original,"motion")
              if r["room"]=="fork" and r["setup"]=="seed"}
    if len(drives)!=60 or any(r["done"]!="1" or r["hit"]!="0" for r in drives.values()):
        raise ValueError("Review results of the 60 drives on fork")
    rows = []
    for metric,label,unit,digits in [("trip","Пробег"," м",2),("seconds","Время проезда"," с",2),("turn","Поворот","°",1)]:
        a,b = [[float(drives[m,t][metric]) for t in range(30)] for m in ("reference","ga")]
        rows.append([label,number(median(a),digits)+unit,number(median(b),digits)+unit,
                     f"{sum(x<y-1e-8 for x,y in zip(a,b))}/30"])
    markers["fork-table"] = table(["Медиана","GSAIS","GA","Меньше у GSAIS"],rows)
    return markers
