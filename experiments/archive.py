"""Exploratory route-memory control using fresh trials on the same closure map."""

from collections import defaultdict
from pathlib import Path

import numpy as np

from experiments.planning import (
    METHODS, POPULATION, STATIC_BUDGET, POST_BUDGET, Trial, _archive, _phase, stream,
)
from experiments.report import _write, holm, sign_test
from gsais.scenarios import NAMED, blocked_island, signatures


def route_archives(points, costs, bounds):
    """Keep the best representative of each observed bypass before filling by cost."""
    ordinary = _archive(points, costs, bounds)
    before = NAMED["island"]
    feasible = np.flatnonzero(before.metrics(points)["feasible"])
    order = feasible[np.argsort(costs[feasible], kind="stable")]
    if not len(order):
        return ordinary, ordinary, 0
    _, distinct = np.unique(signatures(before, points[order]), axis=0, return_index=True)
    representatives = points[order[np.sort(distinct)]]
    representatives = np.clip((representatives - bounds[:, 0]) / np.ptp(bounds, axis=1), 0, 1)
    pool = np.vstack((representatives, ordinary))
    _, unique = np.unique(pool, axis=0, return_index=True)
    return ordinary, pool[np.sort(unique)[:POPULATION]], len(distinct)


def run():
    before, after = NAMED["island"], blocked_island()
    rows = []
    for trial_id in range(30, 60):
        trial = Trial("island", trial_id, STATIC_BUDGET, POST_BUDGET)
        shape = (POPULATION, len(before.stations))
        initial = stream(trial, "static", 0).random(shape)
        fresh = stream(trial, "restart", 0).random(shape)
        for method in METHODS:
            old, memory, _ = _phase(trial, "static", method, before, initial, archive_fn=route_archives)
            point = np.fromstring(old["waypoint_y"], sep=" ")
            blocked = int(old["feasible"] and not after.metrics(point)["feasible"])
            warm, diverse, classes = memory
            for policy, population in (("warm", warm), ("diverse", diverse), ("restart", fresh)):
                row, _, _ = _phase(trial, policy, method, after, population)
                row["incumbent_blocked"] = blocked
                row["original_length"] = old["length"]
                row["original_best"] = old["best"]
                row["original_waypoint_y"] = old["waypoint_y"]
                row["old_feasible_classes"] = classes
                row["length_change"] = row["length"] - old["length"] if row["feasible"] and old["feasible"] else ""
                rows.append(row)
    return rows


def summary(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["method"], row["phase"]].append(row)
    summaries, tests = [], []
    for (method, policy), group in groups.items():
        feasible = [r for r in group if r["feasible"]]
        blocked = [r for r in group if r["incumbent_blocked"]]
        lengths = [r["length_change"] for r in feasible if r["length_change"] != ""]
        summaries.append(dict(method=method, policy=policy, trials=len(group),
                              blocked=len(blocked), restored=sum(r["feasible"] for r in blocked),
                              feasible=len(feasible),
                              valid_at_100=sum(r["first_fe"] <= POPULATION for r in feasible),
                              median_feasible_length=np.median([r["length"] for r in feasible]) if feasible else "",
                              median_length_change=np.median(lengths) if lengths else "",
                              median_ms=np.median([r["elapsed_ms"] for r in group])))
        if policy != "diverse":
            continue
        for other in ("warm", "restart"):
            control = {r["trial"]: r for r in groups[method, other]}
            for metric in ("feasible", "best"):
                direction = -1 if metric == "feasible" else 1
                delta = np.asarray([direction * (r[metric] - control[r["trial"]][metric]) for r in group])
                w, l, t, p = sign_test(delta)
                tests.append(dict(method=method, first=policy, second=other, metric=metric,
                                  wins=w, losses=l, ties=t, p_exact=p))
    for row, value in zip(tests, holm([r["p_exact"] for r in tests])):
        row["p_holm"] = value
    return summaries, tests


if __name__ == "__main__":
    root = Path("results/planning")
    root.mkdir(exist_ok=True, parents=True)
    records = run()
    summaries, tests = summary(records)
    _write(root / "archive-runs.csv", records)
    _write(root / "archive-summary.csv", summaries)
    _write(root / "archive-comparisons.csv", tests)
