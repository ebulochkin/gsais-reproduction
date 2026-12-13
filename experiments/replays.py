"""Generate offline browser replays from the measured planner and a 2D landscape."""

import csv
import json
from pathlib import Path

import numpy as np

from experiments.archive import route_archives
from experiments.planning import (POPULATION, POST_BUDGET, STATIC_BUDGET, Trial, _phase,
                                  demo_runs, stream)
from gsais.scenarios import NAMED, blocked_island
from gsais.baselines import ga
from gsais.benchmarks import benchmark
from gsais.core import Evaluator
from gsais.reference import ReferenceConfig, _labels, reference

ROOT = Path(__file__).resolve().parents[1]
LANDSCAPE_BUDGET = 5_000


def landscape(trial):
    problem = benchmark("rastrigin", 2)
    seed = (20261213, 850, trial)
    initial = np.random.default_rng((*seed, 0)).random((100, 2))
    phase = {"budget": LANDSCAPE_BUDGET, "obstacles": []}
    for solver, stream in (("ga", 2), ("gsais", 1)):
        rng = np.random.default_rng((*seed, stream))
        ev = Evaluator(problem.objective, problem.bounds, LANDSCAPE_BUDGET)
        frames = []
        last_population = None

        def frame(nfe, points, labels, winner, value):
            return dict(nfe=nfe, points=ev.decode(points).round(5).tolist(), labels=labels.tolist(),
                        best=winner.tolist(), value=float(value), feasible=len(points),
                        diversity=round(float(np.sqrt(np.var(points, axis=0).mean())), 6))

        def record(nfe, points, labels):
            nonlocal last_population
            last_population = points, labels
            if nfe - frames[-1]["nfe"] >= 100:
                frames.append(frame(nfe, points, labels, ev.best_x, ev.best_value))

        x = ev.decode(initial)
        costs = problem.objective(x)
        labels = _labels(x, ReferenceConfig()) if solver == "gsais" else np.zeros(len(x), dtype=int)
        frames.append(frame(len(initial), initial, labels, x[costs.argmin()], costs.min()))
        if solver == "ga":
            ga(ev, rng, len(initial), initial=initial, callback=record)
        else:
            reference(ev, rng, initial=initial, callback=record)
        frames.append(frame(ev.evaluations, *last_population, ev.best_x, ev.best_value))
        phase[solver] = frames
    return dict(kind="landscape", id="rastrigin", title="Растригин · 2D", seed=trial,
                bounds=[-5.12, 5.12, -5.12, 5.12], phases=[phase])


def check_plans(runs):
    with (ROOT / "results/planning/runs.csv").open() as stream:
        measured = {(row["map"], int(row["trial"]), row["phase"], row["method"]): row
                    for row in csv.DictReader(stream)}
    for run in runs:
        for i, phase in enumerate(run["phases"]):
            for solver, method in (("ga", "ga"), ("gsais", "reference")):
                key = (run["id"], run["seed"], "warm" if i else "static", method)
                row = measured[key]
                final = phase[solver][-1]
                if final["nfe"] != int(row["budget"]) or (final["value"] is None) != (row["feasible"] == "0"):
                    raise ValueError(f"replay differs from measurements: {key}")
                if final["best"] is not None:
                    np.testing.assert_allclose(final["best"], np.fromstring(row["waypoint_y"], sep=" "),
                                               rtol=0, atol=1e-9)
                    np.testing.assert_allclose(final["value"], float(row["length"]), rtol=0, atol=1e-8)


def backup_replays(template):
    """Recreate two separate holdout runs with one saved candidate per bypass."""
    before, after = NAMED["island"], blocked_island()
    with (ROOT / "results/planning/archive-runs.csv").open() as stream_file:
        measured = {(int(r["trial"]), r["method"]): r for r in csv.DictReader(stream_file)
                    if r["phase"] == "diverse"}
    for seed in (30, 31):
        trial = Trial("island", seed, STATIC_BUDGET, POST_BUDGET)
        initial = stream(trial, "static", 0).random((POPULATION, len(before.stations)))
        first = dict(obstacles=before.obstacles, budget=STATIC_BUDGET)
        second = dict(obstacles=after.obstacles, budget=POST_BUDGET)
        for method, name in (("ga", "ga"), ("reference", "gsais")):
            old, memory, first[name] = _phase(trial, "static", method, before, initial,
                                               record=True, archive_fn=route_archives)
            current, _, second[name] = _phase(trial, "diverse", method, after, memory[1], record=True)
            record = measured[seed, method]
            for result, key in ((old, "original_waypoint_y"), (current, "waypoint_y")):
                np.testing.assert_allclose(np.fromstring(result["waypoint_y"], sep=" "),
                                           np.fromstring(record[key], sep=" "), rtol=0, atol=1e-9)
        yield dict(template, id="backup", title="Остров · оба обхода", seed=seed, phases=[first, second])


def main():
    runs = demo_runs()
    check_plans(runs)
    island = next(run for run in runs if run["id"] == "island")
    runs.extend(backup_replays(island))
    runs.extend(landscape(trial) for trial in range(2))
    target = ROOT / "presentation/demo/replays.js"
    content = json.dumps(runs, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    target.write_text("window.REPLAYS = " + content + ";\n", encoding="utf-8")
    print(f"Generated {len(runs)} paired replays; planner endpoints match the recorded runs.")


if __name__ == "__main__":
    main()
