"""Does the movement predictor still help on the swarm's own patchy tracks? SIMULATED DATA.

    python -m ai.evaluate_forecast --split dev

Every simulated minute with a forecast is compared with where the tiger really
was 15 minutes later. The rival is "it stays where we think it is now".
"""
import argparse
import math
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from sim.config import SensorConfig, SimConfig
from sim.simulator import Simulator

from .allocator import SwarmAllocator
from .estimator import LocationEstimator
from .evaluate_swarm import CANOPY, DEV_SEEDS, bootstrap_interval
from .forecast import Forecaster
from .predictor import HORIZON_MIN

TEST_SEEDS = range(6000, 6040)       # used nowhere else


HEAD = "| Searches with a forecast | Forecasts | Forecast error (m) | Stay error (m) | Difference (95% interval) |"
RULE = "|---|---|---|---|---|---|"


def run_one(job):
    """Rows of [minute, track length, forecast error, stay error] for one search."""
    seed, canopy, hours = job
    sensor = SensorConfig(thermal_canopy_loss=CANOPY[canopy])
    sim = Simulator(seed, cfg=SimConfig(sensor=sensor))
    estimator = LocationEstimator(sim.world, seed, sensor_cfg=sensor, start_hour=sim.cfg.start_hour)
    allocator = SwarmAllocator(sim.world, sim.fleet.minutes_to_land, seed)
    forecaster = Forecaster(sim.world, sim.cfg.start_hour)
    commands, truth, waiting = [], {}, []
    for _ in range(round((hours * 60 + HORIZON_MIN) * 60 / sim.cfg.dt)):
        result = sim.step(commands)
        estimator.update(result)
        commands = allocator.commands(result, estimator)
        if result.t % 60:
            continue
        minute = round(result.t / 60)
        real = sim.truth()
        truth[minute] = (real.x, real.y)
        e = estimator.estimate()
        guess = forecaster.add_minute(e, result.t)
        if guess and minute <= hours * 60:
            waiting.append((minute, len(forecaster.track) - 1, guess.x, guess.y, e.x, e.y))
    rows = [(m, n, math.dist((x, y), truth[m + HORIZON_MIN]), math.dist((ex, ey), truth[m + HORIZON_MIN]))
            for m, n, x, y, ex, ey in waiting]
    return seed, canopy, rows


def report(results, split, seeds, hours):
    lines = ["# Forecast during a search - SIMULATED DATA", "",
             "Map, tiger, sensors and drones are all simulated. This is not real animal data.", "",
             f"- Split: {split}, seeds {seeds[0]} to {seeds[-1]} ({len(seeds)} searches of {hours:g} hours each)",
             "- Input: the swarm's own estimates, one a minute, while contact is unbroken. Never the true track.",
             "- Error: distance to where the tiger really was 15 minutes later. Averaged per search, then over searches.",
             "- Rival: the tiger stays where the swarm thinks it is now.", "",
             "| Tree cover " + HEAD, RULE]
    def row(name, groups):
        groups = [np.array(g, float) for g in groups if len(g)]
        if len(groups) < 3:
            return f"| {name} | {len(groups)} | too few | - | - | - |"
        model = np.array([g[:, 2].mean() for g in groups])
        stay = np.array([g[:, 3].mean() for g in groups])
        low, high = bootstrap_interval(model - stay)
        return (f"| {name} | {len(groups)} | {sum(map(len, groups))} | {model.mean():.0f} | {stay.mean():.0f} | "
                f"{(model - stay).mean():+.0f} ({low:+.0f} to {high:+.0f}) |")
    for canopy in CANOPY:
        lines.append(row(canopy, [r for _, c, r in results if c == canopy]))
    lines += ["", "By length of unbroken track, all tree cover together (each search and cover level is one group):", "",
              "| Track " + HEAD, RULE]
    for low, high in ((5, 9), (10, 19), (20, 30)):
        lines.append(row(f"{low} to {high} min", [[x for x in r if low <= x[1] <= high] for _, _, r in results]))
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser(description="Score the forecast on the swarm's own tracks (simulated data).")
    p.add_argument("--split", choices=("dev", "test"), default="dev")
    p.add_argument("--runs", type=int)
    p.add_argument("--hours", type=float, default=3)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--out")
    a = p.parse_args()
    seeds = (DEV_SEEDS if a.split == "dev" else TEST_SEEDS)[:a.runs]
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    jobs = [(s, c, a.hours) for c in CANOPY for s in seeds]
    with ProcessPoolExecutor(a.workers) as pool:
        results = list(pool.map(run_one, jobs, chunksize=1))
    text = report(results, a.split, seeds, a.hours)
    print(text)
    if a.out:
        Path(a.out).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
