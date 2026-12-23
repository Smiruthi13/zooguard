"""Does the AI swarm hold contact better than simple rules?

    python -m ai.evaluate_swarm --split dev|test [--runs N] [--workers 6] [--out PATH]

Every method faces the same tiger on the same map, because drones never affect
the tiger. "Contact held" is the share of time the tiger was really detected by
a drone within the last 10 minutes (false alarms do not count).
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from sim.config import SensorConfig, SimConfig
from sim.patrol import ScriptedPatrol
from sim.simulator import Simulator

from .allocator import SwarmAllocator
from .estimator import LocationEstimator
from .evaluate import DEV_SEEDS, TEST_SEEDS, ChaseLast, LastSighting, bootstrap_interval

METHODS = ("AI swarm", "Chase last sighting", "Fixed roles")
HOURS = 6
# How strongly trees hide the tiger from a heat camera. This is an assumption,
# so we report all three. "Dense" is the simulator's normal setting.
CANOPY = {"dense": SensorConfig().thermal_canopy_loss, "medium": 2.0, "light": 1.0}


def run_one(job):
    seed, method, hours, canopy = job
    sensor = SensorConfig(thermal_canopy_loss=CANOPY[canopy])
    sim = Simulator(seed, cfg=SimConfig(sensor=sensor))
    steps = round(hours * 3600 / sim.cfg.dt)
    estimator = allocator = sighting = None
    if method == "AI swarm":
        estimator = LocationEstimator(sim.world, seed, sensor_cfg=sensor, start_hour=sim.cfg.start_hour)
        allocator = SwarmAllocator(sim.world, sim.fleet.minutes_to_land, seed)
    elif method == "Chase last sighting":
        sighting = LastSighting(sim.world, trusted_only=True)
        controller = ChaseLast(sim.world, sighting, seed)
    else:
        controller = ScriptedPatrol(sim.world)

    commands, last, held, gap, longest, first, airborne = [], None, 0, 0.0, 0.0, None, 0
    for _ in range(steps):
        scored = len(sim._sensors.truth_log)
        result = sim.step(commands)
        if allocator:
            estimator.update(result)
            commands = allocator.commands(result, estimator)
        else:
            if sighting:
                sighting.update(result.observations)
            commands = controller.commands(result.drones)
        # scoring only: was any drone sighting in this step genuine?
        if any(real and obs.kind == "thermal" for obs, real in sim._sensors.truth_log[scored:]):
            last, first = result.t, first or result.t
        gap = result.t - (last or 0.0)
        longest = max(longest, gap)
        held += last is not None and gap <= 600
        airborne += sum(d.airborne for d in result.drones)
    return {"seed": seed, "method": method, "canopy": canopy, "held": held / steps, "longest": longest / 60,
            "first": (first or hours * 3600) / 60, "airborne": airborne / steps}


def run_all(seeds, workers, hours=HOURS):
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"      # one maths thread per worker process
    jobs = [(s, m, hours, c) for c in CANOPY for m in METHODS for s in seeds]
    with ProcessPoolExecutor(workers) as pool:
        return list(pool.map(run_one, jobs, chunksize=1))


def table(rows, canopy):
    by = {m: sorted((r for r in rows if r["method"] == m and r["canopy"] == canopy), key=lambda r: r["seed"])
          for m in METHODS}
    def col(m, k): return np.array([r[k] for r in by[m]])
    normal = " (the simulator's normal setting)" if canopy == "dense" else ""
    lines = [f"## Canopy: {canopy}{normal}", "",
             "| Method | Contact held | First contact, median (min) | Longest gap, mean (min) | Drones in the air, mean |",
             "|---|---|---|---|---|"]
    for m in METHODS:
        lines.append(f"| {m} | {col(m, 'held').mean():.1%} | {np.median(col(m, 'first')):.0f} | "
                     f"{col(m, 'longest').mean():.0f} | {col(m, 'airborne').mean():.1f} |")
    lines += ["", "Difference in contact held, search by search (percentage points):", ""]
    for m in METHODS[1:]:
        diff = 100 * (col("AI swarm", "held") - col(m, "held"))
        low, high = bootstrap_interval(diff)
        words = "better" if low > 0 else "WORSE" if high < 0 else "no clear difference"
        lines.append(f"- AI swarm versus {m.lower()}: {diff.mean():+.1f} (95% interval {low:+.1f} to {high:+.1f}), "
                     f"ahead in {int((diff > 0).sum())} of {len(diff)} searches: **{words}**.")
    return lines + [""]


def report(rows, split, seeds):
    lines = ["# Swarm allocator evaluation - SIMULATED DATA", "",
             "Map, tiger, sensors and drones are all simulated. This is not real incident data.", "",
             f"- Split: {split}, seeds {seeds[0]} to {seeds[-1]} ({len(seeds)} searches of {HOURS} hours each)",
             "- Contact held: share of time a drone had really detected the tiger within the last 10 minutes.",
             "- Times to first contact and longest gaps are capped at the length of the search.",
             "- How well heat cameras see through trees is an assumption, so three levels are shown.", ""]
    for canopy in CANOPY:
        lines += table(rows, canopy)
    lines += ["## Limitations", "",
              "- The AI knows how the simulated sensors behave; real sensors would be less predictable.",
              "- The tiger ignores drones, and weather, wind and radio range are not modelled.",
              "- Settings were chosen on the development maps only.", ""]
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description="Compare swarm controllers (simulated data).")
    p.add_argument("--split", choices=("dev", "test"), default="dev")
    p.add_argument("--runs", type=int)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--out")
    a = p.parse_args()
    seeds = (DEV_SEEDS if a.split == "dev" else TEST_SEEDS)[:a.runs]
    text = report(run_all(seeds, a.workers), a.split, seeds)
    print(text)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
