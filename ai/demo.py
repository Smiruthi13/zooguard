"""Run the full system once and save one file for the dashboard:

    python -m ai.demo --seed 7 --hours 3 --out dashboard/public/demo.json

The file is a normal replay (see sim/replay.py) plus an "ai" part holding what
the AI believed and decided. The true tiger path stays in its own "truth" part.
"""
import argparse
import base64

import numpy as np

from sim.replay import ReplayRecorder
from sim.simulator import Simulator

from .allocator import SwarmAllocator
from .estimator import LocationEstimator
from .forecast import Forecaster

EVERY_S = 30        # save the AI's view this often (simulated seconds)


def pack_map(grid):
    """Shrink the probability map to 2x2 blocks of cells and one byte per block.
    value / 255 * max gives the probability of a block back."""
    small = grid[::2, ::2] + grid[1::2, ::2] + grid[::2, 1::2] + grid[1::2, 1::2]
    top = float(small.max())
    data = np.round(small / top * 255).astype(np.uint8)
    return {"rows": small.shape[0], "cols": small.shape[1], "max": round(top, 6),
            "data": base64.b64encode(data.tobytes()).decode()}


def ai_frame(t, estimator, allocator, new_reasons, forecast):
    e = estimator.estimate()
    def r(v, digits=1): return None if v is None else round(float(v), digits)
    return {
        "t": r(t), "situation": allocator.situation, "village_risk": r(allocator.village_risk, 3),
        "estimate": {"x": r(e.x), "y": r(e.y), "spread_m": r(e.spread_m), "area90_km2": r(e.area90_km2, 2),
                     "last_seen_t": r(e.last_seen_t), "last_seen_kind": e.last_seen_kind,
                     "last_seen_belief": r(e.last_seen_belief, 2)},
        "assignments": [{"drone_id": a.drone_id, "role": a.role, "x": r(a.x), "y": r(a.y), "chance": r(a.chance, 3),
                         "travel_min": r(a.travel_min), "terrain": a.terrain, "text": a.text}
                        for a in allocator.assignments],
        "reasons": [{"t": r(x.t), "text": x.text} for x in new_reasons],
        # where it may be 15 minutes from now; None when there is no unbroken track
        "forecast": forecast and {"x": r(forecast.x), "y": r(forecast.y), "move_chance": r(forecast.move_chance, 2)},
        "map": pack_map(estimator.probability_map()),
    }


def main():
    p = argparse.ArgumentParser(description="ZooGuard full demo run (all data simulated)")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--hours", type=float, default=3.0)
    p.add_argument("--out", default="dashboard/public/demo.json")
    a = p.parse_args()

    sim = Simulator(a.seed)
    estimator = LocationEstimator(sim.world, a.seed, start_hour=sim.cfg.start_hour)
    allocator = SwarmAllocator(sim.world, sim.fleet.minutes_to_land, a.seed)
    forecaster, forecast = Forecaster(sim.world, sim.cfg.start_hour), None
    recorder = ReplayRecorder(sim.world, a.seed, sim.cfg.dt, sim.cfg.start_hour, every=1)
    frames, shown, commands = [], set(), []
    for _ in range(round(a.hours * 3600 / sim.cfg.dt)):
        result = sim.step(commands)
        estimator.update(result)
        commands = allocator.commands(result, estimator)
        recorder.add(result, sim.truth())
        if result.t % 60 == 0:
            forecast = forecaster.add_minute(estimator.estimate(), result.t)
        if not frames or result.t % EVERY_S == 0:
            new = [x for x in estimator.reasons if x not in shown]
            shown.update(new)
            frames.append(ai_frame(result.t, estimator, allocator, new, forecast))
    recorder.save(a.out, extra={"ai": {"every_s": EVERY_S, "frames": frames}})
    print(f"SIMULATED run, seed {a.seed}, {a.hours:g} h, saved to {a.out}")


if __name__ == "__main__":
    main()
