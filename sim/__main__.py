"""Run one simulated search and save a replay:

    python -m sim --seed 7 --hours 3 --out replays/demo.json
"""
import argparse
from collections import Counter

from .patrol import ScriptedPatrol
from .replay import ReplayRecorder
from .simulator import Simulator


def main():
    p = argparse.ArgumentParser(description="ZooGuard simulator (all data simulated)")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--hours", type=float, default=3.0)
    p.add_argument("--out", default="replays/demo.json")
    a = p.parse_args()

    sim = Simulator(a.seed)
    patrol = ScriptedPatrol(sim.world)
    recorder = ReplayRecorder(sim.world, a.seed, sim.cfg.dt, sim.cfg.start_hour)
    seen, drones = Counter(), sim.fleet.states()
    for _ in range(round(a.hours * 3600 / sim.cfg.dt)):
        result = sim.step(patrol.commands(drones))
        drones = result.drones
        seen.update(o.kind for o in result.observations)
        recorder.add(result, sim.truth())
    recorder.save(a.out)
    print(f"SIMULATED run, seed {a.seed}, {a.hours:g} h. Reports: {dict(seen)}. Saved {a.out}")


if __name__ == "__main__":
    main()
