"""Whole-simulator checks: the promises the AI parts will rely on."""
import math

import pytest

from sim.patrol import ScriptedPatrol
from sim.simulator import Simulator
from sim.types import Command, Observation, SearchRecord


def run(seed, hours, controlled=True, map_seed=None):
    sim = Simulator(seed, map_seed)
    patrol, drones = ScriptedPatrol(sim.world), sim.fleet.states()
    results, truths = [], []
    for _ in range(int(hours * 360)):
        r = sim.step(patrol.commands(drones) if controlled else ())
        drones = r.drones
        results.append(r)
        truths.append(sim.truth())
    return sim, results, truths


@pytest.fixture(scope="module")
def runs():
    return [run(seed, 6) for seed in range(6)]


def test_same_seed_gives_the_same_run():
    assert run(5, 1)[1:] == run(5, 1)[1:]


def test_drones_never_change_the_tiger_or_ambient_reports():
    _, with_drones, truth_a = run(2, 6)
    _, without, truth_b = run(2, 6, controlled=False)
    assert truth_a == truth_b
    def ambient(rs): return [o for r in rs for o in r.observations if o.kind != "thermal"]
    assert ambient(with_drones) == ambient(without)


def test_safe_distance_always_holds(runs):
    for sim, results, truths in runs:
        limit = sim.cfg.drone.min_tiger_distance_m
        for r, tiger in zip(results, truths):
            for d in r.drones:
                if d.airborne:
                    assert math.dist((d.x, d.y, d.altitude), (tiger.x, tiger.y, 0)) >= limit


def test_no_airborne_drone_runs_flat(runs):
    for _, results, _ in runs:
        assert min(d.battery_min for r in results for d in r.drones if d.airborne) > 0


def test_results_carry_no_truth(runs):
    allowed = {"kind", "source", "t_seen", "t_reported", "x", "y", "sigma_m", "confidence", "heading"}
    assert set(Observation.__dataclass_fields__) == allowed
    for _, results, truths in runs:
        for r, tiger in zip(results, truths):
            assert all(o.t_reported <= r.t and o.t_seen <= o.t_reported for o in r.observations)
            assert all((o.x, o.y) != (tiger.x, tiger.y) for o in r.observations)
            assert all(isinstance(s, SearchRecord) for s in r.searches)


def test_searches_mostly_find_nothing_but_are_still_recorded(runs):
    looks = [s for _, rs, _ in runs for r in rs for s in r.searches]
    assert len(looks) > 1000
    assert sum(s.detected for s in looks) / len(looks) < 0.2


def test_officer_recall_wins_over_the_controller():
    sim = Simulator(1)
    go = Command("D1", "goto", sim.world.width / 2, sim.world.height / 2)
    for _ in range(12):
        sim.step([go])
    assert sim.fleet.states()[0].airborne
    sim.recall("D1")
    for _ in range(120):
        r = sim.step([go])
    assert not r.drones[0].airborne and r.drones[0].recalled
    sim.release("D1")
    for _ in range(360):
        r = sim.step([go])
    assert not r.drones[0].recalled
