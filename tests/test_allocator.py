import math

import pytest

from ai.allocator import AllocatorConfig, SwarmAllocator
from ai.estimator import EstimatorConfig, LocationEstimator
from sim.simulator import Simulator
from sim.types import Observation


def system(seed, **options):
    sim = Simulator(seed)
    est = LocationEstimator(sim.world, seed, EstimatorConfig(particles=800))
    return sim, est, SwarmAllocator(sim.world, sim.fleet.minutes_to_land, seed, AllocatorConfig(**options))


def fly(sim, est, alloc, steps, each=lambda r: None):
    commands = []
    for _ in range(steps):
        r = sim.step(commands)
        est.update(r)
        commands = alloc.commands(r, est)
        each(r)
    return r


@pytest.fixture(scope="module")
def flown():
    """Two hours on a map, noting everything the allocator did."""
    sim, est, alloc = system(1004)
    history = []
    fly(sim, est, alloc, 720, lambda r: history.append((r, alloc.situation, alloc.assignments, sim.truth())))
    return sim, history


def test_same_seed_same_decisions():
    out = []
    for _ in range(2):
        sim, est, alloc = system(3)
        fly(sim, est, alloc, 60)
        out.append(alloc.assignments)
    assert out[0] == out[1]


def test_every_drone_always_has_a_role_and_a_reason(flown):
    for r, _, assignments, _ in flown[1]:
        assert [a.drone_id for a in assignments] == [d.id for d in r.drones]
        assert all(a.text and a.role for a in assignments)


def test_working_roles_are_never_doubled(flown):
    for _, _, assignments, _ in flown[1]:
        roles = [a.role for a in assignments if a.role != "reserve"]
        assert len(roles) == len(set(roles))


def test_a_drone_stays_in_reserve_at_the_start(flown):
    _, _, assignments, _ = flown[1][5]
    assert sum(a.role == "reserve" for a in assignments) >= 1


def test_safe_distance_and_battery_hold(flown):
    sim, history = flown
    for r, _, _, tiger in history:
        for d in r.drones:
            if d.airborne:
                assert math.dist((d.x, d.y, d.altitude), (tiger.x, tiger.y, 0)) >= sim.cfg.drone.min_tiger_distance_m
                assert d.battery_min > 0


def test_contact_leads_to_a_tracker_close_to_the_tiger(flown):
    gaps = []
    for r, situation, assignments, tiger in flown[1]:
        if situation == "contact":
            for a, d in zip(assignments, r.drones):
                if a.role == "tracker" and a.travel_min < 0.5:
                    gaps.append(math.hypot(d.x - tiger.x, d.y - tiger.y))
    assert len(gaps) > 30
    assert sorted(gaps)[len(gaps) // 2] < 150


def test_the_drone_that_sees_it_becomes_tracker():
    sim, est, alloc = system(5, launch_gap_min=0.0, max_searching=4)
    r = fly(sim, est, alloc, 24)
    flying = [d for d in r.drones if d.status.value == "flying"]
    assert flying
    finder = flying[-1]
    # three clear sightings directly below one drone
    for k in range(3):
        r = sim.step([])
        d = next(d for d in r.drones if d.id == finder.id)
        seen = Observation("camera", finder.id, r.t, r.t, d.x, d.y, 15.0, 0.95)
        r = type(r)(r.t, r.hour, r.drones, (seen,), ())
        est.update(r)
        alloc.commands(r, est)
    assert alloc.situation == "contact"
    assert alloc.roles[finder.id] == "tracker"


def test_officer_recall_is_respected():
    sim, est, alloc = system(6)
    fly(sim, est, alloc, 30)
    sim.recall("D1")
    r = fly(sim, est, alloc, 200)
    assert not r.drones[0].airborne
    assert alloc.roles["D1"] == "reserve"


def test_only_uses_public_information():
    from pathlib import Path
    source = Path("ai/allocator.py").read_text(encoding="utf-8")
    assert ".truth(" not in source and "truth_log" not in source and "_tiger" not in source
