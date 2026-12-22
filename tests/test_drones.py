import math
import random

import numpy as np
import pytest

from sim.config import DroneConfig
from sim.drones import DroneFleet
from sim.types import Command, DroneStatus, World

GROUNDED = (DroneStatus.READY, DroneStatus.CHARGING)


def make_world(base=(2500.0, 2000.0)):
    """A flat, empty 5000 x 4000 m forest."""
    shape = (80, 100)
    zeros = np.zeros(shape)
    none = np.zeros((0, 2))
    return World(seed=0, cell_m=50.0, terrain=zeros.astype(np.uint8), canopy=zeros,
                 inside=zeros.astype(bool), dist_water=zeros, dist_people=zeros,
                 dist_trail=zeros, villages=[], fence_gaps=none, gap_radius=0.0,
                 cameras=none, enclosure=base, base=base, base_guard_radius=200.0)


def make_fleet(**settings):
    return DroneFleet(make_world(), DroneConfig(**settings))


def goto(fleet, x=3500.0, y=2000.0, altitude=None, drone="D1"):
    return fleet.command(Command(drone, "goto", x, y, altitude))


def state(fleet, drone="D1"):
    return fleet.states()[int(drone[1:]) - 1]


def run(fleet, seconds, dt=10.0):
    for _ in range(round(seconds / dt)):
        fleet.step(dt)


def test_start():
    states = make_fleet().states()
    assert [s.id for s in states] == ["D1", "D2", "D3", "D4", "D5"]
    for s in states:
        assert (s.x, s.y, s.altitude, s.battery_min) == (2500, 2000, 0, 30)
        assert s.status == DroneStatus.READY and not s.airborne and s.target is None


def test_launch_climbs_then_flies_and_arrives():
    fleet = make_fleet()
    assert goto(fleet)
    assert state(fleet).status == DroneStatus.CLIMBING
    fleet.step(10)                       # 40 of 80 m
    assert (state(fleet).x, state(fleet).altitude) == (2500, 40)
    fleet.step(30)                       # 10 s more climb, 20 s of flight
    assert state(fleet).altitude == 80
    assert state(fleet).x == pytest.approx(2700)
    assert state(fleet).status == DroneStatus.FLYING
    run(fleet, 200)
    assert (state(fleet).x, state(fleet).y) == (3500, 2000)
    assert state(fleet).battery_min == pytest.approx(30 - 240 / 60)


def test_targets_and_altitude_are_clamped():
    fleet = make_fleet()
    assert goto(fleet, -100, 99999, altitude=5)
    x, y = state(fleet).target
    assert x == 0 and 3999 < y < 4000
    run(fleet, 60)
    assert state(fleet).altitude == 50
    goto(fleet, altitude=900)
    run(fleet, 60)
    assert state(fleet).altitude == 120


def test_return_and_land_then_charge():
    fleet = make_fleet()
    goto(fleet)
    run(fleet, 200)
    assert fleet.command(Command("D1", "return"))
    assert state(fleet).status == DroneStatus.RETURNING
    fleet.step(110)                      # 100 s home, 10 s down
    assert state(fleet).status == DroneStatus.LANDING
    assert state(fleet).altitude == pytest.approx(40)
    fleet.step(30)
    s = state(fleet)
    assert (s.x, s.y, s.altitude, s.status) == (2500, 2000, 0, DroneStatus.CHARGING)
    before = s.battery_min
    run(fleet, 60)
    assert state(fleet).battery_min == pytest.approx(before + 0.75)
    run(fleet, 2400)
    assert (state(fleet).battery_min, state(fleet).status) == (30, DroneStatus.READY)


def test_goto_cancels_a_controller_return_and_climbs_first():
    fleet = make_fleet()
    goto(fleet)
    run(fleet, 30)
    fleet.command(Command("D1", "return"))
    run(fleet, 30)                       # home and part way down
    fleet.step(5)
    assert state(fleet).altitude < 50
    assert goto(fleet)
    assert state(fleet).status == DroneStatus.CLIMBING
    fleet.step(5)
    assert state(fleet).x == 2500


def test_lower_goto_during_climb_does_not_jump_down():
    fleet = make_fleet()
    goto(fleet, altitude=120)
    run(fleet, 25, dt=5)                 # at 100 m
    goto(fleet, altitude=50)
    fleet.step(5)
    assert state(fleet).altitude == pytest.approx(80)


@pytest.mark.parametrize("seconds, status", [
    (0, DroneStatus.READY), (10, DroneStatus.CLIMBING), (100, DroneStatus.FLYING),
    ("returning", DroneStatus.RETURNING), ("landing", DroneStatus.LANDING),
    ("charging", DroneStatus.CHARGING),
])
def test_recall_in_every_status_and_release(seconds, status):
    fleet = make_fleet()
    if seconds != 0:
        goto(fleet)
        run(fleet, seconds if isinstance(seconds, int) else 100)
    if seconds in ("returning", "landing", "charging"):
        fleet.command(Command("D1", "return"))
        run(fleet, {"returning": 20, "landing": 80, "charging": 200}[seconds])
    assert state(fleet).status == status

    fleet.recall("D1")
    assert state(fleet).recalled and not goto(fleet)
    assert fleet.command(Command("D1", "return"))
    run(fleet, 300)
    assert state(fleet).status in GROUNDED and state(fleet).recalled
    assert not goto(fleet)
    fleet.release("D1")
    assert not state(fleet).recalled and goto(fleet)


def test_release_in_the_air_keeps_going_home_until_goto():
    fleet = make_fleet()
    goto(fleet)
    run(fleet, 100)
    fleet.recall("D1")
    fleet.release("D1")
    assert state(fleet).status == DroneStatus.RETURNING
    assert goto(fleet) and state(fleet).status == DroneStatus.FLYING


def test_battery_return_cannot_be_cancelled():
    fleet = make_fleet(flight_minutes=10)
    assert goto(fleet, 3000)
    for _ in range(100):
        fleet.step(10)
        if state(fleet).status == DroneStatus.RETURNING:
            break
    assert state(fleet).status == DroneStatus.RETURNING
    assert not goto(fleet)
    fleet.recall("D1")
    fleet.release("D1")
    assert not goto(fleet)
    run(fleet, 200)
    assert state(fleet).status == DroneStatus.CHARGING
    assert 3 <= fleet.landings[0][1] < 3.2


def test_airborne_goto_beyond_reach_is_accepted_and_turned_back():
    fleet = make_fleet(flight_minutes=10)
    goto(fleet, 2600)
    run(fleet, 60)
    assert goto(fleet, 0, 0)             # too far for a launch, fine in the air
    run(fleet, 600, dt=30)
    assert state(fleet).status in GROUNDED
    assert fleet.landings[0][1] >= 3


def test_launch_needs_enough_battery():
    fleet = make_fleet(flight_minutes=10)
    # 10 min = 600 s; reserve 180, on station 120, two climbs 40 -> 1300 m one way
    assert not goto(fleet, 3810)
    assert state(fleet).status == DroneStatus.READY and state(fleet).target is None
    assert goto(fleet, 3790)


def test_charging_drone_may_launch_if_it_can_make_the_trip():
    fleet = make_fleet()
    goto(fleet, 4500)
    run(fleet, 600)
    fleet.command(Command("D1", "return"))
    run(fleet, 260)
    assert state(fleet).status == DroneStatus.CHARGING
    assert goto(fleet, 2600)


def test_bad_input():
    fleet = make_fleet()
    for bad in (math.nan, math.inf, -math.inf):
        for cmd in (Command("D1", "goto", bad, 0), Command("D1", "goto", 0, bad),
                    Command("D1", "goto", 0, 0, bad), Command("D1", "return", bad)):
            with pytest.raises(ValueError):
                fleet.command(cmd)
        with pytest.raises(ValueError):
            fleet.step(bad)
    with pytest.raises(ValueError):
        fleet.step(-1)
    with pytest.raises(ValueError):
        fleet.command(Command("D9", "goto"))
    with pytest.raises(ValueError):
        fleet.command(Command("D1", "dance"))
    with pytest.raises(ValueError):
        fleet.recall("D9")
    with pytest.raises(ValueError):
        fleet.release("D9")
    assert state(fleet).status == DroneStatus.READY


def test_minutes_to_land():
    fleet = make_fleet()
    assert fleet.minutes_to_land(state(fleet)) == 0
    goto(fleet)
    run(fleet, 200)
    estimate = fleet.minutes_to_land(state(fleet))
    assert estimate == pytest.approx((100 + 20) / 60)
    fleet.command(Command("D1", "return"))
    fleet.step(estimate * 60 - 1)
    assert state(fleet).airborne
    fleet.step(1.001)
    assert not state(fleet).airborne


def random_command(rng, fleet):
    drone = f"D{rng.randint(1, 5)}"
    roll = rng.random()
    if roll < 0.03:
        fleet.recall(drone)
    elif roll < 0.10:
        fleet.release(drone)
    elif roll < 0.18:
        fleet.command(Command(drone, "return"))
    else:
        altitude = rng.choice([None, 0.0, 60.0, 120.0, 500.0])
        fleet.command(Command(drone, "goto", rng.uniform(-500, 5500),
                              rng.uniform(-500, 4500), altitude))


@pytest.mark.parametrize("dt", [0.5, 10.0, 30.0])
def test_random_orders_never_break_the_rules(dt):
    landings = 0
    for seed in range(8):
        rng = random.Random(seed)
        # short flights so the battery rule fires often
        flight = rng.choice([8.0, 15.0, 30.0])
        base = rng.choice([(2500.0, 2000.0), (100.0, 100.0)])
        cfg = DroneConfig(flight_minutes=flight, recharge_minutes=10.0)
        fleet = DroneFleet(make_world(base), cfg)
        old = fleet.states()
        for _ in range(int(6000 / dt)):          # 100 minutes
            if rng.random() < min(1.0, dt / 15):
                random_command(rng, fleet)
            fleet.step(dt)
            new = fleet.states()
            for a, b in zip(old, new):
                moved = math.hypot(b.x - a.x, b.y - a.y)
                assert moved <= cfg.cruise_speed * dt + 1e-6
                assert abs(b.altitude - a.altitude) <= cfg.climb_speed * dt + 1e-6
                assert 0 <= b.altitude <= cfg.max_altitude_m + 1e-6
                if (b.x, b.y) != base:      # away from the base: safe height
                    assert b.altitude >= cfg.min_tiger_distance_m - 1e-6
                if dt < 1 and moved > 1e-6:  # also while moving, incl. arriving
                    assert a.altitude >= cfg.min_tiger_distance_m - cfg.climb_speed * dt
                if b.airborne:
                    assert b.battery_min >= cfg.reserve_minutes - 1e-6
            old = new
        assert all(left >= cfg.reserve_minutes for _, left in fleet.landings)
        landings += len(fleet.landings)
    assert landings > 20
