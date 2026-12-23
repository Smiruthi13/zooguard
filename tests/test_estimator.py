"""Tests for the location estimator (particle filter).

Most use a flat, empty, hand-built map so that only one thing changes at a time.
Every seed is fixed. All data here is simulated.
"""
from pathlib import Path

import numpy as np
import pytest

from ai.estimator import EstimatorConfig, LocationEstimator
from sim.types import Observation, SearchRecord, StepResult, Terrain, World
from sim.world import generate_world

SIZE = 4000.0               # metres
MIDDLE = (2000.0, 2000.0)   # where the tiger escaped on the flat map
NIGHT = 22.0                # start hour
SMALL = EstimatorConfig(particles=600, new_dots=60)


def flat_world(canopy=0.0, inside=None):
    shape = (80, 80)
    far = np.full(shape, 3000.0)
    return World(
        seed=0, cell_m=50.0,
        terrain=np.full(shape, int(Terrain.FOREST), dtype=np.uint8),
        canopy=np.full(shape, canopy),
        inside=np.ones(shape, bool) if inside is None else inside,
        dist_water=far, dist_people=far, dist_trail=far, villages=[],
        fence_gaps=np.zeros((0, 2)), gap_radius=100.0, cameras=np.zeros((0, 2)),
        enclosure=MIDDLE, base=(300.0, 300.0), base_guard_radius=200.0)


def make(world=None, seed=1, cfg=SMALL):
    return LocationEstimator(world or flat_world(), seed=seed, cfg=cfg, start_hour=NIGHT)


def step(est, t, observations=(), searches=()):
    est.update(StepResult(t, 0.0, (), tuple(observations), tuple(searches)))


def wait(est, minutes):
    """Let time pass with no evidence at all."""
    step(est, est.t + minutes * 60)


def report(kind, t, x, y, t_reported=None, sigma=15.0, confidence=0.9, heading=None, source="X"):
    return Observation(kind, source, t, t if t_reported is None else t_reported,
                       x, y, sigma, confidence, heading)


def look(t, x, y, detected=False, drone="D1", altitude=80.0):
    return SearchRecord(t, drone, x, y, altitude, 1.5 * altitude, detected)


def share_near(est, x, y, radius):
    """Probability that the tiger is within `radius` metres of a point."""
    return float(est.w[np.hypot(est.dots.x - x, est.dots.y - y) <= radius].sum())


def check_map(est):
    grid = est.probability_map()
    assert grid.shape == est.world.terrain.shape
    assert np.isfinite(grid).all() and (grid >= 0).all()
    assert grid.sum() == pytest.approx(1.0)
    assert est.w.sum() == pytest.approx(1.0)


def busy_run(est, seed=3, minutes=120):
    """Many mixed updates: every kind of report, some late, some false, and looks."""
    rng = np.random.default_rng(seed)
    kinds = ("thermal", "camera", "pugmark", "call", "public")
    for i in range(1, minutes + 1):
        t = i * 60.0
        x, y = rng.uniform(1200, 2800, 2)
        searches = [look(t, x, y)]
        observations = []
        if i % 4 == 0:
            kind = kinds[(i // 4) % len(kinds)]
            ox, oy = rng.uniform(500, 3500, 2)
            t_seen = t if kind in ("thermal", "camera", "call") else max(0.0, t - rng.uniform(0, 3600))
            if kind == "thermal":
                searches.append(look(t, ox, oy, detected=True, drone="D2"))
            observations.append(report(
                kind, t_seen, ox, oy, t_reported=t, confidence=float(rng.uniform(0.2, 0.95)),
                heading=0.5 if kind == "pugmark" else None, source="D2" if kind == "thermal" else "X"))
        step(est, t, observations, searches)
    return est


# ---------- basics ----------

def test_map_is_a_probability_at_start_and_after_many_updates():
    est = make()
    check_map(est)
    for minutes in (30, 60):
        check_map(busy_run(make(), minutes=minutes))


def test_same_seed_same_result():
    a, b = busy_run(make(seed=5), minutes=40), busy_run(make(seed=5), minutes=40)
    np.testing.assert_array_equal(a.probability_map(), b.probability_map())
    assert a.estimate() == b.estimate()
    c = busy_run(make(seed=6), minutes=40)
    assert not np.array_equal(a.probability_map(), c.probability_map())


def test_likely_area_grows_with_share():
    est = make()
    wait(est, 30)
    areas = [est.likely_area(s) for s in (0.3, 0.6, 0.9, 0.99)]
    for small, big in zip(areas, areas[1:]):
        assert small.sum() < big.sum()
        assert (big | ~small).all()             # the bigger area contains the smaller
    assert est.probability_map()[areas[2]].sum() >= 0.9


def test_dots_spread_out_without_evidence():
    est = make()
    spread = [est.estimate().spread_m]
    for _ in range(3):
        wait(est, 20)
        spread.append(est.estimate().spread_m)
    assert spread == sorted(spread)
    assert spread[-1] > 5 * spread[0]


# ---------- sightings ----------

def test_camera_sighting_pulls_probability_close():
    est = make()
    wait(est, 30)
    assert share_near(est, 2500, 2000, 100) < 0.2
    step(est, est.t + 10, [report("camera", est.t + 10, 2500, 2000)])
    # about 0.76 today: a quarter stays spread out in case the camera report is false
    assert share_near(est, 2500, 2000, 100) > 0.7
    assert est.last_seen[1] == "camera"
    check_map(est)


def test_public_report_moves_belief_less_than_camera():
    shares = {}
    for kind in ("camera", "public"):
        est = make()
        wait(est, 30)
        step(est, est.t + 10, [report(kind, est.t + 10, 2500, 2000, sigma=50, confidence=0.4)])
        shares[kind] = share_near(est, 2500, 2000, 150)
    assert shares["public"] < shares["camera"] - 0.2


def test_one_far_weak_thermal_hit_cannot_wipe_out_a_good_track():
    est = make()
    step(est, 10, [report("camera", 10, *MIDDLE)])
    step(est, 20, [report("thermal", 20, 3500, 500, confidence=0.3, source="D1")],
         [look(20, 3500, 500, detected=True)])
    assert share_near(est, *MIDDLE, 200) > 0.9
    assert share_near(est, 3500, 500, 200) < 0.05


def test_repeated_far_camera_sightings_recover_a_lost_track():
    est = make()
    step(est, 10, [report("camera", 10, *MIDDLE)])
    for t in (40, 100, 160):
        step(est, t, [report("camera", t, 3500, 500)])
    assert share_near(est, 3500, 500, 200) > 0.8


def test_pugmark_heading_moves_the_dots_that_way():
    middle_x = {}
    for name, heading in (("east", 0.0), ("west", np.pi)):
        est = make()
        step(est, 10, [report("pugmark", 10, 2500, 2000, heading=heading, sigma=20)])
        wait(est, 10)
        middle_x[name] = float(est.w @ est.dots.x)
        check_map(est)
    assert middle_x["east"] - middle_x["west"] > 200


# ---------- late reports ----------

def test_report_an_hour_late_is_less_precise_than_a_fresh_one():
    spread = {}
    for name, age in (("fresh", 0), ("late", 3600)):
        est = make()
        wait(est, 120)
        now = est.t + 10
        step(est, now, [report("camera", now - age, 2300, 2000, t_reported=now)])
        check_map(est)
        spread[name] = est.estimate().spread_m
    assert spread["late"] > 2 * spread["fresh"]


@pytest.mark.parametrize("kind", ["camera", "pugmark", "public"])
@pytest.mark.parametrize("t_seen", [0.0, 1500.0])
def test_reports_older_than_the_history_are_handled(kind, t_seen):
    est = make(cfg=EstimatorConfig(particles=300, new_dots=40, history_rows=10, rewind_s=600))
    wait(est, 60)                   # history and rewinding now reach back only 10 min
    step(est, 3610, [report(kind, t_seen, *MIDDLE, t_reported=3610, heading=1.0)])
    check_map(est)
    assert np.isfinite(est.past_x).all() and np.isfinite(est.past_y).all()
    wait(est, 5)
    check_map(est)


# ---------- empty searches ----------

def two_groups(canopy, cfg=SMALL):
    """Half the dots at A, half far away at B, then one empty look over A."""
    est = make(flat_world(canopy), cfg=cfg)
    half = len(est.w) // 2
    est.dots.x[:half], est.dots.x[half:] = 1500.0, 3000.0
    step(est, 10, searches=[look(10, 1500, 2000)])     # t < 30 s, so no dot has moved
    return share_near(est, 1500, 2000, 300)   # 300 m: all of group A


def test_empty_look_lowers_probability_much_less_under_thick_canopy():
    open_ground, thick = two_groups(0.0), two_groups(0.9)
    assert open_ground < 0.35                   # was 0.5
    assert 0.45 < thick < 0.5
    assert (0.5 - thick) < 0.2 * (0.5 - open_ground)


def test_empty_searches_can_be_switched_off():
    cfg = EstimatorConfig(particles=600, new_dots=60, use_empty_searches=False)
    assert two_groups(0.0, cfg) == pytest.approx(0.5)


# ---------- the map's limits ----------

def test_dots_stay_on_the_map_and_out_of_the_base_guard_circle():
    world = generate_world(11)
    est = make(world)
    for _ in range(12):
        wait(est, 20)
        x, y = est.dots.x, est.dots.y
        assert (x >= 0).all() and (x < world.width).all()
        assert (y >= 0).all() and (y < world.height).all()
        assert (np.hypot(x - world.base[0], y - world.base[1]) > world.base_guard_radius).all()


def test_report_near_the_base_puts_no_dots_inside_the_guard_circle():
    """The tiger can never be inside the staffed perimeter, even if a report
    (with its position error) lands there."""
    world = flat_world()
    bx, by = world.base
    est = make(world)
    step(est, 10, [report("public", 10, bx + 220, by, sigma=150)])
    inside = np.hypot(est.dots.x - bx, est.dots.y - by) <= world.base_guard_radius
    assert est.w[inside].sum() == pytest.approx(0.0)


def fenced_world_after_three_hours():
    inside = np.zeros((80, 80), bool)
    inside[30:50, 30:50] = True                 # a 1 km square reserve, no gaps
    est = make(flat_world(inside=inside))
    step(est, 10, searches=[look(10, *MIDDLE)])
    for _ in range(9):
        wait(est, 20)
    return est, inside


def test_dots_do_not_cross_the_fence_without_a_gap():
    est, inside = fenced_world_after_three_hours()
    assert est.w[~inside[est.motion.cells(est.dots.x, est.dots.y)]].sum() == 0


def test_probability_map_stays_inside_the_fence_without_a_gap():
    """The map (what people see) is blurred from the dots. The blur should not
    put a noticeable chance across a fence the tiger cannot get through."""
    est, inside = fenced_world_after_three_hours()
    assert est.probability_map()[~inside].sum() < 0.01


# ---------- explanations and honesty ----------

def test_reasons_are_given_newest_first():
    est = make()
    step(est, 60, [report("camera", 60, *MIDDLE, source="CAM-01")])
    step(est, 600, [report("public", 600, 2100, 2000, sigma=150, confidence=0.4)])
    reasons = est.estimate().reasons
    assert [r.t for r in reasons] == [600, 60]
    assert "Public report" in reasons[0].text and "CAM-01" in reasons[1].text


@pytest.mark.parametrize("name", ["motion.py", "estimator.py"])
def test_the_ai_never_looks_at_the_truth(name):
    source = (Path(__file__).parent.parent / "ai" / name).read_text(encoding="utf-8")
    for forbidden in ("truth(", "truth_log", "TigerState", "sim.simulator", "sim.tiger "):
        assert forbidden not in source


def test_works_with_very_few_dots():
    world = generate_world(1)
    est = LocationEstimator(world, 0, EstimatorConfig(particles=60))
    far = Observation("camera", "CAM-01", 10.0, 10.0, world.width / 2, world.height / 2, 15.0, 0.9)
    est.update(StepResult(10.0, 17.0, (), (far,), ()))
    assert abs(est.probability_map().sum() - 1) < 1e-9
