import math

import numpy as np
import pytest

from sim.config import SimConfig, TigerConfig
from sim.tiger import Tiger, activity
from sim.world import generate_world

HOURS, DT = 12, 10.0


def walk(seed, map_seed=None, cfg=TigerConfig(), hours=HOURS):
    world = generate_world(seed if map_seed is None else map_seed)
    tiger = Tiger(world, cfg, np.random.default_rng(seed))
    path = [tiger.state()]
    for i in range(int(hours * 3600 / DT)):
        path.append(tiger.step(DT, (17 + (i + 1) * DT / 3600) % 24))
    return world, path


@pytest.fixture(scope="module")
def walks():
    return [walk(seed) for seed in range(10)]


def test_same_seed_same_path_and_different_seed_differs():
    a, b, c = walk(3, 1, hours=2)[1], walk(3, 1, hours=2)[1], walk(4, 1, hours=2)[1]
    assert a == b
    assert a != c


def test_stays_on_map_and_out_of_the_guarded_base(walks):
    for world, path in walks:
        for s in path:
            assert world.in_bounds(s.x, s.y)
            assert math.dist((s.x, s.y), world.base) >= world.base_guard_radius


def test_never_faster_than_a_trot(walks):
    for _, path in walks:
        for a, b in zip(path, path[1:]):
            assert math.dist((a.x, a.y), (b.x, b.y)) <= TigerConfig().trot_speed * DT + 1e-6


def test_fence_is_only_crossed_at_gaps_when_leaping_is_off():
    crossings = 0
    for seed in range(8):
        world, path = walk(seed, cfg=TigerConfig(fence_leap_chance=0.0))
        for a, b in zip(path, path[1:]):
            if world.crosses_fence(a.x, a.y, b.x, b.y):
                crossings += 1
                assert world.near_gap(b.x, b.y)
    print("crossings", crossings)


def test_it_roams_rests_and_actually_goes_somewhere(walks):
    modes = {s.mode for _, path in walks for s in path}
    assert {"roam", "rest", "water"} <= modes
    ranges = [max(math.dist((s.x, s.y), w.enclosure) for s in p) for w, p in walks]
    assert np.median(ranges) > 800          # not stuck near the enclosure


def test_mostly_keeps_away_from_people(walks):
    """Compared with how much of the map is near people, it should be there far less."""
    near = np.mean([w.dist_people[w.cell(s.x, s.y)] < 200 for w, p in walks for s in p])
    area = np.mean([(w.dist_people < 200).mean() for w, _ in walks])
    assert near < area / 2


def test_hidden_only_under_cover(walks):
    hidden = [w.canopy_at(s.x, s.y) for w, p in walks for s in p if s.hidden]
    assert hidden and min(hidden) >= 0.3


def test_activity_peaks_at_dusk():
    assert activity(18.5) > activity(23) > activity(13)


def test_retreats_from_people_in_daylight():
    moved_away = 0
    for seed in range(10):
        world = generate_world(seed)
        tiger = Tiger(world, TigerConfig(), np.random.default_rng(seed))
        v = world.villages[0]
        # start just outside the village, on the side facing the map centre
        angle = math.atan2(world.height / 2 - v.y, world.width / 2 - v.x)
        r = v.radius + 60
        tiger.x, tiger.y = v.x + r * math.cos(angle), v.y + r * math.sin(angle)
        start = world.dist_people[world.cell(tiger.x, tiger.y)]
        assert tiger.step(DT, 12.0).mode == "retreat"
        for _ in range(60):
            s = tiger.step(DT, 12.0)
        moved_away += world.dist_people[world.cell(s.x, s.y)] > start
    assert moved_away >= 7
