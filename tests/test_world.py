"""Checks that every generated map obeys the simulator's rules."""
import numpy as np
import pytest

from sim.config import MapConfig
from sim.types import Terrain
from sim.world import generate_world

CFG = MapConfig()
SEEDS = range(24)


@pytest.fixture(scope="module")
def worlds():
    return [generate_world(seed, CFG) for seed in SEEDS]


def centres(w):
    rows, cols = w.terrain.shape
    return np.meshgrid((np.arange(cols) + 0.5) * w.cell_m,
                       (np.arange(rows) + 0.5) * w.cell_m)


def regions(mask):
    """Sizes of the 4-connected patches of True cells."""
    left = set(zip(*np.nonzero(mask)))
    sizes = []
    while left:
        stack, size = [left.pop()], 0
        while stack:
            r, c = stack.pop()
            size += 1
            for n in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
                if n in left:
                    left.remove(n)
                    stack.append(n)
        sizes.append(size)
    return sizes


def test_same_seed_same_map():
    a, b = generate_world(7), generate_world(7)
    for name in ("terrain", "canopy", "inside", "dist_water", "dist_people",
                 "dist_trail", "fence_gaps", "cameras"):
        assert np.array_equal(getattr(a, name), getattr(b, name)), name
    assert a.villages == b.villages
    assert (a.enclosure, a.base) == (b.enclosure, b.base)


def test_different_seeds_differ(worlds):
    for a, b in zip(worlds, worlds[1:]):
        assert (a.terrain != b.terrain).mean() > 0.2
        assert (a.inside != b.inside).any()
        assert a.villages != b.villages
        assert not np.array_equal(a.fence_gaps, b.fence_gaps)
        assert not np.array_equal(a.cameras, b.cameras)
    assert len({w.enclosure for w in worlds}) > 20
    assert len({w.base for w in worlds}) > 20


def test_shapes_and_ranges(worlds):
    for w in worlds:
        assert w.terrain.shape == (80, 100) and w.terrain.dtype == np.uint8
        for grid in (w.canopy, w.inside, w.dist_water, w.dist_people, w.dist_trail):
            assert grid.shape == w.terrain.shape
        assert w.inside.dtype == bool
        assert 0 <= w.canopy.min() and w.canopy.max() <= 1


def test_terrain_and_canopy(worlds):
    for w in worlds:
        assert 0.35 <= (w.terrain == Terrain.FOREST).mean() <= 0.60
        for kind in Terrain:
            assert (w.terrain == kind).any(), (w.seed, kind)
        forest = w.canopy[w.terrain == Terrain.FOREST]
        assert forest.mean() > 0.6
        assert 0.2 <= w.canopy[w.terrain == Terrain.SCRUB].mean() <= 0.45
        for kind in (Terrain.OPEN, Terrain.WATER, Terrain.ROAD, Terrain.VILLAGE):
            assert w.canopy[w.terrain == kind].max() <= 0.2


def test_reserve_water_roads(worlds):
    for w in worlds:
        assert len(regions(w.inside)) == 1
        assert not w.inside[0].any() and not w.inside[-1].any()
        assert not w.inside[:, 0].any() and not w.inside[:, -1].any()
        assert not (w.inside & (w.terrain == Terrain.ROAD)).any()
        assert not (w.inside & (w.terrain == Terrain.VILLAGE)).any()
        assert not (~w.inside & (w.terrain == Terrain.TRAIL)).any()
        # ponds: at least two decent patches of water inside the fence
        water = w.inside & (w.terrain == Terrain.WATER)
        assert sum(size >= 6 for size in regions(water)) >= 2
        # some road reaches two opposite edges of the map
        road = w.terrain == Terrain.ROAD
        assert ((road[0].any() and road[-1].any()) or
                (road[:, 0].any() and road[:, -1].any()))


def test_fence_gaps(worlds):
    for w in worlds:
        xx, yy = centres(w)
        land = w.terrain != Terrain.WATER
        assert w.fence_gaps.shape == (CFG.fence_gaps, 2)
        for gx, gy in w.fence_gaps:
            close = np.hypot(xx - gx, yy - gy) <= w.gap_radius
            assert (close & land & w.inside).any()
            assert (close & land & ~w.inside).any()
            # a trail leads up to the gap
            assert (close & (w.terrain == Terrain.TRAIL)).any()
        d = np.hypot(*(w.fence_gaps[:, None] - w.fence_gaps[None]).T)
        assert d[d > 0].min() > 500


def test_villages(worlds):
    for w in worlds:
        assert len(w.villages) == CFG.villages
        assert len({v.name for v in w.villages}) == CFG.villages
        for i, v in enumerate(w.villages):
            assert not w.inside[w.cell(v.x, v.y)]
            assert w.terrain_at(v.x, v.y) == Terrain.VILLAGE
            for u in w.villages[:i]:
                assert np.hypot(u.x - v.x, u.y - v.y) > u.radius + v.radius


def test_enclosure_base_cameras(worlds):
    for w in worlds:
        assert w.inside[w.cell(*w.enclosure)]
        assert w.terrain_at(*w.enclosure) != Terrain.WATER
        assert not w.inside[w.cell(*w.base)]
        assert w.terrain_at(*w.base) not in (Terrain.WATER, Terrain.VILLAGE)
        assert np.hypot(w.base[0] - w.enclosure[0], w.base[1] - w.enclosure[1]) >= 800
        gap_d = np.hypot(*(w.fence_gaps - w.base).T)
        assert gap_d.min() > w.base_guard_radius
        assert w.dist_people[w.cell(*w.base)] == 0

        assert w.cameras.shape == (CFG.cameras, 2)
        for x, y in w.cameras:
            assert w.inside[w.cell(x, y)]
            assert w.terrain_at(x, y) != Terrain.WATER
        d = np.hypot(*(w.cameras[:, None] - w.cameras[None]).T)
        assert d[d > 0].min() >= 250


def test_distance_grids(worlds):
    w = worlds[0]
    xx, yy = centres(w)
    for grid, source in ((w.dist_water, w.terrain == Terrain.WATER),
                         (w.dist_trail, w.terrain == Terrain.TRAIL)):
        assert np.all(grid[source] == 0) and np.all(grid[~source] > 0)
        # check a few cells by brute force
        for r, c in ((0, 0), (40, 50), (79, 99)):
            expected = np.hypot(xx[source] - xx[r, c], yy[source] - yy[r, c]).min()
            assert grid[r, c] == pytest.approx(expected)
