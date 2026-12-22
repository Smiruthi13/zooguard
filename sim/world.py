"""Builds a random but repeatable map for the simulator.

Everything here is invented. The same seed always gives the same map, and the
ML code splits training and test data by seed (by map).

The map is built in layers, each painted over the one before:
forest/scrub/open -> stream and ponds -> fence -> trails -> roads -> villages.
Grids are indexed [row, col]; points are (x, y) in metres.
"""
import heapq

import numpy as np

from .config import MapConfig
from .types import Terrain, Village, World

# invented names, not real places
VILLAGE_NAMES = [
    "Amberfield", "Brookmere", "Cedarholm", "Dunhollow", "Elmstead", "Fernby",
    "Glenmoor", "Hazelcross", "Ivywell", "Juniper End", "Kestrel Rise",
    "Larkspur", "Mossford", "Nettlebank", "Oakhurst", "Pinewick",
]
NEIGHBOURS = ((1, 0), (-1, 0), (0, 1), (0, -1))


# ---------- small helpers ----------

def _noise(rng, shape, scale, octaves=3):
    """Smooth random field scaled to 0..1.

    We put random numbers on a coarse lattice and blend smoothly between them.
    Each extra "octave" adds finer detail at half the strength.
    `scale` is the size of the biggest blobs, in cells.
    """
    total = np.zeros(shape)
    for octave in range(octaves):
        step = max(scale / 2 ** octave, 1.0)
        ys, xs = np.arange(shape[0]) / step, np.arange(shape[1]) / step
        lattice = rng.random((int(ys[-1]) + 2, int(xs[-1]) + 2))
        r, c = ys.astype(int), xs.astype(int)
        fy, fx = ys - r, xs - c
        fy, fx = fy * fy * (3 - 2 * fy), fx * fx * (3 - 2 * fx)    # smoothstep
        fy = fy[:, None]
        top = lattice[r][:, c] * (1 - fx) + lattice[r][:, c + 1] * fx
        bottom = lattice[r + 1][:, c] * (1 - fx) + lattice[r + 1][:, c + 1] * fx
        total += (top * (1 - fy) + bottom * fy) / 2 ** octave
    return (total - total.min()) / (total.max() - total.min() + 1e-12)


def _distance(sources, xx, yy):
    """Metres from every cell centre to the nearest True cell in `sources`.

    Done in two passes, which is exact and much faster than trying every pair:
    first the nearest source up or down each column, then, along each row, the
    best column to go across to (Pythagoras: across^2 + up_down^2).
    """
    if not sources.any():   # no such cell: report a distance bigger than the map
        return np.full(xx.shape, float(np.hypot(xx.max(), yy.max())) * 2)
    x, y = xx[0], yy[:, 0]
    up_down = (y[:, None] - y[None, :]) ** 2          # [row, source row]
    column = np.where(sources[None, :, :], up_down[:, :, None], np.inf).min(axis=1)
    across = (x[:, None] - x[None, :]) ** 2           # [col, other col]
    return np.sqrt((column[:, None, :] + across[None, :, :]).min(axis=2))


def _largest_region(mask):
    """Keep only the biggest 4-connected patch of True cells (flood fill)."""
    seen = np.zeros_like(mask)
    best = []
    for start in zip(*np.nonzero(mask)):
        if seen[start]:
            continue
        seen[start] = True
        region = [start]
        for r, c in region:     # the list grows while we walk through it
            for dr, dc in NEIGHBOURS:
                n = (r + dr, c + dc)
                if 0 <= n[0] < mask.shape[0] and 0 <= n[1] < mask.shape[1] \
                        and mask[n] and not seen[n]:
                    seen[n] = True
                    region.append(n)
        if len(region) > len(best):
            best = region
    out = np.zeros_like(mask)
    for cell in best:
        out[cell] = True
    return out


def _next_to(mask):
    """True for cells that have a 4-neighbour in `mask`."""
    p = np.pad(mask, 1)
    return p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]


def _cheapest_path(cost, allowed, start, goals):
    """Dijkstra: cheapest route from `start` to the nearest goal cell."""
    queue = [(0.0, start)]
    best = {start: 0.0}
    came_from = {start: None}
    while queue:
        so_far, cell = heapq.heappop(queue)
        if so_far > best[cell]:
            continue
        if goals[cell]:
            path = []
            while cell is not None:
                path.append(cell)
                cell = came_from[cell]
            return path
        for dr, dc in NEIGHBOURS:
            n = (cell[0] + dr, cell[1] + dc)
            if 0 <= n[0] < cost.shape[0] and 0 <= n[1] < cost.shape[1] and allowed[n]:
                new = so_far + cost[n]
                if new < best.get(n, np.inf):
                    best[n], came_from[n] = new, cell
                    heapq.heappush(queue, (new, n))
    return [start]


def _pick(rng, *masks):
    """Random cell from the first mask that is not empty.

    Callers list their strictest rule first and looser fallbacks after it,
    so no seed can get stuck in a retry loop.
    """
    for mask in masks:
        cells = np.argwhere(mask)
        if len(cells):
            return tuple(int(v) for v in cells[rng.integers(len(cells))])
    raise ValueError("map is too small for this MapConfig")


# ---------- map layers ----------

def _make_fence(rng, xx, yy, cfg):
    """The reserve: a rectangle whose four sides wobble in and out."""
    rows, cols = xx.shape

    def margin(length):
        wobble = _noise(rng, (1, length), 25, 2)[0] - 0.5
        return np.maximum(cfg.fence_margin_m * (1 + 0.6 * wobble), 1.5 * cfg.cell_m)

    left, right = margin(rows)[:, None], margin(rows)[:, None]
    top, bottom = margin(cols)[None, :], margin(cols)[None, :]
    inside = ((xx > left) & (xx < cols * cfg.cell_m - right) &
              (yy > top) & (yy < rows * cfg.cell_m - bottom))
    return _largest_region(inside)


def _add_stream(rng, terrain):
    """A one-cell-wide seasonal stream, with dry crossings every so often."""
    flip = rng.random() < 0.5                 # top-to-bottom or left-to-right
    grid = terrain.T if flip else terrain     # .T is a view, so painting works
    rows, cols = grid.shape
    drift = (_noise(rng, (1, cols), 20, 3)[0] - 0.5) * rows * 0.4
    line = np.clip(rng.uniform(0.3, 0.7) * rows + drift, 0, rows - 1).astype(int)
    previous = line[0]
    crossing = int(rng.integers(12))
    for c, r in enumerate(line):
        if (c + crossing) % 12 >= 2:          # 2 of every 12 columns stay dry
            grid[min(r, previous):max(r, previous) + 1, c] = Terrain.WATER
        previous = r


def _add_ponds(rng, terrain, inside, xx, yy, cfg):
    """Blobby ponds, all inside the fence and spread apart."""
    centres = np.zeros(inside.shape, bool)
    deep = inside & ~_next_to(~inside)
    for _ in range(cfg.ponds):
        apart = _distance(centres, xx, yy)
        cell = _pick(rng, deep & (apart > 700), deep & (apart > 350), deep, inside)
        centres[cell] = True
        dx, dy = xx - xx[cell], yy - yy[cell]
        angle = np.arctan2(dy, dx)
        p1, p2 = rng.uniform(0, 2 * np.pi, 2)
        # a circle whose radius changes with direction gives an irregular shape
        radius = rng.uniform(80, 170) * (1 + 0.25 * np.sin(2 * angle + p1)
                                         + 0.15 * np.sin(3 * angle + p2))
        terrain[inside & (np.hypot(dx, dy) <= radius)] = Terrain.WATER
        terrain[cell] = Terrain.WATER
    return [tuple(int(v) for v in c) for c in np.argwhere(centres)]


def _find_gaps(rng, terrain, inside, xx, yy, cfg):
    """Points on the fence line, between a dry inside cell and a dry outside cell."""
    land = terrain != Terrain.WATER
    points = []
    for r, c in np.argwhere(inside & land):
        for dr, dc in NEIGHBOURS:
            n = (r + dr, c + dc)
            if 0 <= n[0] < inside.shape[0] and 0 <= n[1] < inside.shape[1] \
                    and not inside[n] and land[n]:
                points.append(((xx[r, c] + xx[n]) / 2, (yy[r, c] + yy[n]) / 2))
    points = np.array(points, float).reshape(-1, 2)

    # spread them out: each new gap is picked from the points far from the others
    chosen = []
    nearest = np.full(len(points), np.inf)
    for i in range(min(cfg.fence_gaps, len(points))):
        if i == 0:
            j = rng.integers(len(points))
        else:
            j = rng.choice(np.flatnonzero(nearest >= 0.75 * nearest.max()))
        chosen.append(points[j])
        nearest = np.minimum(nearest, np.hypot(*(points - points[j]).T))
    return np.array(chosen, float).reshape(-1, 2)


def _add_trails(rng, terrain, inside, xx, yy, places):
    """Winding paths that join every place into one network.

    Each place is linked to the nearest part of the network built so far.
    Random step costs make the paths bend; water is very costly, and where a
    path does cross it the water stays (a ford, not a trail).
    """
    cost = 1.0 + 8.0 * _noise(rng, terrain.shape, 6, 2) ** 2
    cost[terrain == Terrain.WATER] = 60.0
    network = np.zeros(terrain.shape, bool)
    network[places[0]] = True
    for place in places[1:]:
        for cell in _cheapest_path(cost, inside, place, network):
            network[cell] = True
    terrain[network & (terrain != Terrain.WATER)] = Terrain.TRAIL


def _add_roads(rng, terrain, inside, cfg):
    """One or two roads, each crossing the whole map outside one side of the fence."""
    sides = rng.permutation(4)[:rng.integers(1, 3)]
    margin = cfg.fence_margin_m / cfg.cell_m          # in cells
    road = np.zeros(terrain.shape, bool)
    for side in sides:
        # turn the grid so the chosen side is always at the top, then draw
        view = np.rot90(road, side)                   # a view: writes reach `road`
        cols = view.shape[1]
        wiggle = (_noise(rng, (1, cols), 18, 2)[0] - 0.5) * 0.35 * margin
        line = np.clip(rng.uniform(0.25, 0.45) * margin + wiggle,
                       0, view.shape[0] - 1).astype(int)
        previous = line[0]
        for c, r in enumerate(line):
            view[min(r, previous):max(r, previous) + 1, c] = True
            previous = r
    terrain[road & ~inside] = Terrain.ROAD


def _add_villages(rng, terrain, inside, xx, yy, cfg):
    """Round villages outside the fence, beside a road where possible."""
    to_road = _distance(terrain == Terrain.ROAD, xx, yy)
    to_fence = _distance(inside & _next_to(~inside), xx, yy)
    to_edge = np.minimum(np.minimum(xx, xx.shape[1] * cfg.cell_m - xx),
                         np.minimum(yy, yy.shape[0] * cfg.cell_m - yy))
    free = ~inside & (terrain != Terrain.ROAD) & (terrain != Terrain.WATER)
    names = list(rng.permutation(VILLAGE_NAMES))

    villages = []
    painted = np.zeros(inside.shape, bool)
    for i in range(cfg.villages):
        radius = float(rng.uniform(100, 160))
        gap = np.full(xx.shape, np.inf)       # room left between villages
        for v in villages:
            gap = np.minimum(gap, np.hypot(xx - v.x, yy - v.y) - v.radius - radius)
        clear = free & (gap > 100) & (to_edge >= radius)
        cell = _pick(rng,
                     clear & (to_fence >= radius) & (to_road <= radius + 100) & (gap > 500),
                     clear & (to_fence >= radius) & (to_road <= radius + 100),
                     clear & (to_fence >= radius),
                     clear,
                     free & (gap > 0),
                     free & ~painted)
        name = str(names[i % len(names)])
        if i >= len(names):
            name += f" {i // len(names) + 1}"
        village = Village(name, float(xx[cell]), float(yy[cell]), radius)
        villages.append(village)
        painted |= free & (np.hypot(xx - village.x, yy - village.y) <= radius)
    terrain[painted] = Terrain.VILLAGE
    return villages


def _make_canopy(rng, terrain, ground):
    """How much tree cover hides what is below. `ground` is terrain before trails."""
    shape = terrain.shape
    smooth = _noise(rng, shape, 12, 3)
    fine = _noise(rng, shape, 5, 2)
    clearing = np.clip((_noise(rng, shape, 9, 2) - 0.72) / 0.12, 0, 1)   # 0..1

    forest = 0.6 + 0.35 * smooth
    forest = forest * (1 - clearing) + 0.3 * clearing
    canopy = 0.02 + 0.13 * fine                       # open ground
    canopy = np.where(ground == Terrain.FOREST, forest, canopy)
    canopy = np.where(ground == Terrain.SCRUB, 0.2 + 0.25 * smooth, canopy)

    trail = terrain == Terrain.TRAIL
    canopy[trail & (ground == Terrain.FOREST)] = (0.3 + 0.2 * fine)[trail & (ground == Terrain.FOREST)]
    canopy[trail & (ground != Terrain.FOREST)] = np.minimum(canopy, 0.2)[trail & (ground != Terrain.FOREST)]
    canopy[terrain == Terrain.WATER] = 0.0
    canopy[terrain == Terrain.ROAD] = 0.03
    canopy[terrain == Terrain.VILLAGE] = 0.1
    return canopy


def _place_cameras(rng, terrain, inside, xx, yy, dist_water, cfg):
    """Camera traps, more likely on trails and at water edges, kept apart."""
    free = inside & (terrain != Terrain.WATER)
    weight = np.ones(xx.shape)
    weight[terrain == Terrain.TRAIL] = 8.0
    weight[dist_water <= 1.5 * cfg.cell_m] += 8.0

    cameras = []
    nearest = np.full(xx.shape, np.inf)       # distance to the closest camera so far
    for _ in range(cfg.cameras):
        for spacing in (250, 180, 120, 1):    # relax only if the reserve is full
            w = np.where(free & (nearest >= spacing), weight, 0.0).ravel()
            if w.sum() > 0:
                break
        else:
            break
        cell = np.unravel_index(rng.choice(w.size, p=w / w.sum()), xx.shape)
        cameras.append((xx[cell], yy[cell]))
        nearest = np.minimum(nearest, np.hypot(xx - xx[cell], yy - yy[cell]))
    return np.array(cameras, float).reshape(-1, 2)


# ---------- the whole map ----------

def generate_world(seed: int, cfg: MapConfig = MapConfig()) -> World:
    rng = np.random.default_rng(seed)
    rows, cols = round(cfg.height_m / cfg.cell_m), round(cfg.width_m / cfg.cell_m)
    xx, yy = np.meshgrid((np.arange(cols) + 0.5) * cfg.cell_m,
                         (np.arange(rows) + 0.5) * cfg.cell_m)

    inside = _make_fence(rng, xx, yy, cfg)

    # ground cover: the highest noise values become forest, the next band scrub.
    # Using quantiles fixes the share of each, whatever the noise looks like.
    height = _noise(rng, (rows, cols), 22, 4) + 0.12 * inside
    forest_share = rng.uniform(0.45, 0.55)
    scrub_share = rng.uniform(0.22, 0.30)
    forest_cut, scrub_cut = np.quantile(
        height, [1 - forest_share, 1 - forest_share - scrub_share])
    terrain = np.full((rows, cols), Terrain.OPEN, np.uint8)
    terrain[height >= scrub_cut] = Terrain.SCRUB
    terrain[height >= forest_cut] = Terrain.FOREST

    _add_stream(rng, terrain)
    ponds = _add_ponds(rng, terrain, inside, xx, yy, cfg)
    gaps = _find_gaps(rng, terrain, inside, xx, yy, cfg)

    # enclosure: a little way in from one randomly chosen side of the reserve
    land = terrain != Terrain.WATER
    depth = _distance(~inside & _next_to(inside), xx, yy)     # distance in from fence
    across, down = xx / (cols * cfg.cell_m), yy / (rows * cfg.cell_m)
    side = (across, 1 - across, down, 1 - down)[rng.integers(4)]   # small = that side
    enclosure = _pick(rng,
                      inside & land & (side < 0.35) & (depth >= 200) & (depth <= 500),
                      inside & land & (side < 0.5) & (depth >= 100),
                      inside & land)

    ground = terrain.copy()
    gap_cells = []
    for gx, gy in gaps:     # the trail runs to the inside cell beside each gap
        d = np.where(inside, np.hypot(xx - gx, yy - gy), np.inf)
        gap_cells.append(tuple(int(v) for v in np.unravel_index(d.argmin(), d.shape)))
    _add_trails(rng, terrain, inside, xx, yy, [enclosure] + ponds + gap_cells)
    _add_roads(rng, terrain, inside, cfg)
    villages = _add_villages(rng, terrain, inside, xx, yy, cfg)

    # base: outside the fence, by a road, away from the enclosure and the gaps
    to_enclosure = np.hypot(xx - xx[enclosure], yy - yy[enclosure])
    to_gap = np.full(xx.shape, np.inf)
    for gx, gy in gaps:
        to_gap = np.minimum(to_gap, np.hypot(xx - gx, yy - gy))
    to_road = _distance(terrain == Terrain.ROAD, xx, yy)
    ok = (~inside & (terrain != Terrain.WATER) & (terrain != Terrain.VILLAGE)
          & (to_gap > cfg.base_guard_radius_m + cfg.cell_m))
    far = ok & (to_enclosure >= 800)
    base = _pick(rng,
                 far & (to_road <= 150) & (terrain != Terrain.ROAD) & (to_enclosure <= 2000),
                 far & (to_road <= 150),
                 far & (to_road <= 400),
                 far,
                 ok & (to_enclosure >= to_enclosure[ok].max() - 100 if ok.any() else False))

    dist_water = _distance(terrain == Terrain.WATER, xx, yy)
    people = (terrain == Terrain.VILLAGE) | (terrain == Terrain.ROAD)
    people[base] = True

    return World(
        seed=seed,
        cell_m=cfg.cell_m,
        terrain=terrain,
        canopy=_make_canopy(rng, terrain, ground),
        inside=inside,
        dist_water=dist_water,
        dist_people=_distance(people, xx, yy),
        dist_trail=_distance(terrain == Terrain.TRAIL, xx, yy),
        villages=villages,
        fence_gaps=gaps,
        gap_radius=cfg.fence_gap_radius_m,
        cameras=_place_cameras(rng, terrain, inside, xx, yy, dist_water, cfg),
        enclosure=(float(xx[enclosure]), float(yy[enclosure])),
        base=(float(xx[base]), float(yy[base])),
        base_guard_radius=cfg.base_guard_radius_m,
    )
