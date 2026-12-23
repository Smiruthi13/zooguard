"""The estimator's guess at how a tiger moves.

On purpose this is much simpler than the simulated tiger in sim/tiger.py: no
goals, thirst, moods or personality, just "keeps roughly straight, prefers
cover, avoids people, sometimes rests". A real animal would never match our
guess exactly either, so the filter has to cope with being a bit wrong.
"""
import numpy as np

from sim.types import Terrain, World, is_night

SPEED = 0.9                 # m/s, typical walking speed
SPEED_SPREAD = 0.35         # dots differ in speed by about this fraction
TURN_PER_MINUTE = 0.15      # radians; small, because a travelling tiger keeps its course
REST_MINUTES = 40.0         # typical length of a rest
WALK_MINUTES = {True: 150.0, False: 75.0}      # typical walk, by night / by day
SHY_M = 400.0
GAP_CHANCE = 0.25           # chance of taking a fence gap when it comes to one
HIDDEN_MINUTES = 15.0       # typical time between slipping in and out of thick cover
HIDDEN_RESTING = 0.75       # share of time well hidden under full canopy, lying down
HIDDEN_WALKING = 0.35       # the same, on the move

# How readily a dot steps onto each kind of ground.
LIKING = np.zeros(len(Terrain))
for _kind, _value in {Terrain.FOREST: 1.0, Terrain.SCRUB: 0.45, Terrain.OPEN: 0.2, Terrain.WATER: 0.2,
                      Terrain.TRAIL: 1.0, Terrain.ROAD: 0.2, Terrain.VILLAGE: 0.02}.items():
    LIKING[_kind] = _value


class Dots:
    """Many guesses at once: every attribute is an array with one entry per dot."""

    def __init__(self, x, y, rng, moving_share=0.8):
        n = len(x)
        self.x, self.y = np.array(x, float), np.array(y, float)
        self.heading = rng.uniform(-np.pi, np.pi, n)
        self.speed = SPEED * np.exp(rng.normal(0, SPEED_SPREAD, n))
        self.moving = rng.random(n) < moving_share
        self.hidden = np.zeros(n, bool)

    FIELDS = ("x", "y", "heading", "speed", "moving", "hidden")

    def copy(self):
        twin = object.__new__(Dots)
        for f in self.FIELDS:
            setattr(twin, f, getattr(self, f).copy())
        return twin

    def keep(self, index):
        """Keep only the listed dots (a dot may be listed more than once)."""
        for f in self.FIELDS:
            setattr(self, f, getattr(self, f)[index])

    def put(self, index, other):
        """Overwrite the listed dots with those from another group."""
        for f in self.FIELDS:
            getattr(self, f)[index] = getattr(other, f)


class MotionModel:
    def __init__(self, world: World):
        self.world = world
        shy = 1 - 0.85 * np.clip(1 - world.dist_people / SHY_M, 0, 1)
        self.liking = LIKING[world.terrain] * shy
        # cells close enough to a fence gap to slip through
        rows, cols = world.terrain.shape
        yy, xx = np.mgrid[0:rows, 0:cols] * world.cell_m + world.cell_m / 2
        self.near_gap = np.zeros((rows, cols), bool)
        for gx, gy in world.fence_gaps:
            self.near_gap |= np.hypot(xx - gx, yy - gy) <= world.gap_radius + world.cell_m / 2

    def cells(self, x, y):
        """(rows, cols) for many points; points off the map use the nearest edge cell."""
        rows, cols = self.world.terrain.shape
        size = self.world.cell_m
        return (np.minimum(np.maximum(y / size, 0), rows - 1).astype(np.intp),
                np.minimum(np.maximum(x / size, 0), cols - 1).astype(np.intp))

    def step(self, dots: Dots, dt, hour, rng):
        """Move every dot forward by dt seconds."""
        w, n, minutes = self.world, len(dots.x), dt / 60

        # start or stop walking
        change = np.where(dots.moving, minutes / WALK_MINUTES[bool(is_night(hour))], minutes / REST_MINUTES)
        dots.moving ^= rng.random(n) < change

        # try a step, keeping roughly straight
        dots.heading += rng.normal(0, TURN_PER_MINUTE * np.sqrt(minutes), n)
        stride = dots.speed * dt * dots.moving
        x, y = dots.x + stride * np.cos(dots.heading), dots.y + stride * np.sin(dots.heading)
        here, there = self.cells(dots.x, dots.y), self.cells(x, y)

        ok = (x >= 0) & (x < w.width) & (y >= 0) & (y < w.height)
        ok &= (x - w.base[0]) ** 2 + (y - w.base[1]) ** 2 > w.base_guard_radius ** 2
        ok &= (w.inside[here] == w.inside[there]) | (self.near_gap[there] & (rng.random(n) < GAP_CHANCE))
        # stepping onto worse ground is sometimes refused
        ok &= rng.random(n) * self.liking[here] < self.liking[there]
        dots.x, dots.y = np.where(ok, x, dots.x), np.where(ok, y, dots.y)
        refused = ~ok
        dots.heading[refused] += rng.uniform(-2.0, 2.0, int(refused.sum()))

        # slip in and out of thick cover
        canopy = w.canopy[self.cells(dots.x, dots.y)]
        redraw = rng.random(n) < 1 - np.exp(-minutes / HIDDEN_MINUTES)
        dots.hidden = np.where(redraw, rng.random(n) < np.where(dots.moving, HIDDEN_WALKING, HIDDEN_RESTING) * canopy, dots.hidden) & (canopy > 0.3)
