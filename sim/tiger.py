"""The hidden tiger.

How it works, in one paragraph: the tiger is always in one of four moods (rest,
roam, water, retreat). About once a minute while moving, it looks at 16
directions, gives each a score (cover, trails, people, goal, keeping straight)
and picks one at random, with better scores more likely. Each tiger also gets
its own personality, so no two behave alike.

This is deliberately richer than the movement guess the particle filter will
use. If both used the same rules, the filter would look better than it is.
The rules are plausible inventions for a demo, not expert-validated behaviour.
"""
import math

from .config import TigerConfig
from .types import Terrain, TigerState, World, is_night

LOOK_AHEAD_M = 120.0      # how far ahead it judges a direction
DECIDE_EVERY_S = 60.0     # how often it reconsiders its direction
DIRECTIONS = 16
WATER_GIVE_UP_S = 5400.0  # stop trying to reach water after this long

# How much it likes standing on each kind of ground (added to the score).
GROUND = {
    Terrain.FOREST: 0.8, Terrain.SCRUB: 0.6, Terrain.OPEN: -0.4, Terrain.WATER: -1.5,
    Terrain.TRAIL: 0.9, Terrain.ROAD: -1.0, Terrain.VILLAGE: -4.0,
}


def activity(hour):
    """0..1: most active around dusk and dawn, fairly active at night, lazy at midday."""
    def peak(centre, width):
        gap = min(abs(hour - centre), 24 - abs(hour - centre))
        return math.exp(-(gap / width) ** 2)
    return min(1.0, 0.15 + 0.35 * is_night(hour) + 0.5 * max(peak(18.5, 2.0), peak(5.5, 2.0)))


class Tiger:
    def __init__(self, world: World, cfg: TigerConfig, rng):
        self.world, self.cfg, self.rng = world, cfg, rng
        self.x, self.y = map(float, world.enclosure)
        self.heading = rng.uniform(-math.pi, math.pi)
        self.speed = 0.0
        self.hidden = False
        self.t = 0.0

        # Personality: each trait is around 1.0 and differs per tiger.
        def trait():
            return float(math.exp(rng.normal(0.0, cfg.individual_spread)))
        self.pace, self.shyness, self.cover_love, self.laziness = (trait() for _ in range(4))
        self.thirst = rng.uniform(0.0, 0.7)      # goes looking for water at 1.0

        self.goal = None
        self.mode = "roam"                       # it has just escaped, so it is moving
        self.mode_left = rng.uniform(1200, 3600)
        self.decide_left = 0.0
        self.drinking = False
        self._pick_goal()

    # ---------- public ----------
    def state(self) -> TigerState:
        return TigerState(self.t, self.x, self.y, self.heading, self.speed, self.mode, self.hidden)

    def step(self, dt: float, hour: float) -> TigerState:
        self.t += dt
        self.mode_left -= dt
        self.thirst += dt / (self.cfg.thirst_hours * 3600)
        self._update_mode(hour)
        if self.mode == "rest" or self.drinking:
            self.speed = 0.0
        else:
            self._move(dt, hour)
        self._update_cover(dt)          # after moving, so it matches where it is now
        return self.state()

    # ---------- moods ----------
    def _set_mode(self, mode, seconds):
        self.mode, self.mode_left = mode, seconds
        self.decide_left, self.drinking = 0.0, False
        if mode == "roam":
            self._pick_goal()

    def _update_mode(self, hour):
        w, here = self.world, self.world.cell(self.x, self.y)
        # People close by in daylight push it away. Night makes it bolder.
        fear_distance = self.cfg.people_avoid_m * self.shyness * (0.25 if is_night(hour) else 0.6)
        if self.mode != "retreat" and not self.drinking and w.dist_people[here] < fear_distance:
            self._set_mode("retreat", self.rng.uniform(600, 1800))
        elif self.mode == "water" and not self.drinking and w.dist_water[here] <= 1.5 * w.cell_m:
            self.drinking, self.mode_left = True, self.rng.uniform(300, 1200)
        elif self.mode_left <= 0:
            if self.drinking:
                self.thirst = 0.0
            elif self.mode == "water":
                self.thirst = 0.6                # could not get there; try again later
            self._next_mode(hour)

    def _next_mode(self, hour):
        rng = self.rng
        if self.thirst >= 1.0:
            self._set_mode("water", WATER_GIVE_UP_S)
        elif self.mode != "rest" and rng.random() > activity(hour) / self.laziness:
            self._set_mode("rest", rng.uniform(900, 5400) * (1.3 - activity(hour)))
        else:
            self._set_mode("roam", rng.uniform(900, 4500))

    def _pick_goal(self):
        """Choose somewhere to wander to: the best of a few random places."""
        w, best = self.world, -math.inf
        for _ in range(8):
            angle, dist = self.rng.uniform(-math.pi, math.pi), self.rng.uniform(500, 2000)
            x, y = self.x + dist * math.cos(angle), self.y + dist * math.sin(angle)
            if w.in_bounds(x, y):
                score = self._ground_score(x, y, night=True) + self.rng.normal(0, 0.7)
                if score > best:
                    best, self.goal = score, (x, y)

    def _update_cover(self, dt):
        """It slips in and out of thick cover, in spells lasting several minutes."""
        canopy = self.world.canopy_at(self.x, self.y)
        if canopy < 0.3:
            self.hidden = False
            return
        still = self.mode == "rest"
        wanted = canopy * (0.8 if still else 0.35)   # share of time it is well hidden
        change = 1 - math.exp(-dt / (self.cfg.cover_minutes * 60))
        if self.rng.random() < change:
            self.hidden = bool(self.rng.random() < wanted)

    # ---------- movement ----------
    def _ground_score(self, x, y, night):
        w = self.world
        cell = w.cell(x, y)
        score = GROUND[int(w.terrain[cell])] + self.cover_love * float(w.canopy[cell]) * (0.6 if night else 1.4)
        near = max(0.0, 1 - float(w.dist_people[cell]) / self.cfg.people_avoid_m)
        return score - self.shyness * near * (1.5 if night else 4.0)

    def _choose_heading(self, hour):
        w, night = self.world, is_night(hour)
        here = w.cell(self.x, self.y)
        headings, scores = [], []
        for i in range(DIRECTIONS):
            h = self.heading + 2 * math.pi * i / DIRECTIONS
            x, y = self.x + LOOK_AHEAD_M * math.cos(h), self.y + LOOK_AHEAD_M * math.sin(h)
            if not w.in_bounds(x, y) or self._at_base(x, y):
                continue
            there = w.cell(x, y)
            score = self._ground_score(x, y, night) + 1.6 * math.cos(h - self.heading)
            if w.crosses_fence(self.x, self.y, x, y) and not w.near_gap(x, y) and not w.near_gap(self.x, self.y):
                score -= 5.0
            if self.mode == "water":
                score += 3.0 * float(w.dist_water[here] - w.dist_water[there]) / LOOK_AHEAD_M
            elif self.mode == "retreat":
                score += 3.0 * float(w.dist_people[there] - w.dist_people[here]) / LOOK_AHEAD_M
            elif self.goal is not None:
                score += 1.2 * math.cos(h - math.atan2(self.goal[1] - self.y, self.goal[0] - self.x))
            headings.append(h)
            scores.append(score)
        if not headings:                         # boxed in: turn round
            self.heading += math.pi
            return
        top = max(scores)
        weights = [math.exp(1.8 * (s - top)) for s in scores]
        pick = self.rng.random() * sum(weights)
        for h, weight in zip(headings, weights):
            pick -= weight
            if pick <= 0:
                break
        self.heading = math.remainder(h, 2 * math.pi)

    def _move(self, dt, hour):
        self.decide_left -= dt
        if self.mode == "roam" and self.goal and math.dist((self.x, self.y), self.goal) < 150:
            self._pick_goal()
        if self.decide_left <= 0:
            self._choose_heading(hour)
            self.decide_left = DECIDE_EVERY_S

        wobble = self.rng.normal(0, self.cfg.turn_noise)
        base = self.cfg.trot_speed if self.mode == "retreat" else self.cfg.walk_speed
        if self.world.terrain_at(self.x, self.y) == Terrain.WATER:
            base *= 0.5
        # Capped at trot speed so no tiger is ever unrealistically quick.
        speed = min(base * self.pace * self.rng.uniform(0.6, 1.2), self.cfg.trot_speed)
        h = self.heading + wobble
        x, y = self.x + speed * dt * math.cos(h), self.y + speed * dt * math.sin(h)
        if self._blocked(x, y):
            self.speed, self.decide_left = 0.0, 0.0
            self.heading = self.rng.uniform(-math.pi, math.pi)
            return
        self.x, self.y, self.speed = x, y, speed

    def _at_base(self, x, y):
        bx, by = self.world.base
        return math.hypot(x - bx, y - by) < self.world.base_guard_radius

    def _blocked(self, x, y):
        w = self.world
        if not w.in_bounds(x, y) or self._at_base(x, y):
            return True
        if w.crosses_fence(self.x, self.y, x, y) and not w.near_gap(x, y):
            return self.rng.random() >= self.cfg.fence_leap_chance
        return False
