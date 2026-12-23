"""Where is the tiger likely to be? A particle filter.

Picture 2,000 dots on the map. Each dot is one guess: "the tiger is here".
1. MOVE   Every minute each dot walks a little, the way a tiger might.
2. WEIGH  A sighting makes nearby dots count for more. A drone look that found
          nothing makes the dots it should have seen count for less, but only
          slightly less under thick canopy.
3. RENEW  When a few dots hold most of the weight, copy the strong ones and
          drop the weak ones (resampling).
The share of weight in an area is the chance that the tiger is there.

Two extras:
- Late reports rewind the tape: we go back to a saved copy of the dots from
  before the tiger was there, add the report, and replay everything since.
- We always allow a small chance (`lost_chance`) that all the dots are wrong.
  When a sighting arrives, some new dots start from it, so the filter can
  recover, yet one doubtful report cannot wipe out a good track.
"""
from collections import deque
from dataclasses import dataclass

import numpy as np

from sim.config import DroneConfig, SensorConfig
from sim.sensors import thermal_detection_probability
from sim.types import SearchRecord, StepResult, World, is_night

from .motion import Dots, MotionModel


@dataclass(frozen=True)
class EstimatorConfig:
    particles: int = 2000
    move_every_s: float = 60.0
    lost_chance: float = 0.05       # chance that every dot is wrong
    new_dots: int = 150             # dots started from each sighting
    history_step_s: float = 60.0
    history_rows: int = 90          # minutes of past positions kept for each dot
    save_every_s: float = 600.0     # how often a copy is saved for rewinding
    rewind_s: float = 14400.0       # how far back we can rewind
    age_noise: float = 0.3          # how wrong a pugmark's estimated age can be
    min_print_error_m: float = 50.0 # treat prints as at least this uncertain
    jitter_m: float = 12.0          # small spread added when dots are copied
    blur: float = 0.12              # blur width as a fraction of the dots' spread
    use_empty_searches: bool = True


@dataclass(frozen=True)
class Reason:
    """One plain-language explanation for the dashboard."""
    t: float
    text: str


@dataclass(frozen=True)
class Estimate:
    t: float
    x: float                        # best single guess (middle of the dots)
    y: float
    spread_m: float                 # half of the probability lies within this distance
    area90_km2: float               # size of the area 90% likely to hold the tiger
    last_seen_t: float | None       # newest believable report, or None
    last_seen_kind: str | None
    last_seen_belief: float | None  # 0..1, how likely that report was genuine
    reasons: tuple                  # newest first


# (how often this kind of report is genuine, how thinly false ones are spread in 1/m^2)
TRUST = {
    "camera": (0.995, 5e-8),
    "pugmark": (0.95, 5e-8),
    "call": (0.90, 5e-8),
    "thermal": (0.60, 1e-6),        # only used if the matching look is missing
    "public": (0.50, 3e-7),
}
NAMES = {"camera": "Camera trap", "pugmark": "Pugmarks", "call": "Tiger call",
         "thermal": "Thermal camera", "public": "Public report"}


class LocationEstimator:
    def __init__(self, world: World, seed: int = 0, cfg: EstimatorConfig = EstimatorConfig(),
                 sensor_cfg: SensorConfig = SensorConfig(), drone_cfg: DroneConfig = DroneConfig(),
                 start_hour: float = 17.0):
        self.world, self.cfg, self.sensor = world, cfg, sensor_cfg
        self.max_altitude = drone_cfg.max_altitude_m
        self.rng = np.random.default_rng(seed)
        self.motion = MotionModel(world)
        self.start_hour = start_hour
        # neighbouring cells on the same side of the fence (used to blur the map)
        self._open_down = world.inside[1:] == world.inside[:-1]
        self._open_across = world.inside[:, 1:] == world.inside[:, :-1]
        self.t = 0.0
        n = cfg.particles
        # We do know where it escaped from.
        ex, ey = world.enclosure
        self.dots = Dots(ex + self.rng.normal(0, 30, n), ey + self.rng.normal(0, 30, n), self.rng, 0.9)
        self.w = np.full(n, 1 / n)

        # Where each dot was in recent minutes, one row per minute (a ring buffer).
        self.slots = cfg.history_rows
        self.past_x = np.tile(self.dots.x.astype(np.float32), (self.slots, 1))
        self.past_y = np.tile(self.dots.y.astype(np.float32), (self.slots, 1))
        self.saved = 0                      # number of the newest saved minute

        self.last_seen = (None, None, None)
        self.reasons = deque(maxlen=20)
        self.direct = []                    # (time, source) of believable camera and drone sightings
        self._cleared = 0.0                 # probability cleared by empty searches lately
        self._cleared_since = 0.0
        self.now = 0.0                      # newest step received
        self.log = []                       # evidence so far: (time to apply it, item, look)
        self.done = -1.0                    # all logged evidence up to this time is in the dots
        self.copies = [self._copy()]        # saved copies to rewind to

    # ---------- main entry ----------
    def update(self, result: StepResult):
        """Take in one simulator step: call once per step, in order."""
        self.now = result.t
        looks = {(s.t, s.drone_id): s for s in result.searches}
        news = []
        if self.cfg.use_empty_searches:
            news += [(s.t, s, None) for s in result.searches if not s.detected]
        news += [(self._apply_time(o), o, looks.get((o.t_seen, o.source))) for o in result.observations]
        if not news:
            self._advance(result.t)
            return
        news.sort(key=lambda item: item[0])
        self.log.extend(news)

        new_ids = {id(item[1]) for item in news}
        if news[0][0] >= max(self.t, self.done):    # nothing is late: simply carry on
            todo = news
        else:                                       # rewind to before the oldest news
            while len(self.copies) > 1 and self.copies[-1]["done"] >= news[0][0]:
                self.copies.pop()
            self._restore(self.copies[-1])
            self.log.sort(key=lambda item: item[0])     # keeps ties in arrival order
            todo = [item for item in self.log if item[0] > self.done or id(item[1]) in new_ids]
        for when, item, look in todo:
            self._advance(when)
            self.done = max(self.done, when)
            if isinstance(item, SearchRecord):
                self._empty_search(item)
            else:
                self._sighting(item, look, explain=id(item) in new_ids)
            if 1 / np.sum(self.w ** 2) < len(self.w) / 2:
                self._resample()
        self._advance(result.t)
        self._summarise_searches()

    def _apply_time(self, obs):
        """When to weigh a report: when the tiger was there. The age of a print is
        only a guess, so wait until the latest time it could have been made."""
        t = obs.t_seen
        if obs.kind == "pugmark":
            t = obs.t_reported - (obs.t_reported - t) * np.exp(-1.5 * self.cfg.age_noise)
        return max(float(t), self.now - self.cfg.rewind_s, 0.0)

    # ---------- rewinding ----------
    def _copy(self):
        return {"t": self.t, "done": self.done, "dots": self.dots.copy(), "w": self.w.copy(), "saved": self.saved,
                "past": (self.past_x.copy(), self.past_y.copy())}

    def _restore(self, copy):
        self.t, self.done, self.saved = copy["t"], copy["done"], copy["saved"]
        self.dots, self.w = copy["dots"].copy(), copy["w"].copy()
        self.past_x, self.past_y = (p.copy() for p in copy["past"])

    def _save_copy(self):
        """Save a copy, and forget copies and evidence too old to matter."""
        self.copies.append(self._copy())
        while len(self.copies) > 2 and self.copies[1]["t"] <= self.now - self.cfg.rewind_s:
            self.copies.pop(0)
        oldest = self.copies[0]["done"]
        self.log = [item for item in self.log if item[0] > oldest]

    # ---------- 1. move ----------
    def _hour(self, t):
        return (self.start_hour + t / 3600) % 24

    def _advance(self, t):
        """Walk the dots forward to time t."""
        while self.t + self.cfg.move_every_s <= t + 1e-9:
            if self.t - self.copies[-1]["t"] >= self.cfg.save_every_s:
                self._save_copy()
            self._move()

    def _move(self):
        self.t += self.cfg.move_every_s
        self.motion.step(self.dots, self.cfg.move_every_s, self._hour(self.t), self.rng)
        minute = int(self.t // self.cfg.history_step_s)
        if minute > self.saved:
            self.saved = minute
            self.past_x[minute % self.slots] = self.dots.x
            self.past_y[minute % self.slots] = self.dots.y

    # ---------- 2. weigh ----------
    def _see_chance(self, look, x, y, hidden):
        """Chance that this drone look would spot a tiger standing on each dot."""
        p = np.zeros(len(x))
        squared = (x - look.x) ** 2 + (y - look.y) ** 2
        near = np.flatnonzero(squared <= look.radius ** 2)
        if len(near):                       # only dots inside the camera's view matter
            canopy = self.world.canopy[self.motion.cells(x[near], y[near])]
            p[near] = thermal_detection_probability(
                np.sqrt(squared[near]), look.altitude, canopy, is_night(self._hour(look.t)),
                self.sensor, self.max_altitude)
            p[near] *= np.where(hidden[near], self.sensor.thermal_hidden_factor, 1.0)
        return p

    def _empty_search(self, look):
        seen = self._see_chance(look, self.dots.x, self.dots.y, self.dots.hidden)
        if not seen.any():
            return
        keep = 1 - seen
        left = float(self.w @ keep)
        self.w *= keep / left
        if look.t == self.now:
            self._cleared += 1 - left

    def _summarise_searches(self):
        if self.now - self._cleared_since >= 600:
            if self._cleared >= 0.10:
                self._say(self.now, "Drones searched likely places and found nothing, so those places now count for less.")
            self._cleared_since, self._cleared = self.now, 0.0

    def _likelihood(self, obs, look):
        """How well each dot explains this report: (if genuine, if false)."""
        def bell(x, y, least=0.0):
            s2 = max(obs.sigma_m, least) ** 2
            return np.exp(-((x - obs.x) ** 2 + (y - obs.y) ** 2) / (2 * s2)) / (2 * np.pi * s2)

        x, y = self.dots.x, self.dots.y
        if obs.kind == "thermal" and look is not None:
            # Hot spots with a high score are more often real than low-scoring ones.
            score = np.exp(6 * (obs.confidence - 0.55))
            real = self._see_chance(look, x, y, self.dots.hidden) * bell(x, y) * score
            return real, self.sensor.thermal_false_per_look / (np.pi * look.radius ** 2)

        genuine, thin = TRUST[obs.kind]
        if obs.kind == "public":
            genuine = float(np.clip(genuine + 0.6 * (obs.confidence - 0.4), 0.2, 0.8))
        if obs.kind == "pugmark":
            # The age of a print is a guess: average over the minutes it may have been made.
            age = max(obs.t_reported - obs.t_seen, 60.0)
            earliest = obs.t_reported - age * np.exp(1.5 * self.cfg.age_noise)
            minutes = np.unique([self._minute(t) for t in np.linspace(earliest, self.t, 15)])
            guess = np.maximum(obs.t_reported - minutes * self.cfg.history_step_s, 30.0)
            share = np.exp(-0.5 * (np.log(guess / age) / self.cfg.age_noise) ** 2)
            real = sum(s * bell(self.past_x[m % self.slots], self.past_y[m % self.slots], self.cfg.min_print_error_m)
                       for s, m in zip(share / share.sum(), minutes))
        else:
            real = bell(x, y)
        return genuine * real, (1 - genuine) * thin

    def _minute(self, t):
        """Number of the saved minute closest to time t (limited to what we still have)."""
        minute = int(round(t / self.cfg.history_step_s))
        return int(np.clip(minute, max(0, self.saved - self.slots + 1), self.saved))

    def _sighting(self, obs, look, explain):
        real, false = self._likelihood(obs, look)

        # Evidence for three stories: the dots are right, the dots are all wrong
        # but the report is real, or the report is false.
        cfg, map_area = self.cfg, self.world.width * self.world.height
        if obs.kind == "thermal" and look is not None:
            spot = self._see_chance(look, np.array([obs.x]), np.array([obs.y]), np.array([False]))[0]
            restart = cfg.lost_chance / map_area * spot * np.exp(6 * (obs.confidence - 0.55))
        else:
            restart = cfg.lost_chance / map_area * TRUST[obs.kind][0]
        track = (1 - cfg.lost_chance) * float(self.w @ real)
        total = track + restart + false
        belief = (track + restart) / total

        self.w *= (1 - cfg.lost_chance) * real + false
        self.w /= self.w.sum()
        self._start_new_dots(obs, restart / total)

        if not explain:                     # only replaying: already explained
            return
        if belief >= 0.5 and obs.kind in ("thermal", "camera"):
            self.direct.append((obs.t_seen, obs.source))
        if belief >= 0.5:
            newest = self.last_seen[0]
            if newest is None or obs.t_seen >= newest:
                self.last_seen = (obs.t_seen, obs.kind, belief)
        self._explain(obs, self.now, belief, restart > track)

    def _start_new_dots(self, obs, share):
        """Start some dots from the report, sharing out `share` of the weight."""
        if share < 1e-4:
            return
        n = min(self.cfg.new_dots, len(self.w) // 4)
        weakest = np.argpartition(self.w, n)[:n]
        x = np.clip(obs.x + self.rng.normal(0, obs.sigma_m, n), 0, self.world.width - 1e-3)
        y = np.clip(obs.y + self.rng.normal(0, obs.sigma_m, n), 0, self.world.height - 1e-3)
        # The tiger is never inside the guarded base: slide such dots out to its edge.
        (bx, by), guard = self.world.base, self.world.base_guard_radius + 1
        away = np.hypot(x - bx, y - by)
        push = np.where(away < guard, guard / np.maximum(away, 1e-6), 1.0)
        x, y = bx + (x - bx) * push, by + (y - by) * push
        new = Dots(x, y, self.rng)
        if obs.heading is not None:         # pugmarks also show a direction
            new.heading = obs.heading + self.rng.normal(0, 0.5, n)

        # A print may be older than "now" on the tape: walk the new dots forward.
        step = self.cfg.history_step_s
        first, begin = max(self.saved - self.slots + 1, 0), self._minute(obs.t_seen)
        for minute in range(first, self.saved + 1):
            if minute > begin:
                self.motion.step(new, step, self._hour(minute * step), self.rng)
            self.past_x[minute % self.slots, weakest] = new.x
            self.past_y[minute % self.slots, weakest] = new.y
        self.dots.put(weakest, new)

        self.w[weakest] = 0
        self.w *= (1 - share) / self.w.sum()
        self.w[weakest] = share / n

    # ---------- 3. renew ----------
    def _resample(self):
        n = len(self.w)
        # evenly spaced picks along the running total: strong dots get picked more
        picks = (self.rng.random() + np.arange(n)) / n
        index = np.minimum(np.searchsorted(np.cumsum(self.w), picks), n - 1)
        self.dots.keep(index)
        self.past_x, self.past_y = self.past_x[:, index], self.past_y[:, index]
        self.w = np.full(n, 1 / n)
        # nudge the copies apart, unless that would cross the fence or leave the map
        d, w = self.dots, self.world
        x, y = d.x + self.rng.normal(0, self.cfg.jitter_m, n), d.y + self.rng.normal(0, self.cfg.jitter_m, n)
        ok = (x >= 0) & (x < w.width) & (y >= 0) & (y < w.height)
        ok &= w.inside[self.motion.cells(x, y)] == w.inside[self.motion.cells(d.x, d.y)]
        ok &= np.hypot(x - w.base[0], y - w.base[1]) > w.base_guard_radius
        d.x, d.y = np.where(ok, x, d.x), np.where(ok, y, d.y)

    # ---------- answers ----------
    def probability_map(self):
        """Chance that the tiger is in each map cell. Adds up to 1."""
        shape = self.world.terrain.shape
        row, col = self.motion.cells(self.dots.x, self.dots.y)
        grid = np.bincount(row * shape[1] + col, self.w, shape[0] * shape[1]).reshape(shape)
        # Blur, because a dot stands for its surroundings. The more scattered the
        # dots are, the more ground each one has to stand for.
        spread = np.sqrt(np.sum(self.w * ((self.dots.x - self.w @ self.dots.x) ** 2
                                          + (self.dots.y - self.w @ self.dots.y) ** 2)))
        passes = int(np.clip(4 * (self.cfg.blur * spread / self.world.cell_m) ** 2, 2, 80))
        for _ in range(passes):
            # Share between neighbouring cells, but never through the fence.
            down = (grid[1:] - grid[:-1]) * self._open_down / 8
            across = (grid[:, 1:] - grid[:, :-1]) * self._open_across / 8
            grid[:-1] += down
            grid[1:] -= down
            grid[:, :-1] += across
            grid[:, 1:] -= across
        return grid / grid.sum()

    def likely_area(self, share=0.9):
        """True for the smallest set of cells that holds `share` of the probability."""
        flat = self.probability_map().ravel()
        order = np.argsort(-flat)
        count = int(np.searchsorted(np.cumsum(flat[order]), share)) + 1
        mask = np.zeros(flat.size, bool)
        mask[order[:count]] = True
        return mask.reshape(self.world.terrain.shape)

    def sightings_since(self, t):
        """Believable direct sightings (drone or camera trap) newer than time t."""
        return [s for s in self.direct if s[0] > t]

    def look_ahead(self, minutes, n, rng):
        """Where the tiger may be later: for each entry in `minutes` (rising),
        a group of n equally likely dots.

        Works on a copy with the caller's own random numbers, so peeking into
        the future never changes the filter itself.
        """
        picks = (rng.random() + np.arange(n)) / n
        index = np.minimum(np.searchsorted(np.cumsum(self.w), picks), len(self.w) - 1)
        dots = self.dots.copy()
        dots.keep(index)
        out, at = [], 0.0
        for goal in minutes:
            while at < goal:
                step = min(2.0, goal - at)      # two-minute steps are close enough here
                at += step
                self.motion.step(dots, 60 * step, self._hour(self.t + 60 * at), rng)
            out.append(dots.copy())
        return out

    def estimate(self) -> Estimate:
        # Weighted "middle" point: the spot with the smallest average distance to the dots.
        d = self.dots
        x, y = float(self.w @ d.x), float(self.w @ d.y)
        for _ in range(12):
            pull = self.w / np.maximum(np.hypot(d.x - x, d.y - y), 5.0)
            x, y = float(pull @ d.x / pull.sum()), float(pull @ d.y / pull.sum())
        away = np.hypot(d.x - x, d.y - y)
        order = np.argsort(away)
        half = min(int(np.searchsorted(np.cumsum(self.w[order]), 0.5)), len(order) - 1)
        return Estimate(self.t, x, y, float(away[order[half]]),
                        float(self.likely_area().sum() * self.world.cell_m ** 2 / 1e6),
                        *self.last_seen, tuple(reversed(self.reasons)))

    def _say(self, t, text):
        self.reasons.append(Reason(t, text))

    def _explain(self, obs, now, belief, moved):
        minutes = round((now - obs.t_seen) / 60)
        when = "just now" if minutes < 1 else f"about {minutes} min ago"
        if belief < 0.5:
            then = "It does not fit the other evidence, so it changed the map only a little."
        elif moved:
            then = "It is far from where we were looking, so the search area was moved."
        else:
            then = "It fits the track, so nearby places now count for more."
        self._say(now, f"{NAMES[obs.kind]} ({obs.source}), {when}: {belief:.0%} likely genuine. {then}")
