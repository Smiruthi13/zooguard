"""What the control room hears about the tiger: imperfect, late and sometimes false.

Two random generators are used on purpose:
  thermal_rng  - only for drone thermal looks
  ambient_rng  - cameras, pugmarks, calls and public reports
So the ambient evidence is the same whatever the drones do, and two swarm
strategies can be compared fairly on the same tiger run.

All numbers are simulated assumptions, not field figures.
"""
import heapq
import math

import numpy as np

from sim.config import DroneConfig, SensorConfig
from sim.types import (DroneState, DroneStatus, Observation, SearchRecord,
                       Terrain, TigerState, World, is_night)

# Extra assumed numbers that have no field in SensorConfig.
# A confidence is drawn from Beta(a, b), average a / (a + b). Genuine and false
# ranges overlap, so confidence alone cannot tell them apart.
THERMAL_TRUE, THERMAL_FALSE = (6, 3), (3, 4)    # averages 0.67 and 0.43
CAMERA_TRUE = (18, 2)                           # average 0.90
CALL_TRUE = (5, 4)                              # average 0.56
PUBLIC_TRUE, PUBLIC_FALSE = (3, 4), (2, 4)      # averages 0.43 and 0.33
TRAIL_BOOST = 3.0             # patrols walk the trails, so find marks there faster
TRAIL_BOOST_RANGE_M = 100.0
MOVING_SPEED = 0.05           # m/s; slower than this leaves no new pugmarks
AGE_NOISE = 0.3               # relative error in a pugmark's estimated age
HEADING_NOISE = 0.35          # radians
SOFT_GROUND = (Terrain.OPEN, Terrain.TRAIL, Terrain.SCRUB)


def thermal_detection_probability(distance, altitude, canopy, night,
                                  cfg: SensorConfig, max_altitude):
    """Chance that ONE thermal look sees a tiger. Numbers or NumPy arrays.

    distance: metres along the ground from the point below the drone.
    It does not know whether the tiger is "hidden" (the AI cannot know that).
    """
    radius = np.multiply(altitude, cfg.thermal_radius_per_altitude)
    # 1 directly below, 0.5 at the footprint edge, 0 outside it
    edge = np.where((distance <= radius) & (radius > 0),
                    1.0 - 0.5 * np.divide(distance, np.maximum(radius, 1e-9)), 0.0)
    p = (cfg.thermal_base
         * np.exp(-cfg.thermal_canopy_loss * np.asarray(canopy))
         * (1.0 if night else cfg.thermal_day_factor)
         * (1.0 - cfg.thermal_altitude_loss * np.divide(altitude, max_altitude))
         * edge)
    return float(p) if p.ndim == 0 else p


def _chance(per_hour, dt):
    """Chance that something with this hourly rate happens within dt seconds."""
    return 1.0 - math.exp(-per_hour * dt / 3600.0)


class Sensors:
    def __init__(self, world: World, cfg: SensorConfig, drone_cfg: DroneConfig,
                 thermal_rng: np.random.Generator, ambient_rng: np.random.Generator):
        self.world = world
        self.cfg = cfg
        self.drone_cfg = drone_cfg
        self.thermal_rng = thermal_rng
        self.ambient_rng = ambient_rng
        # FOR SCORING ONLY: list of (Observation, genuine). The AI must never
        # read this; a real control room does not know which reports are true.
        self.truth_log = []
        self._queue = []     # heap of (t_reported, order, Observation, genuine)
        self._order = 0      # tie-breaker, so observations are never compared
        self._cameras = [(float(x), float(y)) for x, y in world.cameras]
        self._camera_ready = [0.0] * len(self._cameras)   # time of next chance
        self._walked_s = 0.0  # time walked on soft ground since the last mark

    def observe(self, tiger: TigerState, drones: tuple[DroneState, ...], t: float,
                hour: float, dt: float):
        """Call once per step. Returns (observations reported by t, search records)."""
        night = is_night(hour)
        searches = self._thermal(tiger, drones, t, night)
        self._camera(tiger, t)
        self._pugmark(tiger, t, dt)
        self._call(tiger, t, night, dt)
        self._public(tiger, t, dt)

        ready = []
        while self._queue and self._queue[0][0] <= t:
            _, _, obs, genuine = heapq.heappop(self._queue)
            self.truth_log.append((obs, genuine))
            ready.append(obs)
        return tuple(ready), searches

    # ---- helpers ---------------------------------------------------------
    def _add(self, genuine, kind, source, t_seen, t_reported, x, y, sigma,
             confidence, heading=None):
        x, y = self.world.clamp(float(x), float(y))
        obs = Observation(kind, source, float(t_seen), float(t_reported),
                          float(x), float(y), float(sigma), float(confidence), heading)
        heapq.heappush(self._queue, (obs.t_reported, self._order, obs, genuine))
        self._order += 1

    @staticmethod
    def _near(rng, x, y, sigma):
        """A point with normal (bell curve) error around x, y."""
        return x + rng.normal(0.0, sigma), y + rng.normal(0.0, sigma)

    @staticmethod
    def _in_disc(rng, x, y, radius):
        """A point spread evenly over a circle."""
        r = radius * math.sqrt(rng.random())
        a = rng.random() * 2 * math.pi
        return x + r * math.cos(a), y + r * math.sin(a)

    # ---- the five kinds of evidence --------------------------------------
    def _thermal(self, tiger, drones, t, night):
        cfg, rng = self.cfg, self.thermal_rng
        canopy = self.world.canopy_at(tiger.x, tiger.y)
        records = []
        for d in drones:
            if d.status not in (DroneStatus.FLYING, DroneStatus.RETURNING):
                continue
            radius = d.altitude * cfg.thermal_radius_per_altitude
            distance = math.hypot(tiger.x - d.x, tiger.y - d.y)
            p = 0.0
            if distance <= radius:
                p = thermal_detection_probability(
                    distance, d.altitude, canopy, night, cfg,
                    self.drone_cfg.max_altitude_m)
                if tiger.hidden:
                    p *= cfg.thermal_hidden_factor
            hit = rng.random() < p
            false_alarm = rng.random() < cfg.thermal_false_per_look
            # at most one report per look; a real sighting wins
            if hit or false_alarm:
                if hit:
                    x, y = self._near(rng, tiger.x, tiger.y, cfg.thermal_sigma_m)
                    conf = rng.beta(*THERMAL_TRUE)
                else:
                    x, y = self._in_disc(rng, d.x, d.y, radius)
                    conf = rng.beta(*THERMAL_FALSE)
                self._add(hit, "thermal", d.id, t, t, x, y, cfg.thermal_sigma_m, conf)
            records.append(SearchRecord(t, d.id, d.x, d.y, d.altitude, radius,
                                        hit or false_alarm))
        return tuple(records)

    def _camera(self, tiger, t):
        cfg, rng = self.cfg, self.ambient_rng
        for i, (cx, cy) in enumerate(self._cameras):
            if (math.hypot(tiger.x - cx, tiger.y - cy) > cfg.camera_radius_m
                    or t < self._camera_ready[i]):
                continue
            # One chance per cooldown, hit or miss. So the result does not
            # depend on how many simulation steps the tiger spends in view.
            self._camera_ready[i] = t + cfg.camera_cooldown_s
            if rng.random() < cfg.camera_chance:
                x, y = self._near(rng, tiger.x, tiger.y, cfg.camera_sigma_m)
                self._add(True, "camera", f"CAM-{i + 1:02d}", t, t, x, y,
                          cfg.camera_sigma_m, rng.beta(*CAMERA_TRUE))

    def _pugmark(self, tiger, t, dt):
        cfg, rng, world = self.cfg, self.ambient_rng, self.world
        if tiger.speed <= MOVING_SPEED:
            return
        cell = world.cell(tiger.x, tiger.y)
        if not (world.terrain[cell] in SOFT_GROUND or world.dist_water[cell] <= world.cell_m):
            return
        self._walked_s += dt
        if self._walked_s < cfg.pugmark_every_s:
            return
        self._walked_s -= cfg.pugmark_every_s

        # A new mark. Decide now when (if ever) a patrol will find it: an
        # exponential waiting time is the same as a constant chance per second.
        rate = cfg.pugmark_find_per_hour / 3600.0
        if world.dist_trail[cell] <= TRAIL_BOOST_RANGE_M:
            rate *= TRAIL_BOOST
        if rate <= 0:
            return
        wait = rng.exponential(1.0 / rate)
        if wait > cfg.pugmark_max_age_s:
            return                              # washed away before anyone saw it
        found = t + wait
        age = wait * math.exp(rng.normal(0.0, AGE_NOISE))   # patrol's age guess
        t_seen = max(0.0, found - age)
        heading = tiger.heading + rng.normal(0.0, HEADING_NOISE)
        heading = math.atan2(math.sin(heading), math.cos(heading))
        x, y = self._near(rng, tiger.x, tiger.y, cfg.pugmark_sigma_m)
        # older-looking marks are trusted less
        conf = 0.85 - 0.45 * min(age / cfg.pugmark_max_age_s, 1.0)
        self._add(True, "pugmark", "patrol", t_seen, found, x, y,
                  cfg.pugmark_sigma_m, conf, heading)

    def _call(self, tiger, t, night, dt):
        cfg, rng, world = self.cfg, self.ambient_rng, self.world
        if not night or tiger.mode == "rest":
            return
        if rng.random() >= _chance(cfg.call_per_hour_night, dt):
            return
        listeners = [world.base] + [(v.x, v.y) for v in world.villages]
        if all(math.hypot(tiger.x - x, tiger.y - y) > cfg.call_range_m
               for x, y in listeners):
            return
        x, y = self._near(rng, tiger.x, tiger.y, cfg.call_sigma_m)
        self._add(True, "call", "staff", t, t, x, y, cfg.call_sigma_m,
                  rng.beta(*CALL_TRUE))

    def _public(self, tiger, t, dt):
        cfg, rng, world = self.cfg, self.ambient_rng, self.world
        sigma = cfg.public_sigma_m
        # genuine: someone saw it
        if (world.dist_people[world.cell(tiger.x, tiger.y)] <= cfg.public_range_m
                and rng.random() < _chance(cfg.public_per_hour, dt)):
            x, y = self._near(rng, tiger.x, tiger.y, sigma)
            self._add(True, "public", "public", t, t + rng.uniform(0, cfg.public_delay_s),
                      x, y, sigma, rng.beta(*PUBLIC_TRUE))
        # false: rumour, a dog, a shadow - somewhere around a village
        if world.villages and rng.random() < _chance(cfg.public_false_per_hour, dt):
            v = world.villages[rng.integers(len(world.villages))]
            x, y = self._in_disc(rng, v.x, v.y, v.radius + cfg.public_range_m)
            x, y = self._near(rng, x, y, sigma)
            self._add(False, "public", "public", t, t + rng.uniform(0, cfg.public_delay_s),
                      x, y, sigma, rng.beta(*PUBLIC_FALSE))
