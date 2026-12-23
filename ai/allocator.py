"""Who goes where? Gives every drone a role and a target.

About twice a minute:
1. SITUATION  contact (seen in the last few minutes), lost (seen in the last
              half hour) or searching.
2. TARGETS    Each role gets the spot with the best chance of a sighting, judged
              by the estimator's dots. Each role judges differently:
                tracker   where the tiger is now
                scout     the likely area the tracker cannot see, from higher up;
                          during contact, ahead of the tiger
                watcher   open spots, trails and water it may reach in 12 minutes
                guardian  the village or road side it may reach in 25 minutes
3. MATCHING   Try every way of giving the roles to the available drones, score
              each one (chance of a sighting, travel time, battery, who saw it
              last) and take the best total. With 5 drones that is at most 120 ways.
4. BATTERIES  Keep one charged drone at base as the Reserve, and launch it early
              enough to reach the Tracker before the Tracker must leave.

It only uses reports, the map and drone states, never the tiger's true position.
"""
from dataclasses import dataclass
from itertools import permutations

import numpy as np

from sim.config import DroneConfig
from sim.sensors import thermal_detection_probability
from sim.types import Command, DroneStatus, StepResult, Terrain, World, is_night

GROUNDED = (DroneStatus.READY, DroneStatus.CHARGING)
GOING_HOME = (DroneStatus.RETURNING, DroneStatus.LANDING)


@dataclass(frozen=True)
class AllocatorConfig:
    decide_every_s: float = 60.0      # while searching or lost
    decide_contact_s: float = 20.0    # with contact
    contact_s: float = 600.0          # seen this recently: "contact"
    lost_s: float = 1800.0            # seen this recently: "lost"
    scout_ahead_min: float = 3.0      # during contact, look this far ahead of the tiger
    watcher_ahead_min: float = 12.0   # wait where the tiger may be this much later
    watcher_contact_min: float = 12.0 # the same, during contact
    dots: int = 400                   # dots used to judge targets
    candidates: int = 60              # spots considered per role
    looks: int = 6                    # judge a spot by this many looks (one minute)
    switch_gain: float = 1.25         # a new spot must be this much better to change course
    travel_half_min: float = 6.0      # a spot this far away is worth half as much
    min_launch_min: float = 24.0      # charge at least this much before a normal launch
    min_relief_min: float = 14.0      # enough to relieve the Tracker, or if nobody is up
    launch_gap_min: float = 0.0       # wait between launches, so batteries run low at different times
    relief_margin_min: float = 1.5    # relief arrives at least this much early
    max_searching: int = 4            # most drones in the air without contact
    max_tracking: int = 3             # most drones in the air with contact (saves relief batteries)
    altitude: tuple = (("tracker", 60.0), ("scout", 100.0), ("watcher", 70.0), ("guardian", 90.0))


@dataclass(frozen=True)
class Assignment:
    """One drone's job, with the reasons the dashboard shows."""
    drone_id: str
    role: str                   # tracker | scout | watcher | guardian | relief | reserve
    x: float | None
    y: float | None
    chance: float               # chance of a sighting there within a minute, if the map is right
    travel_min: float
    terrain: str
    text: str


# How much each role matters in each situation; also the order in which roles are filled.
IMPORTANCE = {
    "contact": {"tracker": 6.0, "scout": 2.0, "watcher": 1.5, "guardian": 1.0},
    "lost": {"tracker": 3.0, "scout": 2.5, "watcher": 1.5, "guardian": 1.0},
    "searching": {"scout": 2.0, "tracker": 2.0, "watcher": 1.5, "guardian": 1.0},
}
JOB = {
    "tracker": {"contact": "Hold contact from a safe height", "lost": "Search near where it was last seen",
                "searching": "Check the most likely spot"},
    "scout": {"contact": "Check ahead of the tiger", "lost": "Sweep the rest of the likely area",
              "searching": "Sweep the likely area from higher up"},
    "watcher": {"contact": "Wait where it is likely to come out", "lost": "Wait where it is likely to come out",
                "searching": "Watch open spots, trails and water"},
    "guardian": {"contact": "Cover the village side", "lost": "Cover the village side",
                 "searching": "Patrol the village and road side"},
}


class SwarmAllocator:
    def __init__(self, world: World, fleet_minutes_to_land, seed: int = 0,
                 cfg: AllocatorConfig = AllocatorConfig(), drone_cfg: DroneConfig = DroneConfig()):
        self.world, self.cfg, self.drone = world, cfg, drone_cfg
        self.minutes_to_land = fleet_minutes_to_land
        self.rng = np.random.default_rng(seed)
        self.altitude = dict(cfg.altitude)
        self.next_decision = 0.0
        self.sightings = []             # (time, drone or camera id) of believable sightings
        self.targets = {}               # role -> (x, y) currently in use
        self.roles = {}                 # drone id -> role
        self.assignments = ()
        self.last_launch = 0.0
        self.situation = "searching"
        self.village_risk = 0.0         # chance it is near people within 25 minutes

    # ---------- main entry ----------
    def commands(self, result: StepResult, estimator):
        """Orders for the next step. Call once per step, after estimator.update()."""
        news = self._note_sightings(result, estimator)
        if result.t < self.next_decision and not news:
            return []
        self.situation = self._situation(result.t)
        contact = self.situation == "contact"
        self.next_decision = result.t + (self.cfg.decide_contact_s if contact else self.cfg.decide_every_s)
        spots = self._role_targets(result, estimator)
        return self._match(result, spots)

    def _note_sightings(self, result, estimator):
        found = False
        for reason in estimator.sightings_since(self.sightings[-1][0] if self.sightings else -1.0):
            self.sightings.append(reason)
            found = True
        return found

    def _situation(self, t):
        if not self.sightings:
            return "searching"
        age = t - self.sightings[-1][0]
        return "contact" if age <= self.cfg.contact_s else "lost" if age <= self.cfg.lost_s else "searching"

    # ---------- targets ----------
    def _chances(self, spots, dots, altitude, hour):
        """[spot, dot] chance of at least one hit in a minute of looking."""
        dx = spots[:, None, 0] - dots.x[None, :]
        dy = spots[:, None, 1] - dots.y[None, :]
        canopy = self.world.canopy[self._cells(dots.x, dots.y)]
        p = thermal_detection_probability(np.sqrt(dx * dx + dy * dy), altitude, canopy[None, :],
                                          is_night(hour), self._sensor, self.drone.max_altitude_m)
        p = p * np.where(dots.hidden, self._sensor.thermal_hidden_factor, 1.0)[None, :]
        return 1 - (1 - p) ** self.cfg.looks

    def _cells(self, x, y):
        w = self.world
        rows, cols = w.terrain.shape
        return (np.clip(y / w.cell_m, 0, rows - 1).astype(int), np.clip(x / w.cell_m, 0, cols - 1).astype(int))

    def _role_targets(self, result, estimator):
        """Best spot for each role: {role: (x, y, chance)}."""
        self._sensor = estimator.sensor
        cfg, w = self.cfg, self.world
        wait = cfg.watcher_contact_min if self.situation == "contact" else cfg.watcher_ahead_min
        now, ahead, soon, later = estimator.look_ahead((0, cfg.scout_ahead_min, wait, 25), cfg.dots, self.rng)
        near_people = w.dist_people[self._cells(later.x, later.y)] < 400
        self.village_risk = float(near_people.mean())

        out = {}
        unseen = np.ones(cfg.dots)              # share of each dot nobody is covering yet
        for role in ("tracker", "scout", "watcher", "guardian"):
            if role == "tracker":
                dots, worth = now, np.ones(cfg.dots)
            elif role == "scout":
                dots, worth = (ahead if self.situation == "contact" else now), unseen
            elif role == "watcher":
                dots, worth = soon, unseen
            else:
                dots, worth = later, np.where(near_people, 1.0, 0.02)

            pick = self.rng.integers(cfg.dots, size=cfg.candidates)
            if role == "guardian" and near_people.any():
                pick = self.rng.choice(np.flatnonzero(near_people), cfg.candidates)
            spots = np.column_stack([dots.x[pick], dots.y[pick]])
            spots = spots + self.rng.normal(0, 30, spots.shape)
            if role == "watcher":               # only places with a clear view
                terrain, canopy = w.terrain[self._cells(*spots.T)], w.canopy[self._cells(*spots.T)]
                clear = (terrain == Terrain.TRAIL) | (terrain == Terrain.WATER) | (canopy < 0.35)
                spots = spots[clear] if clear.any() else spots
            elif role == "guardian" and not near_people.any():
                # the tiger is far from people: wait by the village it is closest to
                x, y = np.median(later.x), np.median(later.y)
                v = min(w.villages, key=lambda v: np.hypot(v.x - x, v.y - y))
                away = max(np.hypot(x - v.x, y - v.y), 1.0)
                spots = np.array([[v.x + (x - v.x) / away * (v.radius + 200),
                                   v.y + (y - v.y) / away * (v.radius + 200)]])
            old = self.targets.get(role)
            if old is not None:
                spots = np.vstack([old, spots])
            chance = self._chances(spots, dots, self.altitude[role], result.hour)
            score = chance @ worth
            best = int(np.argmax(score))
            # stay on course unless somewhere is clearly better
            if old is not None and score[0] * cfg.switch_gain >= score[best]:
                best = 0
            x, y = w.clamp(*map(float, spots[best]))
            self.targets[role] = (x, y)
            out[role] = (x, y, float(chance[best].mean()))
            if role in ("tracker", "scout"):    # do not send two drones to do one job
                unseen = unseen * (1 - chance[best])
        return out

    # ---------- matching ----------
    def _travel_min(self, d, x, y, altitude):
        climb = max(0.0, altitude - d.altitude) if d.status in GROUNDED + (DroneStatus.CLIMBING,) else 0.0
        return (np.hypot(d.x - x, d.y - y) / self.drone.cruise_speed + climb / self.drone.climb_speed) / 60

    def _time_there(self, d, x, y, altitude):
        """Minutes this drone could stay at a spot before it must fly home."""
        bx, by = self.world.base
        home = (np.hypot(x - bx, y - by) / self.drone.cruise_speed + altitude / self.drone.climb_speed) / 60
        return d.battery_min - self.drone.reserve_minutes - self._travel_min(d, x, y, altitude) - home

    def _match(self, result, spots):
        cfg, order = self.cfg, IMPORTANCE[self.situation]
        usable = [d for d in result.drones if not d.recalled and d.status not in GOING_HOME]
        flying = [d for d in usable if d.status not in GROUNDED]
        waiting = sorted((d for d in usable if d.status in GROUNDED and d.battery_min >= cfg.min_relief_min),
                         key=lambda d: -d.battery_min)
        charged = [d for d in waiting if d.battery_min >= cfg.min_launch_min]

        # How many may fly, and is one charged drone left behind as the Reserve?
        limit = cfg.max_searching if self.situation == "searching" else cfg.max_tracking
        spare = min(len(charged), max(0, len(waiting) - 1))
        launch = min(max(0, limit - len(flying)), spare)
        if cfg.launch_gap_min and flying:
            launch = min(launch, 1) if result.t - self.last_launch >= 60 * cfg.launch_gap_min else 0
        if not flying and waiting:              # nobody up: the Reserve has to go
            launch = max(launch, 1)
        crew = flying + waiting[:launch]
        roles = list(order)[:max(1, len(crew))]

        chosen, best = (), -np.inf
        last_seen_by = self.sightings[-1][1] if self.sightings else None
        if crew:
            value = np.array([[self._value(d, r, spots[r], order[r], last_seen_by) for r in roles] for d in crew])
            for who in permutations(range(len(crew)), len(roles)):
                total = value[list(who), range(len(roles))].sum()
                if total > best:
                    best, chosen = total, who

        jobs = {crew[i].id: (crew[i], r) for i, r in zip(chosen, roles)}
        self._relieve_tracker(jobs, waiting, spots)
        return self._orders(result, jobs, spots)

    def _value(self, d, role, spot, importance, last_seen_by):
        x, y, _ = spot
        altitude = self.altitude[role]
        value = importance / (1 + self._travel_min(d, x, y, altitude) / self.cfg.travel_half_min)
        value *= np.clip(self._time_there(d, x, y, altitude) / 5, 0.05, 1)     # too little battery left
        if self.roles.get(d.id) == role:
            value *= 1.15                       # avoid pointless swapping
        if role == "tracker" and d.id == last_seen_by and self.situation == "contact":
            value *= 1.5                        # whoever sees the tiger becomes Tracker
        return value

    def _relieve_tracker(self, jobs, waiting, spots):
        """Send the Reserve so that it arrives before the Tracker has to leave."""
        tracker = next((d for d, r in jobs.values() if r == "tracker"), None)
        ready = [d for d in waiting if d.id not in jobs]
        if tracker is None or tracker.status in GROUNDED or not ready:
            return
        x, y, _ = spots["tracker"]
        left = tracker.battery_min - self.drone.reserve_minutes - self.minutes_to_land(tracker)
        relief = max(ready, key=lambda d: d.battery_min)
        if left <= self._travel_min(relief, x, y, self.altitude["tracker"]) + self.cfg.relief_margin_min:
            jobs[relief.id] = (relief, "relief")

    def _orders(self, result, jobs, spots):
        orders, notes = [], []
        for d in result.drones:
            if d.id in jobs:
                role = jobs[d.id][1]
                place = "tracker" if role == "relief" else role
                x, y, chance = spots[place]
                minutes = float(self._travel_min(d, x, y, self.altitude[place]))
                terrain = self.world.terrain_at(x, y).name.lower()
                job = "Take over before the Tracker's battery runs low" if role == "relief" \
                    else JOB[role][self.situation]
                notes.append(Assignment(d.id, role, x, y, chance, minutes, terrain,
                    f"{job}. {minutes:.0f} min away, {terrain}, {chance:.0%} chance of a sighting per minute."))
                if d.status in GROUNDED:
                    self.last_launch = result.t
                orders.append(Command(d.id, "goto", x, y, self.altitude[place]))
            elif d.recalled:
                notes.append(self._idle(d, "Recalled by an officer."))
            elif d.status in GOING_HOME:
                notes.append(self._idle(d, "Flying home to charge."))
            elif d.status in GROUNDED:
                notes.append(self._idle(d, f"At base, {d.battery_min:.0f} min of battery, ready to relieve the Tracker."
                                        if d.battery_min >= self.cfg.min_relief_min else "Charging at base."))
            else:
                notes.append(self._idle(d, "No job left: going home to save battery."))
                orders.append(Command(d.id, "return"))
        self.roles = {a.drone_id: a.role for a in notes}
        self.assignments = tuple(notes)
        return orders

    @staticmethod
    def _idle(d, text):
        return Assignment(d.id, "reserve", None, None, 0.0, 0.0, "base", text)
