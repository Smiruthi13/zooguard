"""The five drones: how they move, use battery, charge and obey recalls.

Flight pattern: climb straight up over the base, fly level to the target,
fly back, land straight down. Horizontal flight only happens at or above the
minimum tiger distance, so the drone is never too close to the tiger, even
when nobody knows where the tiger is.
"""
import math

from sim.config import DroneConfig
from sim.types import Command, DroneState, DroneStatus, World

# A long step is cut into pieces this short, so the battery is checked often.
SUBSTEP_S = 1.0
# How long a drone must be able to stay at the target for a launch to be worth it.
MIN_TIME_ON_STATION_S = 120.0


class _Drone:
    """The changing facts about one drone (only DroneFleet touches this)."""

    def __init__(self, drone_id, x, y, battery):
        self.id = drone_id
        self.x, self.y = x, y
        self.alt = 0.0
        self.battery = battery       # minutes of flight left
        self.in_air = False          # true from launch until touchdown
        self.climbing = False        # going straight up before flying anywhere
        self.going_home = False
        self.low_battery = False     # turned back by the battery rule
        self.recalled = False        # officer recall in force
        self.target = None           # (x, y) asked for by the last goto
        self.target_alt = 0.0

    def head_home(self):
        if self.in_air:
            self.going_home = True
            self.climbing = False


class DroneFleet:
    def __init__(self, world: World, cfg: DroneConfig):
        self.world = world
        self.cfg = cfg
        bx, by = world.base
        self._drones = {}
        for i in range(cfg.count):
            drone_id = f"D{i + 1}"
            self._drones[drone_id] = _Drone(drone_id, bx, by, cfg.flight_minutes)
        # (drone id, battery minutes left) at every touchdown
        self.landings = []

    # ---- orders -------------------------------------------------------

    def command(self, cmd: Command) -> bool:
        """Carry out a controller's order. Returns False if it is refused."""
        d = self._find(cmd.drone_id)
        numbers = [cmd.x, cmd.y] + ([] if cmd.altitude is None else [cmd.altitude])
        if not all(math.isfinite(n) for n in numbers):
            raise ValueError("command values must be finite numbers")

        if cmd.action == "return":
            d.head_home()
            return True
        if cmd.action != "goto":
            raise ValueError(f"unknown action: {cmd.action!r}")

        if d.recalled:
            return False
        x, y = self.world.clamp(cmd.x, cmd.y)
        alt = self.cfg.default_altitude_m if cmd.altitude is None else cmd.altitude
        alt = min(max(alt, self.cfg.min_tiger_distance_m), self.cfg.max_altitude_m)

        if d.in_air:
            self._check_battery(d)
            if d.low_battery:
                return False
            # A drone that is low over the base must climb again before moving.
            if d.alt < self.cfg.min_tiger_distance_m:
                d.climbing = True
        else:
            if not self._can_launch(d, x, y, alt):
                return False
            d.in_air = True
            d.climbing = True

        d.going_home = False
        d.target = (x, y)
        d.target_alt = alt
        return True

    def recall(self, drone_id: str):
        """Officer recall. Always works and stays on until release()."""
        d = self._find(drone_id)
        d.recalled = True
        d.head_home()

    def release(self, drone_id: str):
        """Lift the recall. A drone still in the air keeps flying home
        unless it is given a new goto."""
        self._find(drone_id).recalled = False

    # ---- time ---------------------------------------------------------

    def step(self, dt: float):
        """Move every drone forward by dt seconds."""
        if not math.isfinite(dt) or dt < 0:
            raise ValueError("dt must be a finite number, zero or more")
        if dt == 0:
            return
        pieces = math.ceil(dt / SUBSTEP_S)
        for _ in range(pieces):
            for d in self._drones.values():
                self._advance(d, dt / pieces)

    def _advance(self, d, seconds):
        """Move one drone. Time left over from one phase goes into the next."""
        if d.in_air:
            self._check_battery(d)
        left = seconds
        while left > 1e-9:
            if not d.in_air:
                self._charge(d, left)
                return
            used = self._fly(d, left)
            d.battery -= used / 60.0
            left -= used

    def _fly(self, d, left):
        """Do one phase of flight for at most `left` seconds; return time used."""
        climb = self.cfg.climb_speed

        if d.going_home and (d.x, d.y) == tuple(self.world.base):
            # over the base: go straight down
            used = min(left, d.alt / climb)
            d.alt = max(0.0, d.alt - climb * used)
            if d.alt <= 1e-9:
                self._touch_down(d, d.battery - used / 60.0)
            return used

        if d.going_home:
            # fly level to the base; stop early on arrival so we can descend
            used = min(left, self._distance(d, self.world.base) / self.cfg.cruise_speed)
            self._move_towards(d, self.world.base, used)
            return used

        if d.climbing:
            # (a new, lower goto may leave us already high enough: no time used,
            # and the flying phase below then brings the height down gradually)
            used = min(left, max(0.0, d.target_alt - d.alt) / climb)
            d.alt += climb * used
            if d.alt >= d.target_alt - 1e-9:
                d.climbing = False
            return used

        # flying to the target (or hovering there), adjusting height on the way
        self._move_towards(d, d.target, left)
        change = d.target_alt - d.alt
        d.alt += max(-climb * left, min(climb * left, change))
        return left

    def _move_towards(self, d, point, seconds):
        distance = self._distance(d, point)
        reach = self.cfg.cruise_speed * seconds
        if distance <= reach + 1e-9:
            d.x, d.y = point[0], point[1]   # arrive exactly, never overshoot
        else:
            d.x += (point[0] - d.x) * reach / distance
            d.y += (point[1] - d.y) * reach / distance

    def _touch_down(self, d, battery_left):
        self.landings.append((d.id, battery_left))
        d.alt = 0.0
        d.in_air = False
        d.climbing = False
        d.going_home = False
        d.low_battery = False
        d.target = None

    def _charge(self, d, seconds):
        per_second = self.cfg.flight_minutes / (self.cfg.recharge_minutes * 60.0)
        d.battery = min(self.cfg.flight_minutes, d.battery + per_second * seconds)

    # ---- battery rules ------------------------------------------------

    def _seconds_to_land(self, x, y, alt):
        bx, by = self.world.base
        return math.hypot(x - bx, y - by) / self.cfg.cruise_speed + alt / self.cfg.climb_speed

    def _check_battery(self, d):
        """Turn the drone back while it can still land with the reserve.

        In one substep the battery drops by one substep, and the trip home can
        grow by two (flying further away AND climbing higher). So we turn back
        when the spare time is under three substeps (plus a rounding cushion).
        """
        spare = ((d.battery - self.cfg.reserve_minutes) * 60.0
                 - self._seconds_to_land(d.x, d.y, d.alt))
        if spare < 3 * SUBSTEP_S + 0.1:
            d.low_battery = True
            d.head_home()

    def _can_launch(self, d, x, y, alt):
        """Enough for the round trip, the time on station and the reserve?"""
        needed = (2 * self._seconds_to_land(x, y, alt)
                  + MIN_TIME_ON_STATION_S
                  + self.cfg.reserve_minutes * 60.0)
        return d.battery * 60.0 >= needed

    # ---- reading ------------------------------------------------------

    def minutes_to_land(self, state: DroneState) -> float:
        """Minutes for this drone to fly home and land (0 on the ground)."""
        if state.status in (DroneStatus.READY, DroneStatus.CHARGING):
            return 0.0
        return self._seconds_to_land(state.x, state.y, state.altitude) / 60.0

    def states(self) -> tuple:
        return tuple(self._snapshot(d) for d in self._drones.values())

    def _snapshot(self, d):
        if not d.in_air:
            full = d.battery >= self.cfg.flight_minutes - 1e-9
            status = DroneStatus.READY if full else DroneStatus.CHARGING
            target = None
        elif d.going_home:
            at_base = (d.x, d.y) == tuple(self.world.base)
            status = DroneStatus.LANDING if at_base else DroneStatus.RETURNING
            target = tuple(self.world.base)
        else:
            status = DroneStatus.CLIMBING if d.climbing else DroneStatus.FLYING
            target = d.target
        return DroneState(d.id, d.x, d.y, d.alt, d.battery, status, d.recalled, target)

    def _find(self, drone_id):
        if drone_id not in self._drones:
            raise ValueError(f"unknown drone: {drone_id!r}")
        return self._drones[drone_id]

    @staticmethod
    def _distance(d, point):
        return math.hypot(point[0] - d.x, point[1] - d.y)
