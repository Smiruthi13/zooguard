"""Shared data shapes. These are the contract between the simulator's parts.

Coordinates: x grows right, y grows down, metres from the top-left corner.
Grids are indexed [row, col] = [y // cell_m, x // cell_m].
"""
from dataclasses import dataclass
from enum import Enum, IntEnum

import numpy as np


class Terrain(IntEnum):
    FOREST = 0
    SCRUB = 1
    OPEN = 2
    WATER = 3
    TRAIL = 4
    ROAD = 5
    VILLAGE = 6


@dataclass(frozen=True)
class Village:
    name: str
    x: float
    y: float
    radius: float


@dataclass
class World:
    """A finished map. `sim.world.generate_world(seed, cfg)` builds one."""
    seed: int
    cell_m: float
    terrain: np.ndarray          # uint8 [rows, cols], Terrain values
    canopy: np.ndarray           # float 0..1, how much the tree cover blocks the view
    inside: np.ndarray           # bool, True inside the reserve fence
    dist_water: np.ndarray       # metres from each cell centre to the nearest WATER cell
    dist_people: np.ndarray      # metres to the nearest VILLAGE or ROAD cell, or the base
    dist_trail: np.ndarray       # metres to the nearest TRAIL cell
    villages: list               # list[Village]
    fence_gaps: np.ndarray       # float [n, 2] x, y
    gap_radius: float
    cameras: np.ndarray          # float [n, 2] x, y
    enclosure: tuple             # x, y where the tiger escaped from
    base: tuple                  # x, y of the drone base
    base_guard_radius: float

    @property
    def width(self): return self.terrain.shape[1] * self.cell_m

    @property
    def height(self): return self.terrain.shape[0] * self.cell_m

    def in_bounds(self, x, y):
        return 0 <= x < self.width and 0 <= y < self.height

    def clamp(self, x, y):
        e = 1e-3
        return min(max(x, 0.0), self.width - e), min(max(y, 0.0), self.height - e)

    def cell(self, x, y):
        """(row, col) of a point; points off the map use the nearest edge cell."""
        x, y = self.clamp(x, y)
        return int(y // self.cell_m), int(x // self.cell_m)

    def terrain_at(self, x, y): return Terrain(int(self.terrain[self.cell(x, y)]))

    def canopy_at(self, x, y): return float(self.canopy[self.cell(x, y)])

    def crosses_fence(self, x0, y0, x1, y1):
        return bool(self.inside[self.cell(x0, y0)] != self.inside[self.cell(x1, y1)])

    def near_gap(self, x, y):
        if len(self.fence_gaps) == 0:
            return False
        d = np.hypot(self.fence_gaps[:, 0] - x, self.fence_gaps[:, 1] - y)
        return bool(d.min() <= self.gap_radius)


@dataclass(frozen=True)
class TigerState:
    """The truth. Only the simulator, sensors and scoring code may see this."""
    t: float
    x: float
    y: float
    heading: float               # radians, atan2(dy, dx)
    speed: float
    mode: str                    # "rest" | "roam" | "water" | "retreat"
    hidden: bool                 # lying up in thick cover right now


class DroneStatus(str, Enum):
    READY = "ready"              # on the ground, may launch
    CHARGING = "charging"        # on the ground, battery not full (may launch if it has enough)
    CLIMBING = "climbing"        # above base, going up
    FLYING = "flying"
    RETURNING = "returning"
    LANDING = "landing"          # above base, going down


@dataclass(frozen=True)
class DroneState:
    id: str                      # "D1".."D5"
    x: float
    y: float
    altitude: float
    battery_min: float           # minutes of flight left
    status: DroneStatus
    recalled: bool               # an officer recall is in force
    target: tuple | None         # x, y or None

    @property
    def airborne(self): return self.altitude > 0


@dataclass(frozen=True)
class Command:
    """What a controller (later the AI allocator) may ask of a drone."""
    drone_id: str
    action: str                  # "goto" (launches if on the ground) | "return"
    x: float = 0.0
    y: float = 0.0
    altitude: float | None = None


@dataclass(frozen=True)
class Observation:
    """One piece of evidence. Never says whether it is genuine."""
    kind: str                    # "thermal" | "camera" | "pugmark" | "call" | "public"
    source: str                  # e.g. "D2", "CAM-03", "patrol", "public"
    t_seen: float                # estimated time the tiger was there
    t_reported: float            # when the control room hears about it
    x: float
    y: float
    sigma_m: float               # stated position uncertainty
    confidence: float            # 0..1
    heading: float | None = None # pugmarks only, noisy


@dataclass(frozen=True)
class SearchRecord:
    """One thermal look by one drone, including looks that found nothing."""
    t: float
    drone_id: str
    x: float
    y: float
    altitude: float
    radius: float
    detected: bool


@dataclass(frozen=True)
class StepResult:
    """Everything a controller is allowed to know after a step."""
    t: float
    hour: float                  # clock time, 0..24
    drones: tuple                # tuple[DroneState]
    observations: tuple          # tuple[Observation], those reported this step
    searches: tuple              # tuple[SearchRecord]


def is_night(hour):
    return hour < 6.0 or hour >= 18.0
