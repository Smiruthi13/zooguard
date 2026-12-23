"""Record a simulation run into one JSON file for the dashboard.

The dashboard loads this file with no server. Its layout:
- "world": the map (terrain, canopy, fence, villages, cameras, ...)
- "frames": what the control room knows at each kept step
  (drone positions, observations, search looks)
- "truth": where the tiger really was, one entry per frame.
  It is kept apart from "frames" so the dashboard can hide it by default.

Every file is labelled as SIMULATED DATA.
"""
import copy
import json
from pathlib import Path

from sim.types import StepResult, TigerState, Terrain, World


LABEL = "SIMULATED DATA - not a real incident"


# --- small helpers: turn NumPy values into plain Python, with rounding ----------
# JSON only knows plain numbers, strings, lists and dicts. NumPy numbers are not
# plain, so each value goes through float(), int() or bool() first.

def _num(value, places):
    """A plain float, rounded to `places` decimals."""
    return float(round(float(value), places))


def _point(x, y, places=1):
    """An [x, y] pair of plain floats."""
    return [_num(x, places), _num(y, places)]


def _target(target):
    """A drone target is either (x, y) or None."""
    if target is None:
        return None
    return _point(target[0], target[1])


def _status(status):
    """DroneStatus is a str Enum; store its plain string value."""
    return str(status.value) if hasattr(status, "value") else str(status)


# --- one dict per kind of record --------------------------------------------------

def _drone_dict(d):
    return {
        "id": str(d.id),
        "x": _num(d.x, 1),
        "y": _num(d.y, 1),
        "altitude": _num(d.altitude, 1),
        "battery_min": _num(d.battery_min, 2),
        "status": _status(d.status),
        "recalled": bool(d.recalled),
        "target": _target(d.target),
    }


def _observation_dict(o):
    # Every field of Observation is kept. The heading can be None (not a pugmark).
    return {
        "kind": str(o.kind),
        "source": str(o.source),
        "t_seen": _num(o.t_seen, 1),
        "t_reported": _num(o.t_reported, 1),
        "x": _num(o.x, 1),
        "y": _num(o.y, 1),
        "sigma_m": _num(o.sigma_m, 1),
        "confidence": _num(o.confidence, 2),
        "heading": None if o.heading is None else _num(o.heading, 2),
    }


def _search_dict(s):
    return {
        "t": _num(s.t, 1),
        "drone_id": str(s.drone_id),
        "x": _num(s.x, 1),
        "y": _num(s.y, 1),
        "altitude": _num(s.altitude, 1),
        "radius": _num(s.radius, 1),
        "detected": bool(s.detected),
    }


def _truth_dict(truth):
    # The truth is written only to the "truth" list, never inside a frame.
    return {
        "t": _num(truth.t, 1),
        "x": _num(truth.x, 1),
        "y": _num(truth.y, 1),
        "mode": str(truth.mode),
        "hidden": bool(truth.hidden),
    }


def _frame_dict(result, observations, searches):
    """One frame: the step's time and drones, plus the evidence collected so far."""
    return {
        "t": _num(result.t, 1),
        "hour": _num(result.hour, 2),
        "drones": [_drone_dict(d) for d in result.drones],
        "observations": list(observations),
        "searches": list(searches),
    }


def _world_dict(world: World):
    """The map. Grids are flattened row by row, so row r, column c is index r*cols + c."""
    rows, cols = world.terrain.shape
    return {
        "seed": int(world.seed),
        "width": _num(world.width, 1),
        "height": _num(world.height, 1),
        "cell_m": _num(world.cell_m, 1),
        "rows": int(rows),
        "cols": int(cols),
        # Terrain names in enum order, so terrain[i] = index into this list.
        "terrain_names": [t.name for t in sorted(Terrain, key=int)],
        "terrain": [int(v) for v in world.terrain.ravel()],
        "canopy": [_num(v, 2) for v in world.canopy.ravel()],
        "inside": [1 if v else 0 for v in world.inside.ravel()],
        "villages": [
            {
                "name": str(v.name),
                "x": _num(v.x, 1),
                "y": _num(v.y, 1),
                "radius": _num(v.radius, 1),
            }
            for v in world.villages
        ],
        "fence_gaps": [_point(x, y) for x, y in world.fence_gaps],
        "gap_radius": _num(world.gap_radius, 1),
        "cameras": [_point(x, y) for x, y in world.cameras],
        "enclosure": _point(world.enclosure[0], world.enclosure[1]),
        "base": _point(world.base[0], world.base[1]),
    }


class ReplayRecorder:
    """Collects steps and writes them as one replay file.

    Usage: create it, call add() once per simulation step, then save().
    """

    def __init__(self, world: World, seed: int, dt: float, start_hour: float, every: int = 3):
        if every < 1:
            raise ValueError("every must be at least 1")
        self.world = world
        self.seed = int(seed)
        self.dt = float(dt)
        self.start_hour = float(start_hour)
        self.every = int(every)

        self._calls = 0              # how many times add() has been called
        self._frames = []            # kept frames (plain dicts)
        self._truth = []             # truth entries, same order as the frames
        self._pending_obs = []       # evidence from skipped steps, waiting for a kept frame
        self._pending_search = []
        self._last = None            # (StepResult, TigerState) from the latest add()
        self._last_kept = False      # was the latest add() kept as a frame?

    def add(self, result: StepResult, truth: TigerState):
        """Record one step. Call this once per step, in time order."""
        index = self._calls
        self._calls += 1

        # Evidence is never dropped: it waits here until a frame is kept.
        self._pending_obs.extend(_observation_dict(o) for o in result.observations)
        self._pending_search.extend(_search_dict(s) for s in result.searches)
        self._last = (result, truth)

        # Keep the first call, then every `every`-th call (index 0, every, 2*every, ...).
        self._last_kept = (index % self.every == 0)
        if self._last_kept:
            self._frames.append(_frame_dict(result, self._pending_obs, self._pending_search))
            self._truth.append(_truth_dict(truth))
            self._pending_obs = []
            self._pending_search = []

    def to_dict(self) -> dict:
        """Build the whole replay as a plain dict. This does not change the recorder."""
        frames = list(self._frames)
        truth = list(self._truth)

        # If the last step was skipped, write it as a final frame so the replay
        # ends on the last known state and keeps its leftover evidence.
        if self._calls and not self._last_kept:
            result, last_truth = self._last
            frames.append(_frame_dict(result, self._pending_obs, self._pending_search))
            truth.append(_truth_dict(last_truth))

        # Copy the lists so the caller can change the result without changing the recorder.
        return {
            "format": "zooguard-replay",
            "version": 1,
            "label": LABEL,
            "seed": self.seed,
            "dt": self.dt,
            "start_hour": self.start_hour,
            "world": _world_dict(self.world),
            "frames": copy.deepcopy(frames),
            "truth": copy.deepcopy(truth),
        }

    def save(self, path, extra=None):
        """Write the replay as UTF-8 JSON, plus any `extra` top-level parts."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        # allow_nan=False makes a NaN or infinity an error, not an invalid file.
        text = json.dumps({**self.to_dict(), **(extra or {})}, separators=(",", ":"), allow_nan=False)
        path.write_text(text, encoding="utf-8")
