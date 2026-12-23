"""The trained movement predictor: where will the tiger be in 15 minutes?

It uses only what a tracking drone could know: its own noisy track of the last
30 minutes (one position a minute), the map, and the clock. It never sees the
tiger's mood, goal, thirst, personality or whether it is hiding.

Everything is measured relative to the tiger's recent direction of travel
("forward" and "side"), not to north. So what is learnt on one map still makes
sense on another. All data is simulated.

SAFETY: a .joblib file can run code when it is opened. Only ever load the model
file that belongs to this repository (made by ai/train_predictor.py).
"""
import math
import warnings
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import sklearn

from sim.types import World, is_night

HORIZON_MIN = 15                 # how far ahead we predict
HISTORY_MIN = 30                 # how much track we look back on
NOISE_M = 15.0                   # error of one tracked position, per axis
MOVE_M = 150.0                   # "will move" means further than this in 15 minutes
CLEAR_M = 60.0                   # a shorter displacement may be nothing but noise
WINDOWS = (2, 5, 15, 30)         # minutes
BEARINGS = tuple(range(0, 360, 45))   # 0 = straight ahead, 90 = to the right on screen
RANGES = (150.0, 400.0, 800.0)
ALONG = np.array([0.25, 0.5, 0.75, 1.0])   # points checked along the way to each spot
LOOK = ("canopy", "cover", "water_change", "people_change", "blocked")
MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "movement_predictor.joblib"

FEATURE_NAMES = (
    [f"move_{part}_{w}min" for w in WINDOWS for part in ("forward", "side", "distance", "speed")]
    + ["straightness_15min", "spread_10min",
       "turn_sin_5min", "turn_cos_5min", "turn_sin_15min", "turn_cos_15min",
       "hour_sin", "hour_cos", "night",
       "here_terrain", "here_canopy", "here_inside_fence",
       "water_m", "people_m", "trail_m", "gap_m", "gap_cos", "gap_sin"]
    + [f"{item}_{b}deg_{int(r)}m" for item in LOOK for b in BEARINGS for r in RANGES]
)


def _moved(track, minutes):
    """(vector, minutes really covered) over the last `minutes` of the track."""
    back = min(minutes, len(track) - 1)
    return track[-1] - track[-1 - back], back


def recent_heading(track_xy) -> float:
    """Direction of travel in radians. Uses a longer look-back if it has barely moved."""
    track = np.asarray(track_xy, float)
    for minutes in (5, 15, 30):
        v, _ = _moved(track, minutes)
        if math.hypot(*v) > CLEAR_M:
            return math.atan2(v[1], v[0])
    v, _ = _moved(track, 5)
    return math.atan2(v[1], v[0])


def features(world: World, track_xy, hour: float) -> np.ndarray:
    """Turn (map, noisy track, clock time) into one row of numbers, see FEATURE_NAMES.

    `track_xy` is [[x, y], ...], one per minute, oldest first, newest last.
    """
    track = np.asarray(track_xy, float)
    if track.ndim != 2 or track.shape[1] != 2 or len(track) == 0 or not np.isfinite(track).all():
        raise ValueError("track_xy must be a non-empty list of finite (x, y) points")
    track = track[-(HISTORY_MIN + 1):]
    here = track[-1]
    heading = recent_heading(track)
    forward = np.array([math.cos(heading), math.sin(heading)])
    side = np.array([-forward[1], forward[0]])
    steps = np.linalg.norm(np.diff(track, axis=0), axis=1)     # metres in each minute

    values = []
    for w in WINDOWS:
        v, back = _moved(track, w)
        speed = steps[-back:].mean() if back else 0.0
        values += [v @ forward, v @ side, math.hypot(*v), speed]

    v15, back = _moved(track, 15)
    walked = steps[-back:].sum() if back else 0.0
    values.append(math.hypot(*v15) / walked if walked > 0 else 0.0)
    values.append(float(np.linalg.norm(track[-11:].std(axis=0))))

    # turning: how the direction before differs from the direction now
    for w in (5, 15):
        recent, back = _moved(track, w)
        earlier = track[-1 - back] - track[-1 - min(2 * w, len(track) - 1)]
        angle = 0.0
        if math.hypot(*recent) > 0 and math.hypot(*earlier) > 0:
            angle = math.atan2(recent[1], recent[0]) - math.atan2(earlier[1], earlier[0])
        values += [math.sin(angle), math.cos(angle)]

    clock = 2 * math.pi * hour / 24
    values += [math.sin(clock), math.cos(clock), float(is_night(hour % 24))]

    cell = world.cell(*here)
    values += [float(world.terrain[cell]), world.canopy[cell], float(world.inside[cell]),
               world.dist_water[cell], world.dist_people[cell], world.dist_trail[cell]]
    if len(world.fence_gaps):
        to_gap = world.fence_gaps - here
        gap = to_gap[np.argmin(np.hypot(to_gap[:, 0], to_gap[:, 1]))]
        angle = math.atan2(gap[1], gap[0]) - heading
        values += [math.hypot(*gap), math.cos(angle), math.sin(angle)]
    else:
        values += [math.hypot(world.width, world.height), 0.0, 0.0]

    # look around: 8 directions x 3 distances, all worked out in one go
    angles = heading + np.radians(BEARINGS)
    unit = np.stack([np.cos(angles), np.sin(angles)], axis=1)            # [8, 2]
    reach = np.outer(RANGES, ALONG)                                      # [3, 4]
    points = here + unit[:, None, None, :] * reach[None, :, :, None]     # [8, 3, 4, 2]
    rows, cols = world.terrain.shape
    r = np.clip((points[..., 1] // world.cell_m).astype(int), 0, rows - 1)
    c = np.clip((points[..., 0] // world.cell_m).astype(int), 0, cols - 1)
    r_end, c_end = r[..., -1], c[..., -1]                                # the spot itself
    end = points[..., -1, :]
    off_map = ((end < 0) | (end >= (world.width, world.height))).any(axis=-1)
    blocked = off_map | (world.inside[r_end, c_end] != world.inside[cell])
    for grid in (world.canopy[r_end, c_end],
                 (world.canopy[r, c] > 0.5).mean(axis=-1),     # share of the way in thick cover
                 world.dist_water[r_end, c_end] - world.dist_water[cell],
                 world.dist_people[r_end, c_end] - world.dist_people[cell],
                 blocked.astype(float)):
        values += grid.ravel().tolist()
    return np.array(values, float)


def to_map(track_xy, forward_m, side_m):
    """Turn a (forward, side) displacement back into map coordinates (x, y)."""
    track = np.asarray(track_xy, float)
    h = recent_heading(track)
    x, y = track[-1]
    return (x + forward_m * math.cos(h) - side_m * math.sin(h),
            y + forward_m * math.sin(h) + side_m * math.cos(h))


@dataclass(frozen=True)
class Prediction:
    x: float                  # expected position in 15 minutes, metres
    y: float
    move_chance: float        # 0..1, chance it moves more than 150 m
    typical_error_m: float    # half of the validation predictions were closer than this


class MovementPredictor:
    """The three trained models. See the SAFETY note at the top before loading a file."""

    def __init__(self, bundle: dict):
        if list(bundle["feature_names"]) != FEATURE_NAMES:
            raise ValueError("the saved model was trained on different features from the ones "
                             "this code makes; retrain with: python -m ai.train_predictor")
        if bundle["sklearn_version"] != sklearn.__version__:
            warnings.warn(f"model saved with scikit-learn {bundle['sklearn_version']}, "
                          f"running {sklearn.__version__}; retrain if results look wrong")
        self.bundle = bundle

    @classmethod
    def load(cls, path=MODEL_PATH):
        return cls(joblib.load(path))

    def save(self, path=MODEL_PATH):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.bundle, path, compress=3)

    def predict(self, world: World, track_xy, hour: float) -> Prediction:
        row = features(world, track_xy, hour)[None, :]
        forward = float(self.bundle["forward"].predict(row)[0])
        side = float(self.bundle["side"].predict(row)[0])
        x, y = world.clamp(*to_map(track_xy, forward, side))
        chance = float(self.bundle["moves"].predict_proba(row)[0, 1])
        return Prediction(float(x), float(y), chance, float(self.bundle["typical_error_m"]))
