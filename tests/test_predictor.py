"""Tests for the movement predictor. All data here is simulated.

None of these train on real data sets: the round trip uses a tiny throw-away
model, and the rest use the saved model in models/.
"""
import inspect

import numpy as np
import pytest
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from ai.predictor import FEATURE_NAMES, MODEL_PATH, MovementPredictor, features
from ai.train_predictor import SPLITS
from sim.types import World
from sim.world import generate_world

NIGHT = 22.0


@pytest.fixture(scope="module")
def world():
    return generate_world(11)


@pytest.fixture(scope="module")
def saved():
    if not MODEL_PATH.exists():
        pytest.skip("no saved model yet: run python -m ai.train_predictor")
    return MovementPredictor.load()


def walk(start, n=31, step=(40.0, 15.0), seed=0):
    """A wobbly straight walk, one point a minute."""
    rng = np.random.default_rng(seed)
    return np.array(start) + np.arange(n)[:, None] * np.array(step) + rng.normal(0, 8, (n, 2))


def turned(world):
    """The same map turned a quarter turn, and the function that turns points with it."""
    def point(p):
        p = np.asarray(p, float)
        return np.stack([p[..., 1], world.width - p[..., 0]], -1)

    grids = {name: np.rot90(getattr(world, name)) for name in
             ("terrain", "canopy", "inside", "dist_water", "dist_people", "dist_trail")}
    new = World(seed=world.seed, cell_m=world.cell_m, villages=[],
                fence_gaps=point(world.fence_gaps), gap_radius=world.gap_radius,
                cameras=point(world.cameras), enclosure=tuple(point(world.enclosure)),
                base=tuple(point(world.base)), base_guard_radius=world.base_guard_radius, **grids)
    return new, point


def test_one_feature_per_name(world):
    row = features(world, walk((1500, 1500)), NIGHT)
    assert row.shape == (len(FEATURE_NAMES),)
    assert len(set(FEATURE_NAMES)) == len(FEATURE_NAMES)


def test_no_hidden_internals():
    # the only inputs are what a tracking drone has
    assert list(inspect.signature(features).parameters) == ["world", "track_xy", "hour"]
    assert list(inspect.signature(MovementPredictor.predict).parameters) == \
        ["self", "world", "track_xy", "hour"]
    secret = ("mode", "goal", "thirst", "shy", "lazi", "pace", "hidden", "personality")
    assert not [n for n in FEATURE_NAMES for word in secret if word in n]


def test_features_do_not_care_which_way_is_north(world):
    track = walk((1800, 1600))
    other, point = turned(world)
    np.testing.assert_allclose(features(world, track, NIGHT),
                               features(other, point(track), NIGHT), atol=1e-6)


def test_forward_is_the_direction_of_travel(world):
    for step in [(50, 0), (0, -50), (-35, 35)]:
        row = dict(zip(FEATURE_NAMES, features(world, walk((2500, 2000), step=step), NIGHT)))
        assert row["move_forward_5min"] > 200
        assert abs(row["move_side_5min"]) < 1e-6


@pytest.mark.parametrize("track", [
    [(0.0, 0.0)],                                   # one point, in the corner
    [(4999.0, 3999.0), (4999.0, 3999.0)],           # not moving, far corner
    [(2000.0, 2000.0)] * 31,                        # lying still
    walk((4900, 3900), n=8),                        # short track, walking off the map
    [(-20.0, 100.0), (-25.0, 90.0), (-10.0, 80.0)], # noise can put a point off the map
])
def test_awkward_tracks_give_usable_answers(world, saved, track):
    assert np.isfinite(features(world, track, 3.0)).all()
    p = saved.predict(world, track, 3.0)
    assert 0 <= p.x < world.width and 0 <= p.y < world.height
    assert 0 <= p.move_chance <= 1 and p.typical_error_m > 0


def test_empty_or_broken_track_is_refused(world):
    for bad in ([], [(np.nan, 1.0)]):
        with pytest.raises(ValueError):
            features(world, bad, NIGHT)


def test_same_input_same_answer(world, saved):
    track = walk((1500, 1500))
    assert saved.predict(world, track, NIGHT) == saved.predict(world, track, NIGHT)
    assert saved.predict(world, track, NIGHT) == MovementPredictor.load().predict(world, track, NIGHT)


def test_maps_are_not_shared_between_splits():
    train, val, test = (set(SPLITS[k]) for k in ("train", "validation", "test"))
    assert not (train & val or train & test or val & test)
    used_elsewhere = {7} | set(range(1000, 1020)) | set(range(2000, 2040))
    assert not (train | val | test) & used_elsewhere


def tiny_bundle():
    X = np.random.default_rng(0).normal(size=(60, len(FEATURE_NAMES)))
    reg = HistGradientBoostingRegressor(max_iter=3).fit(X, X[:, 0])
    cls = HistGradientBoostingClassifier(max_iter=3).fit(X, X[:, 1] > 0)
    return {"forward": reg, "side": reg, "moves": cls, "feature_names": list(FEATURE_NAMES),
            "sklearn_version": sklearn.__version__, "seeds": {}, "metadata": {},
            "base_rate": 0.5, "typical_error_m": 123.0}


def test_save_and_load_round_trip(world, tmp_path):
    first = MovementPredictor(tiny_bundle())
    first.save(tmp_path / "tiny.joblib")
    again = MovementPredictor.load(tmp_path / "tiny.joblib")
    track = walk((1500, 1500))
    assert first.predict(world, track, NIGHT) == again.predict(world, track, NIGHT)


def test_wrong_features_give_a_clear_error():
    bundle = tiny_bundle()
    bundle["feature_names"] = bundle["feature_names"][:-1]
    with pytest.raises(ValueError, match="different features"):
        MovementPredictor(bundle)
