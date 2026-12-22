"""Tests for sim/replay.py: the replay file the dashboard loads.

Each test builds a tiny World by hand, so these tests do not need sim/world.py.
"""
import json

import numpy as np

from sim.replay import ReplayRecorder
from sim.types import DroneState, DroneStatus, Observation, SearchRecord, StepResult, TigerState, Village, World


def make_world():
    """A 4 x 5 grid of 50 m cells (200 m high, 250 m wide), all forest and inside the fence."""
    return World(
        seed=7,
        cell_m=50.0,
        terrain=np.zeros((4, 5), dtype=np.uint8),
        canopy=np.full((4, 5), 0.5),
        inside=np.ones((4, 5), dtype=bool),
        dist_water=np.zeros((4, 5)),
        dist_people=np.zeros((4, 5)),
        dist_trail=np.zeros((4, 5)),
        villages=[Village("Demo Village", 40.0, 40.0, 30.0)],
        fence_gaps=np.array([[100.0, 50.0]]),
        gap_radius=125.0,
        cameras=np.array([[10.0, 20.0]]),
        enclosure=(50.0, 50.0),
        base=(100.0, 100.0),
        base_guard_radius=200.0,
    )


def make_step(t, n_obs=1, n_search=1):
    """One simulation step with one drone, n_obs observations and n_search searches."""
    drone = DroneState(
        id="D1", x=10.0, y=20.0, altitude=80.0, battery_min=25.0,
        status=DroneStatus.FLYING, recalled=False, target=(30.0, 40.0),
    )
    obs = tuple(
        Observation(kind="thermal", source="D1", t_seen=t, t_reported=t,
                    x=1.0, y=2.0, sigma_m=15.0, confidence=0.8)
        for _ in range(n_obs)
    )
    looks = tuple(
        SearchRecord(t=t, drone_id="D1", x=10.0, y=20.0, altitude=80.0,
                     radius=40.0, detected=False)
        for _ in range(n_search)
    )
    return StepResult(t=t, hour=17.0, drones=(drone,), observations=obs, searches=looks)


def make_truth(t):
    """The hidden tiger position for step t. Only the truth list may hold this."""
    return TigerState(t=t, x=777.7, y=333.3, heading=0.0, speed=0.9,
                      mode="retreat", hidden=True)


def make_recorder(every=3):
    return ReplayRecorder(make_world(), seed=7, dt=10.0, start_hour=17.0, every=every)


def run_steps(rec, count):
    """Feed `count` steps, times 0, 10, 20, ..."""
    for i in range(count):
        rec.add(make_step(i * 10.0), make_truth(i * 10.0))


def test_json_round_trip(tmp_path):
    # Save to a file, read it back, and check it matches to_dict() exactly.
    rec = make_recorder()
    run_steps(rec, 5)
    path = tmp_path / "nested" / "replay.json"   # parent folder does not exist yet
    rec.save(path)

    loaded = json.loads(path.read_text(encoding="utf-8"))
    assert loaded == rec.to_dict()
    assert loaded["format"] == "zooguard-replay"
    assert loaded["version"] == 1
    assert loaded["label"] == "SIMULATED DATA - not a real incident"


def test_no_lost_observations_or_searches():
    # With every=3, steps 1 and 2 are skipped. Their evidence must move to the next kept frame.
    rec = make_recorder(every=3)
    run_steps(rec, 10)
    d = rec.to_dict()

    total_obs = sum(len(f["observations"]) for f in d["frames"])
    total_search = sum(len(f["searches"]) for f in d["frames"])
    assert total_obs == 10
    assert total_search == 10

    # Step 1's observation (t=10) is held and shows up in the frame kept at step 3 (t=30).
    times_in_frame_2 = [o["t_seen"] for o in d["frames"][1]["observations"]]
    assert times_in_frame_2 == [10.0, 20.0, 30.0]


def test_frame_count_keeps_first_then_every_nth():
    # 10 calls with every=3 keep calls 0, 3, 6, 9: that is 4 frames, and nothing is left over.
    rec = make_recorder(every=3)
    run_steps(rec, 10)
    assert len(rec.to_dict()["frames"]) == 4

    # 11 calls: call 10 is skipped, so it becomes a final frame. That gives 5 frames.
    rec2 = make_recorder(every=3)
    run_steps(rec2, 11)
    d2 = rec2.to_dict()
    assert len(d2["frames"]) == 5
    assert d2["frames"][-1]["t"] == 100.0   # the final frame is the last step


def test_truth_length_equals_frames():
    for count in (1, 10, 11):
        rec = make_recorder(every=3)
        run_steps(rec, count)
        d = rec.to_dict()
        assert len(d["truth"]) == len(d["frames"])


def test_repeated_to_dict_equal():
    # Calling to_dict() twice gives the same answer, with or without a leftover final frame.
    for count in (10, 11):
        rec = make_recorder(every=3)
        run_steps(rec, count)
        assert rec.to_dict() == rec.to_dict()


def test_numpy_scalar_inputs(tmp_path):
    # tmp_path is pytest's temporary folder for this test.
    # NumPy numbers and booleans must come out as plain Python values.
    drone = DroneState(
        id="D2", x=np.float64(12.34), y=np.float32(5.5), altitude=np.float64(80.0),
        battery_min=np.float64(20.123), status=DroneStatus.CLIMBING,
        recalled=np.bool_(True), target=(np.float64(1.0), np.float64(2.0)),
    )
    obs = Observation(kind="camera", source="CAM-03", t_seen=np.float64(30.0),
                      t_reported=np.int64(40), x=np.float64(1.0), y=np.float64(2.0),
                      sigma_m=np.float64(15.0), confidence=np.float64(0.5),
                      heading=np.float64(1.2345))
    look = SearchRecord(t=np.float64(30.0), drone_id="D2", x=np.float64(3.0),
                        y=np.float64(4.0), altitude=np.float64(80.0),
                        radius=np.float64(40.0), detected=np.bool_(False))
    result = StepResult(t=np.float64(30.0), hour=np.float64(17.5), drones=(drone,),
                        observations=(obs,), searches=(look,))
    truth = TigerState(t=np.float64(30.0), x=np.float64(9.0), y=np.float64(8.0),
                       heading=0.0, speed=0.9, mode="roam", hidden=np.bool_(False))

    rec = make_recorder()
    rec.add(result, truth)
    d = rec.to_dict()

    # json.dumps with allow_nan=False raises if a NumPy type or NaN is left in the dict.
    json.dumps(d, allow_nan=False)   # raises TypeError or ValueError if anything is not plain

    frame = d["frames"][0]
    assert type(frame["t"]) is float
    assert type(frame["drones"][0]["recalled"]) is bool
    assert type(frame["drones"][0]["battery_min"]) is float
    assert frame["drones"][0]["status"] == "climbing"       # enum stored as its string value
    assert type(frame["observations"][0]["t_reported"]) is float
    assert type(frame["searches"][0]["detected"]) is bool
    assert type(d["truth"][0]["hidden"]) is bool

    # Saving writes the same file.
    rec.save(tmp_path / "numpy.json")
    assert json.loads((tmp_path / "numpy.json").read_text(encoding="utf-8")) == d


def test_truth_never_inside_frames():
    # The tiger's true position and mode must appear only in the "truth" list.
    rec = make_recorder()
    run_steps(rec, 4)
    d = rec.to_dict()

    expected_frame_keys = {"t", "hour", "drones", "observations", "searches"}
    for frame in d["frames"]:
        assert set(frame.keys()) == expected_frame_keys
        assert "truth" not in frame

    frames_text = json.dumps(d["frames"])
    assert "retreat" not in frames_text      # the truth mode never appears in frames
    assert "777.7" not in frames_text        # the truth position never appears in frames
    assert d["truth"][0]["x"] == 777.7 and d["truth"][0]["hidden"] is True
