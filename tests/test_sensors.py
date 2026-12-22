"""Sensor tests on a small hand-built world. All random seeds are fixed."""
import math
from dataclasses import replace

import numpy as np

from sim.config import DroneConfig, SensorConfig
from sim.sensors import Sensors, thermal_detection_probability
from sim.types import DroneState, DroneStatus, Terrain, TigerState, Village, World

CFG = SensorConfig()
DRONE = DroneConfig()
NIGHT, DAY = 22.0, 12.0


def make_world(terrain=Terrain.FOREST, canopy=0.2, dist_people=2000.0,
               dist_trail=1000.0, cameras=()):
    shape = (40, 40)   # 2 km x 2 km
    return World(
        seed=0, cell_m=50.0,
        terrain=np.full(shape, int(terrain), dtype=np.uint8),
        canopy=np.full(shape, canopy), inside=np.ones(shape, dtype=bool),
        dist_water=np.full(shape, 1000.0), dist_people=np.full(shape, dist_people),
        dist_trail=np.full(shape, dist_trail),
        villages=[Village("A", 200.0, 200.0, 100.0)],
        fence_gaps=np.zeros((0, 2)), gap_radius=100.0,
        cameras=np.array(cameras, dtype=float).reshape(-1, 2),
        enclosure=(1000.0, 1000.0), base=(1000.0, 1000.0), base_guard_radius=200.0)


def tiger(x=1000.0, y=1000.0, speed=0.0, mode="roam", hidden=False, t=0.0):
    return TigerState(t, x, y, 0.5, speed, mode, hidden)


def drone(x=1000.0, y=1000.0, altitude=80.0, status=DroneStatus.FLYING, name="D1"):
    return DroneState(name, x, y, altitude, 20.0, status, False, None)


def make(world, cfg=CFG, seed=1):
    return Sensors(world, cfg, DRONE, np.random.default_rng(seed),
                   np.random.default_rng(seed + 1000))


def run(sensors, tg, drones=(), steps=100, dt=10.0, hour=NIGHT):
    obs, searches = [], []
    for i in range(steps):
        o, s = sensors.observe(tg, drones, i * dt, hour, dt)
        obs += o
        searches += s
    return obs, searches


def prob(distance, altitude=80.0, canopy=0.2, night=True):
    return thermal_detection_probability(distance, altitude, canopy, night, CFG,
                                         DRONE.max_altitude_m)


# ---- the formula ------------------------------------------------------------
def test_formula_shape():
    assert prob(0, canopy=0.8) < prob(0, canopy=0.2) < prob(0, canopy=0.0)
    assert prob(0, night=False) == prob(0) * CFG.thermal_day_factor
    radius = 80.0 * CFG.thermal_radius_per_altitude
    assert math.isclose(prob(radius), 0.5 * prob(0))
    assert prob(radius + 0.01) == 0.0
    assert prob(0, altitude=0.0) == 0.0


def test_array_matches_scalar():
    distance = np.array([0.0, 30.0, 119.0, 121.0, 500.0])
    canopy = np.array([0.0, 0.3, 0.6, 0.9, 0.5])
    got = prob(distance, canopy=canopy)
    want = [prob(float(d), canopy=float(c)) for d, c in zip(distance, canopy)]
    assert np.allclose(got, want)
    assert isinstance(want[0], float)
    assert prob(distance[:, None], canopy=canopy).shape == (5, 5)   # broadcasting


# ---- thermal looks ------------------------------------------------------------
def test_hit_rate_matches_formula_and_hidden_lowers_it():
    n = 20000
    cfg = replace(CFG, thermal_false_per_look=0.0)
    for hidden, factor in ((False, 1.0), (True, CFG.thermal_hidden_factor)):
        obs, searches = run(make(make_world(), cfg), tiger(x=1060.0, hidden=hidden),
                            (drone(),), steps=n)
        rate = sum(o.kind == "thermal" for o in obs) / n
        assert abs(rate - prob(60.0) * factor) < 0.015
        assert len(searches) == n
        assert sum(s.detected for s in searches) == round(rate * n)


def test_false_alarms_without_tiger():
    cfg = replace(CFG, thermal_false_per_look=0.02)
    s = make(make_world(), cfg)
    obs, searches = run(s, tiger(x=100.0, y=1900.0), (drone(),), steps=5000)
    thermal = [o for o in obs if o.kind == "thermal"]
    assert abs(len(thermal) / 5000 - 0.02) < 0.007
    assert sum(r.detected for r in searches) == len(thermal)
    assert all(math.hypot(o.x - 1000, o.y - 1000) <= searches[0].radius + 1e-6
               for o in thermal)
    assert not any(genuine for o, genuine in s.truth_log if o.kind == "thermal")


def test_only_flying_and_returning_drones_look():
    drones = tuple(drone(name=st.value, status=st) for st in DroneStatus)
    _, searches = run(make(make_world()), tiger(), drones, steps=1)
    assert {r.drone_id for r in searches} == {"flying", "returning"}


def test_true_and_false_confidences_overlap():
    cfg = replace(CFG, thermal_false_per_look=0.3, thermal_day_factor=0.6)
    s = make(make_world(), cfg)
    run(s, tiger(x=1050.0), (drone(),), steps=3000)
    real = [o.confidence for o, g in s.truth_log if g and o.kind == "thermal"]
    fake = [o.confidence for o, g in s.truth_log if not g and o.kind == "thermal"]
    assert min(real) < max(fake)
    assert np.mean(real) > np.mean(fake) + 0.1


# ---- cameras, pugmarks, calls, public -----------------------------------------
def test_camera_cooldown():
    s = make(make_world(cameras=[(1010.0, 1000.0)]), replace(CFG, camera_chance=1.0))
    obs, _ = run(s, tiger(), steps=100)
    times = [o.t_seen for o in obs if o.kind == "camera"]
    assert times == [0.0, 300.0, 600.0, 900.0]
    assert all(o.source == "CAM-01" for o in obs if o.kind == "camera")


def test_pugmarks_only_on_soft_ground_and_times_sane():
    walking = tiger(speed=0.9, mode="roam")
    cfg = replace(CFG, pugmark_find_per_hour=2.0, call_per_hour_night=0.0)
    hard, _ = run(make(make_world(Terrain.FOREST), cfg), walking, steps=2000)
    assert not [o for o in hard if o.kind == "pugmark"]
    soft, _ = run(make(make_world(Terrain.SCRUB), cfg), walking, steps=2000)
    marks = [o for o in soft if o.kind == "pugmark"]
    assert marks
    assert all(0 <= o.t_seen <= o.t_reported <= 19990 for o in marks)
    assert all(-math.pi <= o.heading <= math.pi for o in marks)


def test_trail_boosts_pugmark_finding():
    walking = tiger(speed=0.9)
    counts = []
    for dist_trail in (1000.0, 0.0):
        obs, _ = run(make(make_world(Terrain.OPEN, dist_trail=dist_trail)), walking,
                     steps=6000)
        counts.append(sum(o.kind == "pugmark" for o in obs))
    assert counts[1] > 1.3 * counts[0]


def test_calls_need_night_activity_and_a_listener():
    cfg = replace(CFG, call_per_hour_night=20.0, public_false_per_hour=0.0)
    count = lambda tg, hour, c=cfg: len(run(make(make_world(), c), tg, steps=500,
                                            hour=hour)[0])
    assert count(tiger(), NIGHT) > 0
    assert count(tiger(), DAY) == 0
    assert count(tiger(mode="rest"), NIGHT) == 0
    far = tiger(x=1900.0, y=1900.0)
    assert count(far, NIGHT, replace(cfg, call_range_m=300.0)) == 0


def test_public_delays_are_honoured():
    s = make(make_world(dist_people=100.0))
    seen = []
    for i in range(2000):
        t = i * 10.0
        obs, _ = s.observe(tiger(), (), t, DAY, 10.0)
        for o in obs:
            assert t - 10.0 < o.t_reported <= t     # released at the first step after
            seen.append(o)
    delays = [o.t_reported - o.t_seen for o in seen]
    assert all(0 <= d <= CFG.public_delay_s for d in delays)
    assert np.mean(delays) > 0.3 * CFG.public_delay_s
    assert {g for _, g in s.truth_log} == {True, False}


def test_rates_do_not_depend_on_dt():
    cfg = replace(CFG, public_delay_s=0.0)
    counts = []
    for dt in (10.0, 20.0):
        total = {"public": 0, "call": 0, "pugmark": 0}
        for seed in range(3):
            s = make(make_world(Terrain.OPEN, dist_people=100.0), cfg, seed)
            obs, _ = run(s, tiger(speed=0.9), steps=int(100_000 / dt), dt=dt)
            for o in obs:
                total[o.kind] += 1
        counts.append(total)
    # expected per 3 runs of 100 000 s: 375 public, 42 call, about 450 pugmarks
    for kind, tolerance in (("public", 0.15), ("call", 0.45), ("pugmark", 0.15)):
        a, b = counts[0][kind], counts[1][kind]
        assert a > 0 and abs(a - b) < tolerance * max(a, b), (kind, a, b)


# ---- fairness, repeatability, safety ------------------------------------------
def busy_run(drones, seed=1):
    world = make_world(Terrain.OPEN, dist_people=100.0, cameras=[(1010.0, 1000.0)])
    cfg = replace(CFG, thermal_false_per_look=0.05)
    s = make(world, cfg, seed)
    obs, searches = run(s, tiger(speed=0.9), drones, steps=1500)
    return obs, searches


def test_ambient_evidence_ignores_drones():
    without, _ = busy_run(())
    with_drones, _ = busy_run(tuple(drone(name=f"D{i}") for i in range(1, 6)))
    ambient = [o for o in with_drones if o.kind != "thermal"]
    assert ambient == without
    assert len(ambient) < len(with_drones)
    assert {o.kind for o in ambient} == {"camera", "pugmark", "call", "public"}


def test_same_seed_same_result_and_no_global_rng():
    np.random.seed(0)
    first = busy_run((drone(),))
    np.random.seed(999)
    assert busy_run((drone(),)) == first
    assert busy_run((drone(),), seed=2) != first


def test_positions_clamped_and_plain_floats():
    world = make_world(Terrain.OPEN, dist_people=0.0, cameras=[(1.0, 1.0)])
    s = make(world, replace(CFG, thermal_false_per_look=0.5, camera_chance=1.0))
    obs, _ = run(s, tiger(x=1.0, y=1.0, speed=0.9), (drone(x=1.0, y=1.0),), steps=2000)
    assert len(obs) > 100
    for o in obs:
        assert 0 <= o.x < world.width and 0 <= o.y < world.height
        assert type(o.x) is float and type(o.y) is float
        assert type(o.confidence) is float and 0 <= o.confidence <= 1
        assert (o.x, o.y) != (1.0, 1.0)
