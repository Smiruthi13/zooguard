from types import SimpleNamespace

from ai.forecast import MIN_TRACK_MIN, Forecaster


class FakePredictor:
    def predict(self, world, track, hour):
        return len(track), hour


def seen(x, spread=20.0, last=0.0):
    return SimpleNamespace(x=x, y=0.0, spread_m=spread, last_seen_t=last)


def test_forecast_needs_an_unbroken_track():
    f = Forecaster(None, 17.0, FakePredictor())
    out = [f.add_minute(seen(m), 60 * m) for m in range(MIN_TRACK_MIN + 1)]
    assert out[:-1] == [None] * MIN_TRACK_MIN and out[-1] is not None
    assert f.add_minute(seen(9, spread=500), 999) is None      # position lost
    assert f.add_minute(seen(9), 1060) is None                 # must build a new track


def test_no_forecast_before_the_first_sighting():
    f = Forecaster(None, 17.0, FakePredictor())
    assert all(f.add_minute(seen(m, last=None), 60 * m) is None for m in range(20))


def test_track_is_limited_and_clock_wraps():
    f = Forecaster(None, 23.5, FakePredictor())
    for m in range(60):
        out = f.add_minute(seen(m), 60 * m)
    assert out[0] == 31 and 0 <= out[1] < 24
