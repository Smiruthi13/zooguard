"""Use the movement predictor during a search.

The predictor needs a recent track. The swarm only has its own estimates, so
this keeps one estimate a minute while the position is well known, and starts
again whenever it is not. No track, no forecast.
"""
from .predictor import HISTORY_MIN, HORIZON_MIN, MovementPredictor

GOOD_SPREAD_M = 60.0      # the estimate counts as "well known" up to this spread
MIN_TRACK_MIN = 5         # minutes of unbroken track needed before we forecast


class Forecaster:
    def __init__(self, world, start_hour, predictor=None):
        self.world = world
        self.start_hour = start_hour
        self.predictor = predictor or MovementPredictor.load()
        self.track = []

    def add_minute(self, estimate, t):
        """Call once a simulated minute. Returns a Prediction, or None if there is no track."""
        if estimate.last_seen_t is None or estimate.spread_m > GOOD_SPREAD_M:
            self.track = []
            return None
        self.track = (self.track + [(estimate.x, estimate.y)])[-(HISTORY_MIN + 1):]
        if len(self.track) <= MIN_TRACK_MIN:
            return None
        return self.predictor.predict(self.world, self.track, (self.start_hour + t / 3600) % 24)
