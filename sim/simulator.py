"""Ties the map, tiger, drones and sensors together, one step at a time.

A controller only ever sees the StepResult that step() returns.
truth() is for scoring, training labels and the replay's "reveal" option.
"""
import numpy as np

from .config import SimConfig
from .drones import DroneFleet
from .sensors import Sensors
from .tiger import Tiger
from .types import StepResult
from .world import generate_world


class Simulator:
    def __init__(self, seed: int = 7, map_seed: int | None = None, cfg: SimConfig = SimConfig()):
        self.seed, self.cfg = seed, cfg
        self.world = generate_world(seed if map_seed is None else map_seed, cfg.map)
        # Separate random streams: what the drones do can never change the
        # tiger's path or the cameras and reports, so strategies compare fairly.
        tiger_rng, thermal_rng, ambient_rng = (
            np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(3))
        self._tiger = Tiger(self.world, cfg.tiger, tiger_rng)
        self.fleet = DroneFleet(self.world, cfg.drone)
        self._sensors = Sensors(self.world, cfg.sensor, cfg.drone, thermal_rng, ambient_rng)
        self.t = 0.0

    @property
    def hour(self):
        return (self.cfg.start_hour + self.t / 3600) % 24

    def step(self, commands=()) -> StepResult:
        for command in commands:
            self.fleet.command(command)
        dt = self.cfg.dt
        self.t += dt
        tiger = self._tiger.step(dt, self.hour)
        self.fleet.step(dt)
        drones = self.fleet.states()
        observations, searches = self._sensors.observe(tiger, drones, self.t, self.hour, dt)
        return StepResult(self.t, self.hour, drones, observations, searches)

    def recall(self, drone_id):
        """Officer override: bring this drone home and keep it there."""
        self.fleet.recall(drone_id)

    def release(self, drone_id):
        self.fleet.release(drone_id)

    def truth(self):
        """Where the tiger really is. Never feed this to the AI while it is searching."""
        return self._tiger.state()
