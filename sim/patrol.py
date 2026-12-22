"""A simple scripted patrol. NOT the AI: it only exercises the simulator, and
later serves as a "fixed roles" baseline for the allocator to beat.

D1-D3 sweep one strip of the reserve each, D4 patrols the villages, D5 stays
in reserve. It ignores all sightings.
"""
import numpy as np

from .types import Command, DroneStatus


class ScriptedPatrol:
    def __init__(self, world, spacing=250.0):
        self.routes = {}
        rows, cols = np.nonzero(world.inside)
        left, right = cols.min() * world.cell_m + 100, cols.max() * world.cell_m - 100
        top, bottom = rows.min() * world.cell_m + 100, rows.max() * world.cell_m - 100
        strip = (bottom - top) / 3
        for i in range(3):
            route = []
            for n, y in enumerate(np.arange(top + i * strip, top + (i + 1) * strip, spacing)):
                ends = [(left, float(y)), (right, float(y))]
                route += ends if n % 2 == 0 else ends[::-1]
            self.routes[f"D{i + 1}"] = route
        self.routes["D4"] = [(v.x, v.y) for v in world.villages]
        self.position = dict.fromkeys(self.routes, 0)
        self.altitude = {"D1": 100.0}

    def commands(self, drones):
        out = []
        for d in drones:
            route = self.routes.get(d.id)
            if not route or d.recalled or d.status not in (DroneStatus.READY, DroneStatus.FLYING):
                continue
            goal = route[self.position[d.id] % len(route)]
            if d.status == DroneStatus.FLYING and np.hypot(d.x - goal[0], d.y - goal[1]) < 5:
                self.position[d.id] += 1
                goal = route[self.position[d.id] % len(route)]
            out.append(Command(d.id, "goto", *goal, altitude=self.altitude.get(d.id, 80.0)))
        return out
