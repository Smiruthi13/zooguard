"""The main assumed numbers in the simulator.

Finer details (report confidence, tiger taste for each terrain) are named
constants at the top of sensors.py and tiger.py.

These are placeholder values chosen for a demo, NOT expert or field figures.
Units: metres, seconds, metres/second, unless the name says otherwise.
"""
from dataclasses import dataclass, field


@dataclass(frozen=True)
class MapConfig:
    width_m: float = 5000.0
    height_m: float = 4000.0
    cell_m: float = 50.0
    fence_margin_m: float = 600.0       # reserve boundary sits this far inside the map edge
    fence_gaps: int = 5                 # broken places where a tiger can get through
    fence_gap_radius_m: float = 125.0
    villages: int = 4
    ponds: int = 4
    cameras: int = 14
    base_guard_radius_m: float = 200.0  # staffed perimeter the tiger never enters


@dataclass(frozen=True)
class TigerConfig:
    walk_speed: float = 0.9
    trot_speed: float = 2.2
    turn_noise: float = 0.25            # radians of wobble per step
    people_avoid_m: float = 500.0       # starts avoiding villages/roads inside this distance
    thirst_hours: float = 7.0           # roughly how long until it wants water
    fence_leap_chance: float = 0.002    # per attempt, crossing away from a gap
    cover_minutes: float = 12.0         # typical length of a "well hidden" spell
    individual_spread: float = 0.25     # how much one tiger differs from another


@dataclass(frozen=True)
class DroneConfig:
    count: int = 5
    cruise_speed: float = 10.0
    climb_speed: float = 4.0
    flight_minutes: float = 30.0        # full battery
    recharge_minutes: float = 40.0      # empty to full
    reserve_minutes: float = 3.0        # must still be left on landing
    min_tiger_distance_m: float = 50.0  # safety rule
    default_altitude_m: float = 80.0
    max_altitude_m: float = 120.0


@dataclass(frozen=True)
class SensorConfig:
    # thermal camera on a drone (one look per simulation step)
    thermal_base: float = 0.85          # open ground, directly below, low, at night
    thermal_canopy_loss: float = 3.0    # chance falls as exp(-loss * canopy)
    thermal_day_factor: float = 0.6     # warm ground hides a warm animal
    thermal_radius_per_altitude: float = 1.5
    thermal_altitude_loss: float = 0.35 # fraction lost at max altitude
    thermal_hidden_factor: float = 0.15 # extra loss while the tiger is well hidden
    thermal_sigma_m: float = 15.0
    thermal_false_per_look: float = 0.0015
    # fixed camera traps
    camera_radius_m: float = 40.0
    camera_chance: float = 0.5
    camera_cooldown_s: float = 300.0
    camera_sigma_m: float = 15.0
    # pugmarks found by ground patrols
    pugmark_every_s: float = 120.0
    pugmark_find_per_hour: float = 0.1
    pugmark_max_age_s: float = 10800.0
    pugmark_sigma_m: float = 20.0
    # calls (roars) heard by staff
    call_per_hour_night: float = 0.5
    call_range_m: float = 2500.0
    call_sigma_m: float = 300.0
    # reports from the public
    public_range_m: float = 350.0
    public_per_hour: float = 4.0        # while the tiger is that close to people
    public_false_per_hour: float = 0.5
    public_delay_s: float = 1200.0      # longest delay before the report arrives
    public_sigma_m: float = 150.0


@dataclass(frozen=True)
class SimConfig:
    dt: float = 10.0
    start_hour: float = 17.0
    map: MapConfig = field(default_factory=MapConfig)
    tiger: TigerConfig = field(default_factory=TigerConfig)
    drone: DroneConfig = field(default_factory=DroneConfig)
    sensor: SensorConfig = field(default_factory=SensorConfig)
