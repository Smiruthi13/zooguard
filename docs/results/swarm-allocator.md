# Swarm allocator evaluation - SIMULATED DATA

Map, tiger, sensors and drones are all simulated. This is not real incident data.

- Split: test, seeds 5000 to 5039 (40 searches of 6 hours each)
- Contact held: share of time a drone had really detected the tiger within the last 10 minutes.
- Times to first contact and longest gaps are capped at the length of the search.
- How well heat cameras see through trees is an assumption, so three levels are shown.

## Canopy: dense (the simulator's normal setting)

| Method | Contact held | First contact, median (min) | Longest gap, mean (min) | Drones in the air, mean |
|---|---|---|---|---|
| AI swarm | 14.5% | 30 | 200 | 2.2 |
| Chase last sighting | 9.3% | 70 | 236 | 1.8 |
| Fixed roles | 1.9% | 360 | 307 | 1.8 |

Difference in contact held, search by search (percentage points):

- AI swarm versus chase last sighting: +5.2 (95% interval +2.3 to +8.2), ahead in 27 of 40 searches: **better**.
- AI swarm versus fixed roles: +12.6 (95% interval +9.2 to +16.4), ahead in 38 of 40 searches: **better**.

## Canopy: medium

| Method | Contact held | First contact, median (min) | Longest gap, mean (min) | Drones in the air, mean |
|---|---|---|---|---|
| AI swarm | 22.6% | 11 | 180 | 2.3 |
| Chase last sighting | 11.9% | 11 | 216 | 1.8 |
| Fixed roles | 3.0% | 267 | 274 | 1.8 |

Difference in contact held, search by search (percentage points):

- AI swarm versus chase last sighting: +10.7 (95% interval +6.2 to +15.5), ahead in 28 of 40 searches: **better**.
- AI swarm versus fixed roles: +19.6 (95% interval +14.4 to +25.1), ahead in 36 of 40 searches: **better**.

## Canopy: light

| Method | Contact held | First contact, median (min) | Longest gap, mean (min) | Drones in the air, mean |
|---|---|---|---|---|
| AI swarm | 33.5% | 7 | 153 | 2.3 |
| Chase last sighting | 15.8% | 10 | 186 | 1.8 |
| Fixed roles | 4.1% | 234 | 262 | 1.8 |

Difference in contact held, search by search (percentage points):

- AI swarm versus chase last sighting: +17.8 (95% interval +12.6 to +23.0), ahead in 35 of 40 searches: **better**.
- AI swarm versus fixed roles: +29.4 (95% interval +23.9 to +35.1), ahead in 40 of 40 searches: **better**.

## Limitations

- The AI knows how the simulated sensors behave; real sensors would be less predictable.
- The tiger ignores drones, and weather, wind and radio range are not modelled.
- Settings were chosen on the development maps only.
