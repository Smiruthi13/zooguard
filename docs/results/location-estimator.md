# Location estimate evaluation - SIMULATED DATA

Map, tiger, sensors and drones are all simulated. This is not real incident data.

- Split: test
- Seeds: 2000 to 2039 (40 runs; each seed sets both the map and the tiger)
- Each run: 6 hours, scored every 5 minutes
- Filters: 2000 particles. All methods in a run get identical evidence.
- Drone controllers are reported separately, because where drones fly changes the evidence.
- Mean error is the average of the per-run means; median error is over all samples.
- Interval: bootstrap over runs, 10000 draws, fixed seed.

## Drones flown by ScriptedPatrol

| Method | Mean error (m) | Median error (m) | True cell in 90% area | Mean 90% area (km2) |
|---|---|---|---|---|
| Full filter | 754 | 644 | 86% | 5.13 |
| Filter without empty searches | 761 | 663 | 84% | 5.02 |
| Last sighting | 1450 | 1198 | - | - |
| Last trusted sighting | 895 | 776 | - | - |

Paired difference per run: full filter minus other (negative = full filter closer).

| Full filter versus | Mean difference (m) | 95% interval (m) | Runs won by full filter |
|---|---|---|---|
| Filter without empty searches | -7 | -28 to +14 | 20 of 40 |
| Last sighting | -696 | -834 to -565 | 39 of 40 |
| Last trusted sighting | -141 | -214 to -74 | 33 of 40 |

Verdict:

- Against 'Filter without empty searches': no clear difference (average -7 m, and the interval includes zero).
- Against 'Last sighting': the full filter is better, by 696 m on average.
- Against 'Last trusted sighting': the full filter is better, by 141 m on average.
- The full filter's "90% area" really held the tiger in 86% of samples (an honest 90% area would be close to 90%).

## Drones flown by ChaseLast

| Method | Mean error (m) | Median error (m) | True cell in 90% area | Mean 90% area (km2) |
|---|---|---|---|---|
| Full filter | 723 | 631 | 85% | 4.99 |
| Filter without empty searches | 718 | 618 | 81% | 4.47 |
| Last sighting | 1128 | 860 | - | - |
| Last trusted sighting | 856 | 765 | - | - |

Paired difference per run: full filter minus other (negative = full filter closer).

| Full filter versus | Mean difference (m) | 95% interval (m) | Runs won by full filter |
|---|---|---|---|
| Filter without empty searches | +5 | -21 to +31 | 21 of 40 |
| Last sighting | -405 | -528 to -291 | 37 of 40 |
| Last trusted sighting | -133 | -198 to -72 | 30 of 40 |

Verdict:

- Against 'Filter without empty searches': no clear difference (average +5 m, and the interval includes zero).
- Against 'Last sighting': the full filter is better, by 405 m on average.
- Against 'Last trusted sighting': the full filter is better, by 133 m on average.
- The full filter's "90% area" really held the tiger in 85% of samples (an honest 90% area would be close to 90%).

## Limitations

- The filter's motion settings were matched to the simulated tiger's average spread on development maps.
- The filter is assumed to know the sensor characteristics (the same formulas the simulator uses).
- This is not real animal data, so these numbers say nothing about performance in the field.
