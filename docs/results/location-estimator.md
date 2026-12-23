# Location estimate evaluation - SIMULATED DATA

Map, tiger, sensors and drones are all simulated. This is not real incident data.

- Split: test
- Seeds: 5000 to 5039 (40 runs; each seed sets both the map and the tiger)
- Each run: 6 hours, scored every 5 minutes
- Filters: 2000 particles. All methods in a run get identical evidence.
- Drone controllers are reported separately, because where drones fly changes the evidence.
- Mean error is the average of the per-run means; median error is over all samples.
- Interval: bootstrap over runs, 10000 draws, fixed seed.

## Drones flown by ScriptedPatrol

| Method | Mean error (m) | Median error (m) | True cell in 90% area | Mean 90% area (km2) |
|---|---|---|---|---|
| Full filter | 781 | 701 | 86% | 5.36 |
| Filter without empty searches | 791 | 720 | 85% | 5.32 |
| Last sighting | 1469 | 1231 | - | - |
| Last trusted sighting | 943 | 766 | - | - |

Paired difference per run: full filter minus other (negative = full filter closer).

| Full filter versus | Mean difference (m) | 95% interval (m) | Runs won by full filter |
|---|---|---|---|
| Filter without empty searches | -10 | -31 to +10 | 23 of 40 |
| Last sighting | -688 | -805 to -575 | 40 of 40 |
| Last trusted sighting | -162 | -255 to -88 | 31 of 40 |

Verdict:

- Against 'Filter without empty searches': no clear difference (average -10 m, and the interval includes zero).
- Against 'Last sighting': the full filter is better, by 688 m on average.
- Against 'Last trusted sighting': the full filter is better, by 162 m on average.
- The full filter's "90% area" really held the tiger in 86% of samples (an honest 90% area would be close to 90%).

## Drones flown by ChaseLast

| Method | Mean error (m) | Median error (m) | True cell in 90% area | Mean 90% area (km2) |
|---|---|---|---|---|
| Full filter | 742 | 654 | 83% | 4.91 |
| Filter without empty searches | 727 | 659 | 82% | 4.47 |
| Last sighting | 1095 | 792 | - | - |
| Last trusted sighting | 840 | 695 | - | - |

Paired difference per run: full filter minus other (negative = full filter closer).

| Full filter versus | Mean difference (m) | 95% interval (m) | Runs won by full filter |
|---|---|---|---|
| Filter without empty searches | +15 | -13 to +42 | 17 of 40 |
| Last sighting | -353 | -449 to -262 | 38 of 40 |
| Last trusted sighting | -98 | -179 to -31 | 25 of 40 |

Verdict:

- Against 'Filter without empty searches': no clear difference (average +15 m, and the interval includes zero).
- Against 'Last sighting': the full filter is better, by 353 m on average.
- Against 'Last trusted sighting': the full filter is better, by 98 m on average.
- The full filter's "90% area" really held the tiger in 83% of samples (an honest 90% area would be close to 90%).

## Limitations

- The filter's motion settings were matched to the simulated tiger's average spread on development maps.
- The filter is assumed to know the sensor characteristics (the same formulas the simulator uses).
- This is not real animal data, so these numbers say nothing about performance in the field.
