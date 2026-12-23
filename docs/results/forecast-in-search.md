# Forecast during a search - SIMULATED DATA

Map, tiger, sensors and drones are all simulated. This is not real animal data.

- Split: test, seeds 6000 to 6039 (40 searches of 3 hours each)
- Input: the swarm's own estimates, one a minute, while contact is unbroken. Never the true track.
- Error: distance to where the tiger really was 15 minutes later. Averaged per search, then over searches.
- Rival: the tiger stays where the swarm thinks it is now.

| Tree cover | Searches with a forecast | Forecasts | Forecast error (m) | Stay error (m) | Difference (95% interval) |
|---|---|---|---|---|---|
| dense | 24 | 418 | 535 | 569 | -33 (-89 to +22) |
| medium | 30 | 688 | 378 | 452 | -73 (-111 to -35) |
| light | 36 | 1272 | 414 | 472 | -58 (-94 to -20) |

By length of unbroken track, all tree cover together (each search and cover level is one group):

| Track | Searches with a forecast | Forecasts | Forecast error (m) | Stay error (m) | Difference (95% interval) |
|---|---|---|---|---|---|
| 5 to 9 min | 90 | 833 | 391 | 466 | -74 (-100 to -48) |
| 10 to 19 min | 72 | 912 | 398 | 465 | -67 (-101 to -32) |
| 20 to 30 min | 44 | 633 | 450 | 514 | -64 (-103 to -28) |
