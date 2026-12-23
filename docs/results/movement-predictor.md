# Movement predictor - SIMULATED DATA

Map and tiger are simulated by rules we wrote. This is not real animal data.

## Setup

- Question: where will the tiger be 15 minutes from now?
- Inputs: a noisy track (true position + 15 m Gaussian noise per axis, one a minute, last 30 minutes), the map, the time of day. Nothing about the tiger's mood, goal, thirst or personality.
- Model: scikit-learn 1.10.0 HistGradientBoosting: one regressor each for forward and sideways movement, one classifier for move/stay (154 features).
- Split by map: train 3000-3119, validation 3200-3219, test 4000-4039. 2 tigers per map, 24 h from 17:00, one example every 10 minutes (33600 training examples).
- Settings were chosen on the validation maps only. The test maps were scored with `python -m ai.train_predictor --final`.
- Chosen (movement): absolute_error, learning rate 0.1, 31 leaves, 297 trees.
- Chosen (move/stay): learning rate 0.03, 31 leaves, 229 trees.
- Saved model: 1.79 MB. Training, including trying settings: 558 s on a laptop.

## Baselines

- Stay here: it will be where it was last seen (the best single guess of a random walk).
- Random walk: the average result of one random walk from there, with step lengths taken from the training tigers.
- Keep going straight: carries on at the velocity of the last 5 minutes.
- Average of motion.py dots: average of 200 guesses from the particle filter's motion rules, started in the observed direction. A simple use of those rules, not the full filter.

## Test results

40 maps, 11200 predictions. Each number is worked out per map, then averaged over maps.

| Method | Mean error (m) | Median error (m) | Within 200 m |
|---|---|---|---|
| Trained model | 276 | 260 | 42% |
| Stay here | 336 | 359 | 37% |
| Random walk | 379 | 375 | 31% |
| Keep going straight | 398 | 337 | 35% |
| Average of motion.py dots | 351 | 298 | 37% |

Paired difference per map in mean error: model minus other (negative = model closer).

| Model versus | Mean difference (m) | 95% interval (m) | Maps won |
|---|---|---|---|
| Stay here | -60 | -63 to -56 | 40 of 40 |
| Random walk | -103 | -106 to -100 | 40 of 40 |
| Keep going straight | -122 | -132 to -112 | 40 of 40 |
| Average of motion.py dots | -75 | -79 to -71 | 40 of 40 |

Verdict:

- Against 'Stay here': the model is better, by 60 m (18%) on average.
- Against 'Random walk': the model is better, by 103 m (27%) on average.
- Against 'Keep going straight': the model is better, by 122 m (31%) on average.
- Against 'Average of motion.py dots': the model is better, by 75 m (21%) on average.

Mean error (m) by situation. Moving or resting is the simulator's truth at the moment of prediction, used only to group the scores.

| Method | Moving (65%) | Resting (35%) | Night (51%) | Day (49%) |
|---|---|---|---|---|
| Trained model | 362 | 113 | 326 | 223 |
| Stay here | 457 | 107 | 399 | 269 |
| Random walk | 476 | 196 | 430 | 326 |
| Keep going straight | 509 | 188 | 457 | 336 |
| Average of motion.py dots | 434 | 194 | 401 | 298 |

Will it move more than 150 m in 15 minutes? It did in 67% of these cases (training base rate 66%).

| Method | Balanced accuracy | AUC | Brier score (lower is better) |
|---|---|---|---|
| Trained model | 0.81 | 0.88 | 0.124 |
| Always the base rate | 0.50 | 0.50 | 0.221 |

Brier difference per map (model minus base rate): -0.097, 95% interval -0.102 to -0.092.

## What the model uses

What matters most (validation maps; each group of inputs is shuffled, and we see how much worse the model gets):

| Inputs shuffled | Extra position error (m) | Drop in move/stay AUC |
|---|---|---|
| Past movement (speed, direction, turning) | +70.3 | +0.298 |
| Fence, gaps and map edge | +12.3 | +0.014 |
| Tree cover in the directions around | +3.8 | +0.001 |
| Water (distance and which way it lies) | +2.1 | +0.005 |
| Villages and roads (distance and which way) | +1.4 | +0.000 |
| Time of day | +0.5 | +0.023 |
| Ground right here and the trail | +0.1 | +0.001 |

## Limitations

- The tiger is rule-based and synthetic. These numbers say nothing about how a real animal would behave.
- The model learnt this simulator's habits. If the rules change, it must be retrained.
- The gain comes from periods when the tiger is moving. While it rests, 'Stay here' is about as good or slightly better (see the table by situation).
- Every example has a full 30-minute track with no gaps. Real contact is patchier; shorter tracks give an answer but their accuracy has not been measured.
- `typical_error_m` is one figure for all situations (validation median, 266 m). The true error is usually smaller when the tiger rests and larger when it moves.
