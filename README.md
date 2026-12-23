# ZooGuard

Hackathon demo: a simulated swarm of 5 drones searching for one escaped tiger.
**Everything is simulated.** The map, tiger, sensors and drones are invented, and no output is real incident data.

## Status
- [x] Simulator (`sim/`)
- [x] Location estimator (particle filter, `ai/`): [results](docs/results/location-estimator.md)
- [ ] Swarm task allocator
- [ ] Movement predictor
- [ ] Dashboard (frontend only)

## Run (Windows, Python 3.12)
```
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m sim --seed 7 --hours 6 --out replays/demo.json
.venv\Scripts\python.exe -m pytest -q
```
The same seed always gives the same run. Speeds, battery and sensor values are assumptions, set in `sim/config.py`.
