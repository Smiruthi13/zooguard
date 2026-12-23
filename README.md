# ZooGuard

Hackathon demo: a simulated swarm of 5 drones searching for one escaped tiger.
**Everything is simulated.** The map, tiger, sensors and drones are invented, and no output is real incident data.

## Status
- [x] Simulator (`sim/`)
- [x] Location estimator (particle filter, `ai/`): [results](docs/results/location-estimator.md)
- [x] Swarm task allocator: [results](docs/results/swarm-allocator.md)
- [x] Movement predictor (trained model, `models/`): [results on full tracks](docs/results/movement-predictor.md), [results during a search](docs/results/forecast-in-search.md)
- [x] Dashboard (frontend only, `dashboard/`): a scrolling story and a full-screen mission map

## Run (Windows, Python 3.12)
```
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m sim --seed 7 --hours 6 --out replays/demo.json
.venv\Scripts\python.exe -m pytest -q
```
To see the dashboard, build it once and open `dashboard/dist/zooguard.html` in a browser. It works offline.
```
.venv\Scripts\python.exe -m ai.demo --seed 12 --hours 2.1 --out dashboard/public/demo.json
cd dashboard
npm install
npm run build
```
The same seed always gives the same run. Speeds, battery and sensor values are assumptions, set in `sim/config.py`.
