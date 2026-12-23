<div align="center">

# ZooGuard

**AI that helps five drones find an escaped tiger together, even when the trees hide it.**

[![Live demo](https://img.shields.io/badge/Live_demo-zooguard.vercel.app-ff9a3d)](https://zooguard.vercel.app) ![Python 3.12](https://img.shields.io/badge/Python-3.12-17382f) ![scikit-learn 1.10](https://img.shields.io/badge/scikit--learn-1.10-17382f) ![React 19](https://img.shields.io/badge/React-19-17382f) ![Data: simulated](https://img.shields.io/badge/Data-simulated-6b7f78)

[Live demo](https://zooguard.vercel.app) · [How it works](#how-it-works) · [Results](#results) · [Run it yourself](#run-it-yourself) · [Limitations](#limitations)

<img src="docs/images/mission.png" alt="The mission map: numbered drones around an orange glow that marks where the tiger probably is, with an arrow to where it may be in 15 minutes" width="100%">

</div>

> [!IMPORTANT]
> **Everything here is simulated.** The map, tiger, sensors and drones are invented. No output is real incident data. The project was inspired by the December 2026 Vandalur escape.

## The problem

Drones with heat cameras are a natural way to look for an escaped animal, but heat does not pass well through thick leaves. The tiger walks under the trees, contact is lost, and the search starts again from nothing.

ZooGuard does not start again. It keeps working out where the tiger could have gone, and moves the whole swarm to cover those places.

## See it in action

| Take-off from one base | One drone sees, all of them know |
|:---:|:---:|
| <img src="docs/images/takeoff.png" alt="Four drones climbing from numbered landing pads while the fifth stays charged"> | <img src="docs/images/share.png" alt="A sighting travelling from the drone that made it to the base"> |
| Four drones climb from their own pads. The fifth stays charged, ready to take over. | A sighting goes to the base, the map is updated, and new jobs go out. |

| When contact is lost | On a phone |
|:---:|:---:|
| <img src="docs/images/lost.png" alt="The orange glow spreading over a wide area after contact is lost" width="620"> | <img src="docs/images/phone.png" alt="The mission map on a phone" width="190"> |
| The glow spreads to every place the tiger could have reached. | The same live map, made to fit. |

## How it works

```mermaid
flowchart LR
    S["<b>Simulator</b><br/>map, tiger, sensors, drones"] -->|sightings and<br/>empty searches| E["<b>Location estimator</b><br/>where is it now?"]
    E -->|probability map| A["<b>Swarm allocator</b><br/>who should go where?"]
    A -->|new targets| S
    E -->|recent track| P["<b>Movement predictor</b><br/>where next?"]
    E --> D["<b>Dashboard</b><br/>story and mission map"]
    A --> D
    P --> D
```

| Part | Method | What it does |
|---|---|---|
| **Location estimator** | Particle filter with 2,000 particles | Keeps a map of likely positions. Sightings, pugmarks, calls and empty searches all change it, and late reports are put back at the time they happened. |
| **Swarm allocator** | Scored assignment | Tries every way of matching jobs to drones, and weighs the chance of a sighting, flying time and battery. |
| **Movement predictor** | Gradient boosting (scikit-learn), trained | Guesses where the tiger will be in 15 minutes from its recent track and the ground ahead. Shown to people; it does not steer the drones. |

The AI never sees the tiger's true position. That is kept apart and used only for scoring, or when you tick "Show the real tiger".

### Five jobs, not five fixed drones

Any drone can take any job, and jobs are shared out again as the search changes.

| Job | While searching | Once the tiger is seen |
|---|---|---|
| Scout | Sweeps the likely area from higher up | Checks the ground ahead of it |
| Tracker | Checks the most likely spot | Stays with it, from a safe height |
| Watcher | Watches open spots, trails and water | Waits where it may come out |
| Guardian | Patrols the village and road side | Covers the side where people live |
| Reserve | Stays charged at base | Takes over when a battery runs low |

## Results

Every score comes from maps that were not used for building or tuning.

### Does the swarm keep contact?

Share of time a drone had detected the tiger within the last 10 minutes, over 40 searches of 6 hours:

| Method | Light tree cover | Medium | Dense |
|---|:---:|:---:|:---:|
| **ZooGuard swarm** | **34%** | **23%** | **15%** |
| Go to the last sighting | 16% | 12% | 9% |
| Fixed roles | 4% | 3% | 2% |

ZooGuard is better than both at every level of tree cover. Dense forest is still hard: it is out of contact about 85% of the time there.

### Does the trained model predict better than simple guesses?

| Test | Trained model, average error | Assuming the tiger stays put | Verdict |
|---|:---:|:---:|---|
| Full 30-minute tracks | **276 m** | 336 m | Better |
| During a search, light tree cover | **414 m** | 472 m | Better |
| During a search, medium tree cover | **378 m** | 452 m | Better |
| During a search, dense tree cover | 535 m | 569 m | No clear difference |

### How good is the location estimate?

It is 98 to 162 m closer on average than using the last trusted sighting, with an average error of about 750 m. Its "90% area" really held the tiger 83 to 86% of the time, so it is slightly too confident. Counting empty searches made no clear difference to accuracy.

Full notes, with intervals and all baselines: [swarm allocator](docs/results/swarm-allocator.md) · [location estimator](docs/results/location-estimator.md) · [movement predictor](docs/results/movement-predictor.md) · [predictor during a search](docs/results/forecast-in-search.md)

## Run it yourself

You need Python 3.12 and Node.js 22.12 or newer. The commands are for Windows PowerShell.

**1. Set up and test**

```powershell
git clone https://github.com/Smiruthi13/zooguard.git
cd zooguard
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m pytest -q
```

**2. Build the dashboard**

```powershell
cd dashboard
npm install
npm test
npm run build
```

Then open `dashboard/dist/zooguard.html`. It is one file and works offline.

**3. Optional: make a new run or repeat the scoring** (from the project folder)

```powershell
# Another search. Open the file from "Map options" in the mission view.
.venv\Scripts\python.exe -m ai.demo --seed 7 --hours 3 --out replays/seed7.json

# Compare the swarm with the simpler methods on the development maps (slow)
.venv\Scripts\python.exe -m ai.evaluate_swarm --split dev

# Retrain the movement predictor (about 10 to 30 minutes)
.venv\Scripts\python.exe -m ai.train_predictor
```

The same seed always gives the same search.

## Project layout

```
sim/         Simulator: map, tiger, drones, sensors and replay files
ai/          Estimator, allocator, predictor, and the scripts that score them
models/      The trained movement predictor
dashboard/   React and Leaflet website, no server needed
tests/       Python tests (website tests are in dashboard/tests/)
docs/        Result notes and images
```

## Limitations

- **Not tested on real animals or drones.** The tiger follows rules we wrote, so the scores say nothing about the field.
- **Key numbers are assumptions.** Battery life, speeds and how well heat cameras see through leaves are set in [`sim/config.py`](sim/config.py). That is why results are shown for three levels of tree cover.
- **The AI knows how the simulated sensors behave.** Real sensors would be less predictable.
- **Some things are left out:** weather, wind, radio range, and the tiger reacting to drones.
- **The predictor mostly learns from the tiger's own recent movement.** Water and villages add very little, and while the tiger rests, "it stays put" is slightly more accurate.
