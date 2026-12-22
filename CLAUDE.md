# ZooGuard

## What this project is
Hackathon demo: a simulated swarm of 5 drones searching for one escaped tiger, inspired by the December 2026 Vandalur escape. Map, tiger, sensors and drones are all simulated. Never present any output as real incident data.

**Problem:** thermal drones struggle under dense canopy, so contact with the animal is lost.
**Our answer:** AI estimates where the tiger went, and the swarm repositions around that area.

## Priority: AI/ML is the core
Every major feature must use or show AI/ML. Build these in order.

| # | Component | Type | Job | How to judge it |
|---|---|---|---|---|
| 1 | Location estimator (particle filter) | AI, probabilistic inference | Probability map of the tiger's position, updated by sightings and empty searches | Distance error and time without contact |
| 2 | Movement predictor (gradient boosting, scikit-learn) | ML, trained | Predict the tiger's next move from terrain, water, time of day and past movement | Beats a random-walk baseline on unseen maps |
| 3 | Swarm task allocator (scored assignment) | AI, optimisation | Give each drone a role and target | Beats fixed roles and "chase last sighting" |
| 4 | Thermal detector demo (YOLO11n) | ML, trained, optional | Detect an animal in one recorded clip | Precision and recall on held-out images |

Rules:
- Components 1 to 3 must work before starting 4.
- Do not use reinforcement learning or an LLM for drone control.
- Every trained model needs: a training script, a train/test split by map or recording, a saved model, a baseline comparison and a short results note.
- If a model does not beat its baseline, report that. Do not tune on the test set.
- Movement data is synthetic. Generate it with rules richer than the particle filter's own, and label results "simulated".
- The dashboard must show why the AI chose a target (probability, travel time, terrain).

## Drone design (follow exactly)
| ID | Role | Searching | Tiger spotted |
|---|---|---|---|
| D1 | Scout | Sweep likely areas from higher up | Check ahead of the tiger's direction |
| D2 | Tracker | Verify camera hits, pugmarks, calls | Hold contact from a safe height and distance |
| D3 | Watcher | Watch canopy gaps, trails, water | Wait at the likely exit |
| D4 | Guardian | Patrol the village and road side | Warn if the tiger heads towards people |
| D5 | Reserve | Charged at base | Replace the drone lowest on battery |

- Roles are dynamic. Whichever drone detects first becomes Tracker, and others fill the gaps.
- Contact lost: Tracker stays near the last seen point, Watcher goes to the likely exit, Scout searches the probable area, Guardian covers the village side.
- Battery: about 30 minutes per flight (assumed value, keep it configurable). The replacement must arrive before the Tracker leaves.
- Safety: enforce a configurable minimum distance from the tiger. An officer can recall any drone.
- If a change would alter these roles, ask before making it.

## Hardware limits
Laptop: Intel i5, 16 GB RAM, integrated graphics, no NVIDIA GPU.
- 2D top-down simulation only. No Isaac Sim, AirSim, Unreal or Gazebo.
- 1,000 to 3,000 particles; about 2 dashboard updates per second.
- Train scikit-learn models locally. Train YOLO on Google Colab, run inference only here.

## Tech stack
Python, NumPy, scikit-learn, SQLite, React with Leaflet (own drawn map, works offline). The dashboard is frontend only: no server, it loads the replay JSON saved by the simulator.

Layout: `sim/`, `ai/`, `dashboard/`, `tests/`

## Dashboard
- Simple language, responsive on phone and laptop.
- First screen: where the tiger is likely to be, what each drone or team should do, when it was last seen and how reliable that was.
- History tab: timeline, map replay, searched areas, actions taken.

## Reference repositories
Ideas only unless the licence allows reuse; keep the licence notice with any copied code.
- hadia1499/Drone-Swarm-Search-Rescue-Simulator (MIT): communication, battery, replay
- bambi-eco/Bambi-QGIS (MIT): turning detections into map coordinates
- WildlifeDatasets/wildlife-tools (MIT): not needed for the hackathon
- AngusMcGlynn/SwarmSAR: mostly empty functions, no licence file
- coderJT/SkyRescueAI: no licence file, do not copy code

## How to work
- Build one component at a time: simulator, estimator, allocator, movement model, dashboard, detector.
- Add tests for each, and use a fixed random seed for the demo.
- Explain new code in plain language; the developer is learning and must be able to defend it.
