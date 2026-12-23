"""Train and score the movement predictor. All data is SIMULATED.

    python -m ai.train_predictor           # train, pick settings, report validation
    python -m ai.train_predictor --final   # the same, then score the test maps and write the note

Maps are split by seed, so the model is always scored on maps it has never seen.
Settings are chosen on the validation maps only. The test maps are only built
and looked at with --final, which is meant to be run once, at the very end.
"""
import os

# Keep the laptop usable: few threads. Must be set before numpy is imported.
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import hashlib
import itertools
import math
import tempfile
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import balanced_accuracy_score, brier_score_loss, log_loss, roc_auc_score

from ai.motion import Dots, MotionModel
from ai.predictor import (FEATURE_NAMES, HISTORY_MIN, HORIZON_MIN, MODEL_PATH, MOVE_M, NOISE_M,
                          MovementPredictor, features, recent_heading, to_map)
from sim.config import SimConfig
from sim.tiger import Tiger
from sim.world import generate_world

ROOT = Path(__file__).resolve().parents[1]
NOTE_PATH = ROOT / "docs" / "results" / "movement-predictor.md"
CACHE = Path(tempfile.gettempdir()) / "zooguard_predictor_cache"

SPLITS = {"train": range(3000, 3120), "validation": range(3200, 3220), "test": range(4000, 4040)}
TIGERS_PER_MAP = 2
HOURS = 24
EVERY_MIN = 10                   # one training example every 10 minutes
WORKERS = 2                      # plus this process = 3 in total
SEED = 0                         # for the learner, shuffling and bootstrap
DOTS = 200                       # size of the ai/motion.py guess cloud
WALK_DRAWS = 2000                # random walks drawn for the random-walk baseline
BOOTSTRAP_DRAWS = 10000
MAX_TREES = 400
STAY, WALK, STRAIGHT, DOTAVG = ("Stay here", "Random walk", "Keep going straight",
                                "Average of motion.py dots")
MODEL = "Trained model"


# ---------- making the data ----------

def walk_tiger(world, rng):
    """One 24 h tiger. Returns true positions and a moving flag, one per minute."""
    cfg = SimConfig()
    tiger = Tiger(world, cfg.tiger, rng)
    per_minute = round(60 / cfg.dt)
    xy, moving = [(tiger.x, tiger.y)], [False]
    for step in range(1, HOURS * 60 * per_minute + 1):
        hour = (cfg.start_hour + (step - 1) * cfg.dt / 3600) % 24
        tiger.step(cfg.dt, hour)
        if step % per_minute == 0:
            xy.append((tiger.x, tiger.y))
            moving.append(tiger.speed > 0)
    return np.array(xy), np.array(moving)


def dot_guess(motion, track, hour, rng):
    """Baseline: average of many ai/motion.py dots, started along the observed direction."""
    x, y = track[-1]
    dots = Dots(np.full(DOTS, x), np.full(DOTS, y), rng)
    dots.heading[:] = recent_heading(track)
    back = track[-1] - track[-6]
    dots.moving[:] = math.hypot(*back) > 60
    for minute in range(HORIZON_MIN):
        motion.step(dots, 60.0, (hour + minute / 60) % 24, rng)
    return dots.x.mean(), dots.y.mean()


def make_map(job):
    """All examples from one map. `with_dots` is only needed for the maps we score."""
    map_seed, with_dots = job
    world = generate_world(map_seed)
    motion = MotionModel(world) if with_dots else None
    start_hour = SimConfig().start_hour
    out = {k: [] for k in ("X", "target", "moved_m", "moving", "hour", "map",
                           "stay", "straight", "dots", "origin", "truth", "heading", "steps")}
    for number in range(TIGERS_PER_MAP):
        tiger_rng, noise_rng, dot_rng = (np.random.default_rng(s) for s in
                                         np.random.SeedSequence([map_seed, number]).spawn(3))
        true_xy, moving = walk_tiger(world, tiger_rng)
        seen = true_xy + noise_rng.normal(0, NOISE_M, true_xy.shape)    # what the drone records
        out["steps"].extend(np.linalg.norm(np.diff(true_xy, axis=0), axis=1))
        for m in range(HISTORY_MIN, len(true_xy) - HORIZON_MIN, EVERY_MIN):
            track = seen[m - HISTORY_MIN:m + 1]
            hour = (start_hour + m / 60) % 24
            here, truth = track[-1], true_xy[m + HORIZON_MIN]
            h = recent_heading(track)
            d = truth - here
            out["X"].append(features(world, track, hour))
            out["target"].append((d @ (math.cos(h), math.sin(h)), d @ (-math.sin(h), math.cos(h))))
            out["moved_m"].append(math.dist(truth, true_xy[m]))
            out["moving"].append(moving[m])        # truth, used only to group the scores
            out["hour"].append(hour)
            out["map"].append(map_seed)
            out["origin"].append(here)
            out["heading"].append(h)
            out["truth"].append(truth)
            out["stay"].append(here)
            out["straight"].append(world.clamp(*(here + (here - track[-6]) * HORIZON_MIN / 5)))
            out["dots"].append(dot_guess(motion, track, hour, dot_rng) if with_dots else here)
    return {k: np.array(v) for k, v in out.items()}


def dataset(split):
    """Examples for one split, cached in the temp folder (rebuilt if the code changes)."""
    code = b"".join((ROOT / f).read_bytes() for f in
                    ("ai/predictor.py", "ai/train_predictor.py", "ai/motion.py",
                     "sim/tiger.py", "sim/world.py", "sim/config.py", "sim/types.py"))
    path = CACHE / f"{split}-{hashlib.sha256(code).hexdigest()[:16]}.npz"
    if path.exists():
        with np.load(path) as saved:
            return dict(saved)
    jobs = [(seed, split != "train") for seed in SPLITS[split]]
    with Pool(WORKERS) as pool:
        parts = pool.map(make_map, jobs)
    data = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **data)
    return data


# ---------- training ----------

def predicted_points(data, forward, side):
    """Model output (forward, side) back to map positions, like MovementPredictor does."""
    heading = data["heading"]
    x = data["origin"][:, 0] + forward * np.cos(heading) - side * np.sin(heading)
    y = data["origin"][:, 1] + forward * np.sin(heading) + side * np.cos(heading)
    cfg = SimConfig().map
    return np.stack([np.clip(x, 0, cfg.width_m - 1e-3), np.clip(y, 0, cfg.height_m - 1e-3)], 1)


def train_movement(train, val):
    """Try a few settings; keep whichever is closest (mean distance) on validation."""
    best = None
    grid = itertools.product(("absolute_error", "squared_error"), (0.03, 0.1), (15, 31))
    for loss, rate, leaves in grid:
        settings = dict(loss=loss, learning_rate=rate, max_leaf_nodes=leaves,
                        min_samples_leaf=200, l2_regularization=1.0,
                        early_stopping=False, random_state=SEED)
        models = [HistGradientBoostingRegressor(max_iter=MAX_TREES, **settings)
                  .fit(train["X"], train["target"][:, i]) for i in (0, 1)]
        stages = zip(*(m.staged_predict(val["X"]) for m in models))
        errors = [np.linalg.norm(predicted_points(val, f, s) - val["truth"], axis=1).mean()
                  for f, s in stages]
        trees = int(np.argmin(errors)) + 1
        print(f"  {loss:15s} rate {rate:<5} leaves {leaves:<3} trees {trees:<4} "
              f"validation mean error {errors[trees - 1]:.1f} m", flush=True)
        if best is None or errors[trees - 1] < best[0]:
            best = (errors[trees - 1], settings, trees)
    _, settings, trees = best
    models = [HistGradientBoostingRegressor(max_iter=trees, **settings)
              .fit(train["X"], train["target"][:, i]) for i in (0, 1)]
    return models, dict(settings, max_iter=trees)


def train_moves(train, val):
    """The yes/no model: will it move more than 150 m?"""
    y, y_val = train["moved_m"] > MOVE_M, val["moved_m"] > MOVE_M
    best = None
    for rate, leaves in itertools.product((0.03, 0.1), (7, 15, 31)):
        settings = dict(learning_rate=rate, max_leaf_nodes=leaves, min_samples_leaf=200,
                        l2_regularization=1.0, early_stopping=False, random_state=SEED)
        model = HistGradientBoostingClassifier(max_iter=MAX_TREES, **settings).fit(train["X"], y)
        losses = [log_loss(y_val, p[:, 1]) for p in model.staged_predict_proba(val["X"])]
        trees = int(np.argmin(losses)) + 1
        if best is None or losses[trees - 1] < best[0]:
            best = (losses[trees - 1], settings, trees)
    _, settings, trees = best
    model = HistGradientBoostingClassifier(max_iter=trees, **settings).fit(train["X"], y)
    return model, dict(settings, max_iter=trees)


# ---------- scoring ----------

def random_walk_offsets(steps):
    """End points of many 15-step walks whose step lengths are drawn from training tigers."""
    rng = np.random.default_rng(SEED)
    length = rng.choice(steps, (WALK_DRAWS, HORIZON_MIN))
    angle = rng.uniform(-math.pi, math.pi, (WALK_DRAWS, HORIZON_MIN))
    return np.stack([(length * np.cos(angle)).sum(1), (length * np.sin(angle)).sum(1)], 1)


def errors_by_method(predictor, data, offsets):
    """{method: (error in metres per example, share within 200 m per example)}."""
    X = data["X"]
    model = predicted_points(data, predictor.bundle["forward"].predict(X),
                             predictor.bundle["side"].predict(X))
    out = {}
    for name, points in ((MODEL, model), (STAY, data["stay"]), (STRAIGHT, data["straight"]),
                         (DOTAVG, data["dots"])):
        e = np.linalg.norm(points - data["truth"], axis=1)
        out[name] = (e, (e <= 200).astype(float))
    # random walk: the expected result of one random guess, per example
    error, within = np.empty(len(X)), np.empty(len(X))
    d = data["truth"] - data["origin"]
    for i in range(0, len(X), 500):
        miss = np.linalg.norm(offsets[None, :, :] - d[i:i + 500, None, :], axis=2)
        error[i:i + 500] = miss.mean(1)
        within[i:i + 500] = (miss <= 200).mean(1)
    out[WALK] = (error, within)
    return {name: out[name] for name in (MODEL, STAY, WALK, STRAIGHT, DOTAVG)}


def per_map(values, maps, keep, stat=np.mean):
    """One number per map (maps with no examples in `keep` are left out)."""
    return np.array([stat(values[(maps == m) & keep]) for m in np.unique(maps)
                     if ((maps == m) & keep).any()])


def interval(differences):
    """95% bootstrap interval for the average, resampling whole maps."""
    rng = np.random.default_rng(SEED)
    picks = rng.integers(len(differences), size=(BOOTSTRAP_DRAWS, len(differences)))
    return np.percentile(differences[picks].mean(1), [2.5, 97.5])


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return lines + ["| " + " | ".join(r) + " |" for r in rows] + [""]


def score(predictor, data, offsets):
    """The results section (markdown lines) for one split."""
    errors = errors_by_method(predictor, data, offsets)
    maps = data["map"]
    every = np.ones(len(maps), bool)
    maps_n = len(np.unique(maps))
    lines = [f"{maps_n} maps, {len(maps)} predictions. Each number is worked out per map, "
             "then averaged over maps.", ""]
    lines += table(["Method", "Mean error (m)", "Median error (m)", "Within 200 m"], [
        [name, f"{per_map(e, maps, every).mean():.0f}",
         f"{per_map(e, maps, every, np.median).mean():.0f}",
         f"{per_map(w, maps, every).mean():.0%}"] for name, (e, w) in errors.items()])

    mine = per_map(errors[MODEL][0], maps, every)
    rows, verdict = [], []
    for name, (e, _) in errors.items():
        if name == MODEL:
            continue
        other = per_map(e, maps, every)
        diff = mine - other
        low, high = interval(diff)
        rows.append([name, f"{diff.mean():+.0f}", f"{low:+.0f} to {high:+.0f}",
                     f"{(diff < 0).sum()} of {len(diff)}"])
        share = abs(diff.mean()) / other.mean()
        if high < 0:
            verdict.append(f"- Against '{name}': the model is better, by {-diff.mean():.0f} m "
                           f"({share:.0%}) on average.")
        elif low > 0:
            verdict.append(f"- Against '{name}': the model is WORSE, by {diff.mean():.0f} m "
                           f"({share:.0%}) on average. It does not beat this baseline.")
        else:
            verdict.append(f"- Against '{name}': no clear difference (the interval includes zero)."
                           " It does not beat this baseline.")
    lines += ["Paired difference per map in mean error: model minus other "
              "(negative = model closer).", ""]
    lines += table(["Model versus", "Mean difference (m)", "95% interval (m)", "Maps won"], rows)
    lines += ["Verdict:", ""] + verdict + [""]

    night = (data["hour"] < 6) | (data["hour"] >= 18)
    groups = {"Moving": data["moving"], "Resting": ~data["moving"], "Night": night, "Day": ~night}
    lines += ["Mean error (m) by situation. Moving or resting is the simulator's truth at the "
              "moment of prediction, used only to group the scores.", ""]
    lines += table(["Method"] + [f"{g} ({keep.mean():.0%})" for g, keep in groups.items()], [
        [name] + [f"{per_map(e, maps, keep).mean():.0f}" for keep in groups.values()]
        for name, (e, _) in errors.items()])

    y = data["moved_m"] > MOVE_M
    p = predictor.bundle["moves"].predict_proba(data["X"])[:, 1]
    base = predictor.bundle["base_rate"]
    flat = np.full(len(y), base)
    gain = per_map((p - y) ** 2, maps, every) - per_map((flat - y) ** 2, maps, every)
    low, high = interval(gain)
    lines += [f"Will it move more than {MOVE_M:.0f} m in {HORIZON_MIN} minutes? It did in "
              f"{y.mean():.0%} of these cases (training base rate {base:.0%}).", ""]
    lines += table(["Method", "Balanced accuracy", "AUC", "Brier score (lower is better)"], [
        [MODEL, f"{balanced_accuracy_score(y, p > 0.5):.2f}", f"{roc_auc_score(y, p):.2f}",
         f"{brier_score_loss(y, p):.3f}"],
        ["Always the base rate", f"{balanced_accuracy_score(y, flat > 0.5):.2f}", "0.50",
         f"{brier_score_loss(y, flat):.3f}"]])
    lines += [f"Brier difference per map (model minus base rate): {gain.mean():+.3f}, "
              f"95% interval {low:+.3f} to {high:+.3f}.", ""]
    return lines


# ---------- what matters most ----------

def group_of(name):
    """Plain-language group for a feature name."""
    if name.startswith(("move_", "straightness", "spread", "turn_")):
        return "Past movement (speed, direction, turning)"
    if name.startswith(("hour_", "night")):
        return "Time of day"
    if name.startswith(("canopy_", "cover_")):
        return "Tree cover in the directions around"
    if name.startswith("water"):
        return "Water (distance and which way it lies)"
    if name.startswith("people"):
        return "Villages and roads (distance and which way)"
    if name.startswith(("blocked", "gap_", "here_inside")):
        return "Fence, gaps and map edge"
    return "Ground right here and the trail"


def importance(predictor, val):
    """Shuffle one group of features at a time on validation maps and see what gets worse."""
    rng = np.random.default_rng(SEED)
    b, y = predictor.bundle, val["moved_m"] > MOVE_M

    def measure(X):
        points = predicted_points(val, b["forward"].predict(X), b["side"].predict(X))
        error = np.linalg.norm(points - val["truth"], axis=1)
        return (per_map(error, val["map"], np.ones(len(error), bool)).mean(),
                roc_auc_score(y, b["moves"].predict_proba(X)[:, 1]))

    error0, auc0 = measure(val["X"])
    results = []
    for group in sorted({group_of(n) for n in FEATURE_NAMES}):
        columns = [i for i, n in enumerate(FEATURE_NAMES) if group_of(n) == group]
        changes = []
        for _ in range(3):
            X = val["X"].copy()
            X[:, columns] = X[rng.permutation(len(X))][:, columns]
            error, auc = measure(X)
            changes.append((error - error0, auc0 - auc))
        results.append((group, *np.mean(changes, axis=0)))
    results.sort(key=lambda r: -r[1])
    return ["What matters most (validation maps; each group of inputs is shuffled, and we see how "
            "much worse the model gets):", ""] + table(
        ["Inputs shuffled", "Extra position error (m)", "Drop in move/stay AUC"],
        [[g, f"{e:+.1f}", f"{a:+.3f}"] for g, e, a in results])


# ---------- the run ----------

def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--final", action="store_true",
                        help="also score the test maps and write the results note (run once)")
    final = parser.parse_args().final

    began = time.time()
    print("Building data (SIMULATED)...", flush=True)
    train, val = dataset("train"), dataset("validation")
    print(f"  train {len(train['X'])} examples, validation {len(val['X'])}, "
          f"{time.time() - began:.0f} s", flush=True)

    fit_began = time.time()
    (forward, side), movement_settings = train_movement(train, val)
    moves, moves_settings = train_moves(train, val)
    fit_seconds = time.time() - fit_began

    predictor = MovementPredictor({
        "forward": forward, "side": side, "moves": moves,
        "feature_names": list(FEATURE_NAMES),
        "sklearn_version": sklearn.__version__,
        "seeds": {"learner": SEED, **{k: [v[0], v[-1]] for k, v in SPLITS.items()}},
        "base_rate": float((train["moved_m"] > MOVE_M).mean()),
        "typical_error_m": 0.0,
        "metadata": {"data": "SIMULATED", "horizon_min": HORIZON_MIN, "history_min": HISTORY_MIN,
                     "noise_m": NOISE_M, "move_m": MOVE_M, "train_examples": len(train["X"]),
                     "movement_settings": movement_settings, "moves_settings": moves_settings},
    })
    points = predicted_points(val, forward.predict(val["X"]), side.predict(val["X"]))
    predictor.bundle["typical_error_m"] = float(
        np.median(np.linalg.norm(points - val["truth"], axis=1)))
    predictor.save()
    size = MODEL_PATH.stat().st_size / 1e6

    offsets = random_walk_offsets(train["steps"])
    val_lines = score(predictor, val, offsets)
    what = importance(predictor, val)
    print("\n".join(["", "VALIDATION (simulated)", ""] + val_lines + what))
    print(f"movement settings: {movement_settings}\nmove/stay settings: {moves_settings}")
    print(f"model {size:.2f} MB, training {fit_seconds:.0f} s, "
          f"total {time.time() - began:.0f} s", flush=True)
    if not final:
        return

    print("Scoring the TEST maps...", flush=True)
    test_lines = score(predictor, dataset("test"), offsets)
    s = SPLITS
    note = [
        "# Movement predictor - SIMULATED DATA", "",
        "Map and tiger are simulated by rules we wrote. This is not real animal data.", "",
        "## Setup", "",
        f"- Question: where will the tiger be {HORIZON_MIN} minutes from now?",
        f"- Inputs: a noisy track (true position + {NOISE_M:.0f} m Gaussian noise per axis, one a "
        f"minute, last {HISTORY_MIN} minutes), the map, the time of day. Nothing about the "
        "tiger's mood, goal, thirst or personality.",
        f"- Model: scikit-learn {sklearn.__version__} HistGradientBoosting: one regressor each for "
        "forward and sideways movement, one classifier for move/stay "
        f"({len(FEATURE_NAMES)} features).",
        f"- Split by map: train {s['train'][0]}-{s['train'][-1]}, validation "
        f"{s['validation'][0]}-{s['validation'][-1]}, test {s['test'][0]}-{s['test'][-1]}. "
        f"{TIGERS_PER_MAP} tigers per map, {HOURS} h from 17:00, one example every "
        f"{EVERY_MIN} minutes ({len(train['X'])} training examples).",
        "- Settings were chosen on the validation maps only. The test maps were scored with "
        "`python -m ai.train_predictor --final`.",
        f"- Chosen (movement): {movement_settings['loss']}, learning rate "
        f"{movement_settings['learning_rate']}, {movement_settings['max_leaf_nodes']} leaves, "
        f"{movement_settings['max_iter']} trees.",
        f"- Chosen (move/stay): learning rate {moves_settings['learning_rate']}, "
        f"{moves_settings['max_leaf_nodes']} leaves, {moves_settings['max_iter']} trees.",
        f"- Saved model: {size:.2f} MB. Training, including trying settings: {fit_seconds:.0f} s "
        "on a laptop.", "",
        "## Baselines", "",
        f"- {STAY}: it will be where it was last seen (the best single guess of a random walk).",
        f"- {WALK}: the average result of one random walk from there, with step lengths taken "
        "from the training tigers.",
        f"- {STRAIGHT}: carries on at the velocity of the last 5 minutes.",
        f"- {DOTAVG}: average of {DOTS} guesses from the particle filter's motion rules, started "
        "in the observed direction. A simple use of those rules, not the full filter.", "",
        "## Test results", ""] + test_lines + ["## What the model uses", ""] + what + [
        "## Limitations", "",
        "- The tiger is rule-based and synthetic. These numbers say nothing about how a real "
        "animal would behave.",
        "- The model learnt this simulator's habits. If the rules change, it must be retrained.",
        "- The gain comes from periods when the tiger is moving. While it rests, 'Stay here' "
        "is about as good or slightly better (see the table by situation).",
        "- Every example has a full 30-minute track with no gaps. Real contact is patchier; "
        "shorter tracks give an answer but their accuracy has not been measured.",
        f"- `typical_error_m` is one figure for all situations (validation median, "
        f"{predictor.bundle['typical_error_m']:.0f} m). The true error is usually smaller when "
        "the tiger rests and larger when it moves.", ""]
    NOTE_PATH.parent.mkdir(parents=True, exist_ok=True)
    NOTE_PATH.write_text("\n".join(note), encoding="utf-8")
    print("\n".join(["", "TEST (simulated)", ""] + test_lines))
    print(f"note written to {NOTE_PATH}")


if __name__ == "__main__":
    main()
