"""How well do we locate the (simulated) tiger? A fair comparison of four methods.

    python -m ai.evaluate --split dev  [--runs N] [--workers 4] [--out PATH]

Fairness: inside one run every method reads the SAME StepResults, so they all
get identical evidence. Only the scoring code below ever asks for the truth.

A "run" is one seed (one map and one tiger) flown for 6 hours. The samples
inside a run are strongly linked to each other, so for statistics we first
average each run and then compare methods run by run.
"""
import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from sim.patrol import ScriptedPatrol
from sim.simulator import Simulator
from sim.types import Command, DroneStatus

from .estimator import EstimatorConfig, LocationEstimator

DEV_SEEDS = tuple(range(1000, 1020))    # for tuning: look at these as often as you like
TEST_SEEDS = tuple(range(5000, 5040))   # for the final report only
# (2000-2039 were used to report an earlier version of the filter, so they are retired)

HOURS = 6
SAMPLE_EVERY_S = 300
BOOTSTRAP_DRAWS = 10_000
BOOTSTRAP_SEED = 12345
MIN_RUNS_FOR_VERDICT = 5

FULL, NO_EMPTY = "Full filter", "Filter without empty searches"
LAST, TRUSTED = "Last sighting", "Last trusted sighting"
METHODS = (FULL, NO_EMPTY, LAST, TRUSTED)
FILTERS = (FULL, NO_EMPTY)
CONTROLLERS = ("ScriptedPatrol", "ChaseLast")


# ---------- the two simple baselines ----------

def is_trusted(obs):
    return obs.kind in ("camera", "pugmark") or (obs.kind == "thermal" and obs.confidence > 0.6)


class LastSighting:
    """Guess = where the most recently SEEN report was. No AI at all."""

    def __init__(self, world, trusted_only=False):
        self.x, self.y = world.enclosure        # until the first report
        self.t_seen = -1.0
        self.trusted_only = trusted_only

    def update(self, observations):
        for obs in observations:
            if self.trusted_only and not is_trusted(obs):
                continue
            # "newest" means newest t_seen: a late report of an old event does not count
            if obs.t_seen >= self.t_seen:
                self.x, self.y, self.t_seen = obs.x, obs.y, obs.t_seen


class ChaseLast:
    """Simple drone controller: D1-D4 search around the last trusted sighting.

    Each drone gets its own random point a few hundred metres from the sighting
    and keeps it until it gets there. It only sees reports, never the truth.
    """
    DRONES = ("D1", "D2", "D3", "D4")
    SCATTER_M = 300.0           # standard deviation in x and in y

    def __init__(self, world, sighting, seed=0):
        self.world, self.sighting = world, sighting
        self.rng = np.random.default_rng(seed)
        self.targets = {}

    def _new_target(self):
        dx, dy = self.rng.normal(0, self.SCATTER_M, 2)
        x, y = self.world.clamp(self.sighting.x + dx, self.sighting.y + dy)
        return float(x), float(y)

    def commands(self, drones):
        out = []
        for d in drones:
            if d.id not in self.DRONES or d.recalled or d.status not in (DroneStatus.READY, DroneStatus.FLYING):
                continue
            goal = self.targets.get(d.id)
            arrived = goal is not None and d.status == DroneStatus.FLYING \
                and np.hypot(d.x - goal[0], d.y - goal[1]) < 5
            if goal is None or arrived:
                goal = self.targets[d.id] = self._new_target()
            out.append(Command(d.id, "goto", *goal))
        return out


# ---------- one run ----------

def run_one(job):
    """Fly one seed with one controller. Returns per-sample scores for each method."""
    seed, controller_name, hours = job
    sim = Simulator(seed=seed)
    world = sim.world
    filters = {
        FULL: LocationEstimator(world, seed=seed, start_hour=sim.cfg.start_hour),
        NO_EMPTY: LocationEstimator(world, seed=seed, start_hour=sim.cfg.start_hour,
                                    cfg=EstimatorConfig(use_empty_searches=False)),
    }
    sightings = {LAST: LastSighting(world), TRUSTED: LastSighting(world, trusted_only=True)}
    if controller_name == "ChaseLast":
        controller = ChaseLast(world, sightings[TRUSTED], seed)
    else:
        controller = ScriptedPatrol(world)

    errors = {m: [] for m in METHODS}
    covered = {m: [] for m in FILTERS}
    areas = {m: [] for m in FILTERS}
    steps = int(round(hours * 3600 / sim.cfg.dt))
    sample_every = int(round(SAMPLE_EVERY_S / sim.cfg.dt))
    commands = ()
    for step in range(1, steps + 1):
        result = sim.step(commands)
        for f in filters.values():
            f.update(result)
        for s in sightings.values():
            s.update(result.observations)
        commands = controller.commands(result.drones)

        if step % sample_every == 0:
            tiger = sim.truth()                 # for scoring ONLY
            for name, f in filters.items():
                guess = f.estimate()
                errors[name].append(np.hypot(guess.x - tiger.x, guess.y - tiger.y))
                area = f.likely_area(0.9)
                covered[name].append(bool(area[world.cell(tiger.x, tiger.y)]))
                areas[name].append(area.sum() * world.cell_m ** 2 / 1e6)
            for name, s in sightings.items():
                errors[name].append(np.hypot(s.x - tiger.x, s.y - tiger.y))
    return {"seed": seed, "controller": controller_name,
            "errors": errors, "covered": covered, "areas": areas}


def run_all(seeds, workers, hours=HOURS):
    jobs = [(seed, c, hours) for c in CONTROLLERS for seed in seeds]
    if workers <= 1:
        return [run_one(j) for j in jobs]
    # One maths thread per worker, or the workers fight over the processor.
    # Set before the workers start: they inherit these and only then load NumPy.
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(run_one, jobs))


# ---------- statistics ----------

def bootstrap_interval(differences):
    """95% confidence interval for the average difference.

    Pretend our runs are the whole world: draw the same number of runs again
    and again (with repeats), and see how much the average moves.
    """
    differences = np.asarray(differences, float)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    picks = rng.integers(len(differences), size=(BOOTSTRAP_DRAWS, len(differences)))
    low, high = np.percentile(differences[picks].mean(axis=1), [2.5, 97.5])
    return float(low), float(high)


def verdict(other, mean_diff, low, high, runs):
    """Plain words. mean_diff = full filter error minus the other error (negative is good)."""
    if runs < MIN_RUNS_FOR_VERDICT:
        return f"Against '{other}': only {runs} run(s), too few to judge."
    if high < 0:
        return f"Against '{other}': the full filter is better, by {-mean_diff:.0f} m on average."
    if low > 0:
        return f"Against '{other}': the full filter is WORSE, by {mean_diff:.0f} m on average."
    return (f"Against '{other}': no clear difference (average {mean_diff:+.0f} m, "
            "and the interval includes zero).")


def summarise(results, controller):
    """Tables and verdict for one controller, as Markdown lines."""
    runs = sorted((r for r in results if r["controller"] == controller), key=lambda r: r["seed"])
    per_run = {m: np.array([np.mean(r["errors"][m]) for r in runs]) for m in METHODS}

    lines = [f"## Drones flown by {controller}", "",
             "| Method | Mean error (m) | Median error (m) | True cell in 90% area | Mean 90% area (km2) |",
             "|---|---|---|---|---|"]
    for m in METHODS:
        median = np.median(np.concatenate([r["errors"][m] for r in runs]))
        share, area = "-", "-"
        if m in FILTERS:
            share = f"{np.mean([np.mean(r['covered'][m]) for r in runs]):.0%}"
            area = f"{np.mean([np.mean(r['areas'][m]) for r in runs]):.2f}"
        lines.append(f"| {m} | {per_run[m].mean():.0f} | {median:.0f} | {share} | {area} |")

    lines += ["", "Paired difference per run: full filter minus other (negative = full filter closer).", "",
              "| Full filter versus | Mean difference (m) | 95% interval (m) | Runs won by full filter |",
              "|---|---|---|---|"]
    words = []
    for m in METHODS[1:]:
        diff = per_run[FULL] - per_run[m]
        low, high = bootstrap_interval(diff)
        lines.append(f"| {m} | {diff.mean():+.0f} | {low:+.0f} to {high:+.0f} | "
                     f"{int((diff < 0).sum())} of {len(diff)} |")
        words.append(f"- {verdict(m, diff.mean(), low, high, len(diff))}")
    inside = np.mean([np.mean(r["covered"][FULL]) for r in runs])
    words.append(f"- The full filter's \"90% area\" really held the tiger in {inside:.0%} of samples "
                 "(an honest 90% area would be close to 90%).")
    return lines + ["", "Verdict:", ""] + words + [""]


def report(results, split, seeds, hours=HOURS):
    lines = [
        "# Location estimate evaluation - SIMULATED DATA", "",
        "Map, tiger, sensors and drones are all simulated. This is not real incident data.", "",
        f"- Split: {split}",
        f"- Seeds: {seeds[0]} to {seeds[-1]} ({len(seeds)} runs; each seed sets both the map and the tiger)",
        f"- Each run: {hours:g} hours, scored every {SAMPLE_EVERY_S // 60} minutes",
        f"- Filters: {EstimatorConfig().particles} particles. All methods in a run get identical evidence.",
        "- Drone controllers are reported separately, because where drones fly changes the evidence.",
        "- Mean error is the average of the per-run means; median error is over all samples.",
        f"- Interval: bootstrap over runs, {BOOTSTRAP_DRAWS} draws, fixed seed.", "",
    ]
    for controller in CONTROLLERS:
        lines += summarise(results, controller)
    lines += [
        "## Limitations", "",
        "- The filter's motion settings were matched to the simulated tiger's average spread on development maps.",
        "- The filter is assumed to know the sensor characteristics (the same formulas the simulator uses).",
        "- This is not real animal data, so these numbers say nothing about performance in the field.", "",
    ]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Compare location methods (simulated data).")
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--runs", type=int, help="use only the first N seeds of the split")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", help="also write the report to this Markdown file")
    args = parser.parse_args(argv)

    seeds = DEV_SEEDS if args.split == "dev" else TEST_SEEDS
    if args.runs is not None:
        if not 1 <= args.runs <= len(seeds):
            parser.error(f"--runs must be between 1 and {len(seeds)} for the {args.split} split")
        seeds = seeds[:args.runs]

    print(f"NOTE: test seeds ({TEST_SEEDS[0]}-{TEST_SEEDS[-1]}) are ONLY for the final report. "
          "Never tune on them; use --split dev.")
    if args.split == "test":
        print("*** You are running the TEST split. ***")
    sys.stdout.flush()

    text = report(run_all(seeds, args.workers), args.split, seeds)
    print(text)
    if args.out:
        path = Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        print(f"Written to {path}")


if __name__ == "__main__":
    main()
