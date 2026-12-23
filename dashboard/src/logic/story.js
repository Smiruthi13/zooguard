// Finds the steps of the story in the recorded run and words them from its data.
import { clock, indexAt } from './replay.js';
import { baseView, sharedSightings, wholeMap } from './swarm.js';
import { allObservations } from './replay.js';
import { agoText, distanceText } from './sentences.js';

const around = (id, x, y, reach) => ({ id, key: `${Math.round(x)},${Math.round(y)}`, bounds: [x - reach, y - reach * 0.7, x + reach, y + reach * 0.7] });
const LAYERS = { likely: true, searched: false, jobs: true };

export function buildStory(replay) {
  const { world } = replay;
  const ai = replay.ai.frames;
  const at = (t) => clock(replay.start_hour, t);
  const aiAt = (t) => ai[Math.max(0, indexAt(ai, t))];
  const estimate = (t) => aiAt(t).estimate;
  const steps = [];
  const add = (step) => steps.push({ layers: LAYERS, ...step });

  add({
    id: 'base', title: 'Five drones wait at one base', from: 0, to: 9, camera: baseView(world),
    layers: { likely: false, searched: false, jobs: false },
    text: ['Each drone has its own numbered pad. Every flight starts here and ends here, because this is where batteries are charged.',
      'The base sits outside the reserve fence, beside a road.'],
  });
  add({
    id: 'takeoff', title: 'Four take off, one stays charged', from: 10, to: 52, camera: baseView(world),
    layers: { likely: false, searched: false, jobs: true },
    text: ['They climb straight up before moving sideways. No drone flies lower than 50 metres, so it can never come too close to the tiger, even one nobody has seen.',
      'The fifth waits on its pad with a full battery. It will matter later.'],
  });

  const shared = sharedSightings(allObservations(replay.frames), ai);
  const first = shared[0];
  if (first) {
    const e = estimate(first.t - 10);
    add({
      id: 'glow', title: 'Each one gets a different place to look', from: 52, to: Math.max(60, first.t - 5),
      camera: around('glow', (world.base[0] + e.x) / 2, (world.base[1] + e.y) / 2, Math.max(900, Math.hypot(world.base[0] - e.x, world.base[1] - e.y) * 0.75)),
      text: ['The orange glow is where the tiger probably is: brighter means more likely. The pool of light under each drone is what its heat camera can see.',
        'ZooGuard sends each drone somewhere different, so two of them never do the same job.'],
    });
    add({
      id: 'share', title: `${first.by} sees something warm, and every drone gets the news`, from: first.t, to: first.t + 85,
      camera: around('share', (world.base[0] + first.x) / 2, (world.base[1] + first.y) / 2, Math.max(500, Math.hypot(world.base[0] - first.x, world.base[1] - first.y) * 0.72)),
      text: [`At ${at(first.t)} one heat camera picks up the tiger. The sighting goes to the base, the map of likely places is updated, and new jobs go out to the others.`,
        'This is what makes them a swarm: one drone looks, and all of them know.'],
    });
    add({
      id: 'track', title: 'One follows, the others get ahead', from: first.t + 90, to: first.t + 330,
      camera: around('track', estimate(first.t + 210).x, estimate(first.t + 210).y, 420),
      text: ['The drone in the best position becomes the Tracker and stays with the tiger. The Scout checks the ground ahead, the Watcher waits where it may come out, and the Guardian covers the village side.',
        'These jobs are not fixed. Any drone can take any of them.'],
    });
  }

  // Of the forecasts made while the tiger is on the move, show the first clear one.
  const next = ai.find((f) => first && f.t > first.t + 330 && f.forecast?.move_chance > 0.6
    && Math.hypot(f.forecast.x - f.estimate.x, f.forecast.y - f.estimate.y) > 150);
  if (next) {
    add({
      id: 'next', title: 'It learns where a tiger goes next', from: next.t, to: next.t + 25,
      camera: around('next', (next.estimate.x + next.forecast.x) / 2, (next.estimate.y + next.forecast.y) / 2, 420),
      layers: { ...LAYERS, next: true },
      text: ['A trained model looks at the last few minutes of movement and the ground ahead, then guesses where the tiger will be in 15 minutes.',
        'It is only a guess and can be hundreds of metres off, so it is shown to people and does not steer the drones.'],
    });
  }

  const relief = ai.find((f) => first && f.t > first.t && f.assignments.some((a) => a.role === 'relief'));
  if (relief) {
    const id = relief.assignments.find((a) => a.role === 'relief').drone_id;
    const old = relief.assignments.find((a) => a.role === 'tracker')?.drone_id;
    const e = relief.estimate;
    add({
      id: 'relief', title: `${old ?? 'The Tracker'} runs low, so ${id} comes to take over`, from: relief.t - 10, to: relief.t + 260,
      camera: around('relief', (world.base[0] + e.x) / 2, (world.base[1] + e.y) / 2, Math.max(500, Math.hypot(world.base[0] - e.x, world.base[1] - e.y) * 0.75)),
      text: ['A battery lasts about 30 minutes. ZooGuard works out how long the flight takes and launches the replacement early, so that it arrives before the Tracker has to leave.',
        'The others go home to charge.'],
    });
  }

  const lost = ai.find((f, i) => first && f.t > first.t && f.situation === 'lost' && ai[i - 1]?.situation === 'contact');
  if (lost) {
    const again = shared.find((s) => s.t > lost.t);
    const end = Math.min(again ? again.t - 30 : lost.t + 900, lost.t + 900);
    const e = estimate(end);
    add({
      id: 'lost', title: 'Then the trees hide it', from: lost.t - 300, to: end,
      camera: around('lost', e.x, e.y, Math.max(700, e.spread_m * 3)),
      layers: { likely: true, searched: true, jobs: true }, searchedFrom: lost.t - 600,
      text: ['Heat does not pass well through thick leaves. When contact is lost, the glow spreads out: these are all the places the tiger could have reached by now.',
        'A spot that was searched and found empty counts for less, but only a little less under dense trees, because the tiger may still be there.'],
    });
    if (again) {
      add({
        id: 'again', title: `${again.by} finds it again`, from: again.t - 20, to: again.t + 100,
        camera: around('again', again.x, again.y, 480),
        text: [`At ${at(again.t)} the glow shrinks back to one place and the swarm gathers around it.`,
          'It will be lost and found several more times. That is normal in forest, and it is why the likely area matters more than any single sighting.'],
      });
      const t = Math.min(replay.frames.at(-1).t, again.t + 130);
      const real = replay.truth[Math.max(0, indexAt(replay.truth, t))];
      const guess = estimate(t);
      add({
        id: 'truth', title: 'Was it right?', from: t, to: t, truth: true,
        camera: around('truth', guess.x, guess.y, 420),
        text: [`Because this is a simulation, we can check. The real tiger is shown now, and the best guess is ${distanceText(Math.hypot(real.x - guess.x, real.y - guess.y))} away from it.`,
          'ZooGuard never sees this position while it is searching.'],
      });
    }
  }
  return steps;
}

export { wholeMap, agoText };
