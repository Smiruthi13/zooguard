import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { indexAt, dronesAt, clock, allObservations } from '../src/logic/replay.js';
import { decodeMap, fenceSegments } from '../src/logic/map.js';
import { agoText, beliefText, direction, distanceText, lastSeen, villageLevel, whereSentence } from '../src/logic/sentences.js';
import { buildEvents } from '../src/logic/events.js';
import { drawnAt } from '../src/logic/swarm.js';
import { buildStory } from '../src/logic/story.js';
import { spreadOut } from '../src/map/scene.js';
import { forecastText } from '../src/logic/sentences.js';
import { parseReplay, validateReplay } from '../src/logic/validate.js';

const text = readFileSync(new URL('../public/demo.json', import.meta.url), 'utf8');
const demo = JSON.parse(text);

test('indexAt never picks a later item', () => {
  const items = [{ t: 60 }, { t: 120 }, { t: 180 }];
  assert.equal(indexAt(items, 59), -1);
  assert.equal(indexAt(items, 60), 0);
  assert.equal(indexAt(items, 179.9), 1);
  assert.equal(indexAt(items, 999), 2);
});

test('drones move smoothly but battery and status do not look ahead', () => {
  const frame = (t, x, battery_min) => ({ t, drones: [{ id: 'D1', x, y: 0, altitude: x, battery_min }] });
  const frames = [frame(0, 0, 30), frame(30, 90, 29)];
  assert.deepEqual(dronesAt(frames, 10, true)[0], { id: 'D1', x: 30, y: 0, altitude: 30, battery_min: 30 });
  assert.equal(dronesAt(frames, 10, false)[0].x, 0);
});

test('clock counts from the start hour and wraps at midnight', () => {
  assert.equal(clock(17, 310), '17:05');
  assert.equal(clock(23, 3660), '00:01');
});

test('probability map decodes and a wrong size is refused', () => {
  const map = demo.ai.frames[0].map;
  const bytes = decodeMap(map);
  assert.equal(bytes.length, map.rows * map.cols);
  assert.equal(Math.max(...bytes), 255);
  assert.throws(() => decodeMap({ ...map, rows: 1 }));
});

test('the fence has pieces but stays open at the gaps', () => {
  const w = demo.world;
  for (const [x1, y1, x2, y2] of fenceSegments(w)) {
    for (const [gx, gy] of w.fence_gaps) assert.ok(Math.hypot((x1 + x2) / 2 - gx, (y1 + y2) / 2 - gy) > w.gap_radius);
  }
  assert.ok(fenceSegments(w).length > 100);
});

test('plain words for numbers', () => {
  assert.equal(distanceText(3), '10 m');
  assert.equal(distanceText(312), '300 m');
  assert.equal(distanceText(1503), '1.5 km');
  assert.equal(agoText(30), 'less than a minute ago');
  assert.equal(agoText(4860), '1 h 21 min ago');
  assert.equal(direction({ x: 0, y: 100 }, { x: 0, y: 0 }), 'north'); // y grows downward
  assert.equal(beliefText(0.97), 'Very likely genuine (97%)');
});

test('not yet seen is handled', () => {
  const seen = lastSeen(demo.ai.frames[0].estimate, 60);
  assert.equal(seen.when, 'Not yet seen');
  assert.equal(seen.trust, null);
  assert.equal(lastSeen(undefined, 0).when, 'Not yet seen');
});

test('village levels use the thresholds', () => {
  assert.equal(villageLevel(0.149).id, 'calm');
  assert.equal(villageLevel(0.15).id, 'caution');
  assert.equal(villageLevel(0.4).id, 'caution');
  assert.equal(villageLevel(0.41).id, 'warning');
  assert.match(villageLevel(0.41).detail, /41% chance/);
});

test('a wide estimate says so, a tight one names the ground and a distance', () => {
  const base = { x: 2500, y: 2000, area90_km2: 10.8 };
  assert.match(whereSentence(demo.world, { ...base, spread_m: 1500 }).title, /wide area/);
  const tight = whereSentence(demo.world, { ...base, spread_m: 60 });
  assert.match(tight.title, /^Tiger probably /);
  assert.match(tight.detail, /within 60 m/);
});

test('timeline is in time order and covers every kind', () => {
  const events = buildEvents(demo);
  assert.ok(events.every((e, i) => i === 0 || e.t >= events[i - 1].t));
  for (const type of ['report', 'reason', 'situation', 'action']) assert.ok(events.some((e) => e.type === type), type);
  assert.equal(events.filter((e) => e.type === 'report').length, allObservations(demo.frames).length);
});

test('file checking accepts the demo and explains bad files', () => {
  assert.ok(parseReplay(text));
  assert.throws(() => parseReplay('not json'), /not readable JSON/);
  assert.throws(() => parseReplay('{"a":1}'), /not a ZooGuard replay/);
  assert.throws(() => validateReplay({ ...demo, ai: undefined }), /no AI results/);
  assert.throws(() => validateReplay({ ...demo, frames: [] }), /frames/);
  assert.throws(() => validateReplay({ ...demo, world: { ...demo.world, terrain: [] } }), /wrong size/);
});

test('drones sit on separate pads at base and at their true place when away', () => {
  const world = { base: [1000, 1000] };
  const spots = [1, 2, 3, 4, 5].map((n) => drawnAt(world, { id: `D${n}`, x: 1000, y: 1000, altitude: 0 }));
  assert.equal(new Set(spots.map((p) => `${p.x},${p.y}`)).size, 5);
  assert.deepEqual(drawnAt(world, { id: 'D1', x: 1400, y: 1000, altitude: 80 }), { x: 1400, y: 1000 });
  assert.ok(drawnAt(world, { id: 'D1', x: 1000, y: 1000, altitude: 80 }).y < spots[0].y);
});

test('the story runs in time order and starts with take-off', () => {
  const steps = buildStory(parseReplay(text));
  assert.deepEqual(steps.slice(0, 2).map((s) => s.id), ['base', 'takeoff']);
  assert.ok(steps.length >= 6);
  steps.forEach((s) => assert.ok(s.to >= s.from && s.title && s.text.length && s.camera.bounds.every(Number.isFinite), s.id));
});

test('the forecast is put into words, and missing without a track', () => {
  assert.equal(forecastText(null), null);
  assert.match(forecastText({ x: 1, y: 1, move_chance: 0.8 }), /move on.*80%/);
  assert.match(forecastText({ x: 1, y: 1, move_chance: 0.1 }), /stay close.*90%/);
});

test('badges that would overlap are nudged apart', () => {
  const out = spreadOut([{ x: 10, y: 10 }, { x: 10, y: 10 }, { x: 14, y: 10 }], 20);
  for (let i = 0; i < 3; i += 1) for (let j = 0; j < i; j += 1) assert.ok(Math.hypot(out[i].x - out[j].x, out[i].y - out[j].y) > 17);
});
