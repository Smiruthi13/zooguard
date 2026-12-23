// Checking a loaded file before showing it, so a wrong file gives a clear message.
import { decodeMap } from './map.js';

const num = (v) => typeof v === 'number' && Number.isFinite(v);

function need(ok, what) {
  if (!ok) throw new Error(what);
}

const inOrder = (items) => items.every((item, i) => num(item?.t) && (i === 0 || item.t >= items[i - 1].t));
const list = (v) => Array.isArray(v);
const point = (p) => list(p) && num(p[0]) && num(p[1]);
const spot = (p) => num(p?.x) && num(p?.y);

export function validateReplay(data) {
  need(data && data.format === 'zooguard-replay', 'This is not a ZooGuard replay file.');
  need(data.version === 1, 'This replay version is not supported.');
  need(num(data.start_hour), 'The start time is missing.');

  const w = data.world;
  need(w && num(w.rows) && num(w.cols) && num(w.cell_m) && num(w.width) && num(w.height), 'The map is missing.');
  const cells = w.rows * w.cols;
  need(cells > 0 && cells <= 1e6, 'The map size is not usable.');
  need(['terrain', 'canopy', 'inside'].every((k) => list(w[k]) && w[k].length === cells), 'The map grid has the wrong size.');
  need(list(w.terrain_names) && list(w.villages) && w.villages.every((v) => spot(v) && num(v.radius)), 'The village list is damaged.');
  need(list(w.fence_gaps) && w.fence_gaps.every(point) && list(w.cameras) && w.cameras.every(point)
    && point(w.base) && point(w.enclosure) && num(w.gap_radius), 'Map places are missing.');

  need(list(data.frames) && data.frames.length > 0 && inOrder(data.frames), 'There are no replay frames in time order.');
  const count = data.frames[0].drones?.length;
  need(count > 0 && data.frames.every((f) => list(f.drones) && f.drones.length === count
    && f.drones.every((d) => spot(d) && num(d.battery_min) && typeof d.id === 'string')
    && list(f.observations) && list(f.searches)), 'A replay frame is damaged.');

  const ai = data.ai?.frames;
  need(list(ai) && ai.length > 0 && inOrder(ai), 'The file has no AI results. Create it with "python -m ai.demo".');
  need(ai.every((f) => spot(f.estimate) && num(f.estimate.spread_m) && num(f.estimate.area90_km2)
    && num(f.village_risk) && list(f.assignments) && list(f.reasons) && f.map
    && (f.forecast == null || (spot(f.forecast) && num(f.forecast.move_chance)))), 'An AI frame is damaged.');
  decodeMap(ai[0].map);
  need(data.truth === undefined || (list(data.truth) && inOrder(data.truth) && data.truth.every(spot)), 'The truth track is damaged.');
  return data;
}

/** Parse the text of a file. Throws an Error with a friendly message. */
export function parseReplay(text) {
  let data;
  try {
    data = JSON.parse(text);
  } catch {
    throw new Error('This file is not readable JSON.');
  }
  return validateReplay(data);
}
