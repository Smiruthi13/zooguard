// How the swarm looks on the map: landing pads, trails and shared sightings.
import { indexAt } from './replay.js';

const PAD_GAP_M = 34;

/** Each drone has its own numbered pad. The simulator starts them all at one
 *  point; the pads only spread them out so you can tell them apart. */
export function padOffset(id) {
  const n = Number(id.slice(1)) - 1;
  return { x: (n - 2) * PAD_GAP_M, y: n % 2 ? 14 : -14 };
}

export const onGround = (d) => d.status === 'ready' || d.status === 'charging';
export const goingHome = (d) => d.status === 'returning' || d.status === 'landing';

const LIFT = 0.42; // near base, a drone is drawn above its pad by this share of its height

/** Where to draw a drone: rising from its pad at base, sliding to its true position within 250 m. */
export function drawnAt(world, d) {
  const away = Math.hypot(d.x - world.base[0], d.y - world.base[1]);
  const share = Math.max(0, 1 - away / 250);
  const pad = padOffset(d.id);
  return { x: d.x + pad.x * share, y: d.y + (pad.y - (d.altitude ?? 0) * LIFT) * share };
}

/** The last few minutes of each drone's flight, as lists of points. */
export function trailsAt(world, frames, t, seconds = 180) {
  const to = indexAt(frames, t);
  const from = Math.max(0, indexAt(frames, t - seconds));
  const step = Math.max(1, Math.floor((to - from) / 24));
  return (frames[0]?.drones ?? []).map((_, n) => {
    const points = [];
    for (let i = from; i <= to; i += step) {
      const d = frames[i].drones[n];
      if (onGround(d)) points.length = 0; // a new flight starts a new trail
      else points.push(drawnAt(world, d));
    }
    return points;
  });
}

/** Moments worth showing as "news shared with everyone": a drone sighting after
 *  at least four quiet minutes that the AI then believed. */
export function sharedSightings(observations, aiFrames) {
  const out = [];
  let last = -Infinity;
  for (const o of observations) {
    if (o.kind !== 'thermal') continue;
    const ai = aiFrames[Math.min(aiFrames.length - 1, indexAt(aiFrames, o.t_reported) + 1)];
    const believed = ai && ai.situation === 'contact' && Math.abs(ai.estimate.x - o.x) + Math.abs(ai.estimate.y - o.y) < 600;
    if (!believed) continue;
    if (o.t_reported - last > 240) out.push({ t: o.t_reported, by: o.source, x: o.x, y: o.y });
    last = o.t_reported;
  }
  return out;
}

export const SHARE_S = 100; // how long (replay seconds) one shared sighting is shown

export function sharingAt(shared, t) {
  const i = indexAt(shared, t);
  return i >= 0 && t - shared[i].t <= SHARE_S ? { ...shared[i], part: (t - shared[i].t) / SHARE_S } : null;
}

export const roleOf = (ai, id) => ai?.assignments.find((a) => a.drone_id === id) ?? null;

/** Where the camera should look when it follows the action. */
export function actionView(world, t, drones, ai) {
  const [bx, by] = world.base;
  if (t < 75) return { id: 'base', bounds: [bx - 125, by - 95, bx + 125, by + 75] };
  if (ai?.situation === 'contact') {
    const e = ai.estimate;
    const reach = Math.max(420, e.spread_m * 2.5);
    const next = ai.forecast ?? e; // keep the forecast arrow and its label in view too
    return { id: 'contact', bounds: [
      Math.min(e.x - reach, next.x - 200), Math.min(e.y - reach * 0.7, next.y - 90),
      Math.max(e.x + reach, next.x + 200), Math.max(e.y + reach * 0.7, next.y + 90)] };
  }
  const points = drones.filter((d) => !onGround(d)).map((d) => [d.x, d.y]);
  if (ai) points.push([ai.estimate.x, ai.estimate.y]);
  if (points.length < 2) return wholeMap(world);
  const xs = points.map((p) => p[0]);
  const ys = points.map((p) => p[1]);
  return { id: 'search', bounds: [Math.min(...xs) - 350, Math.min(...ys) - 350, Math.max(...xs) + 350, Math.max(...ys) + 350] };
}

/** Fills the screen with the map, keeping its top edge (and so the base or road) in view. */
export const coverMap = (world) => ({ id: 'cover', cover: true, bounds: [0, 0, world.width, world.height] });
export const wholeMap = (world) => ({ id: 'all', bounds: [0, 0, world.width, world.height] });
export const baseView = (world) => ({ id: 'base', bounds: [world.base[0] - 125, world.base[1] - 95, world.base[0] + 125, world.base[1] + 75] });
