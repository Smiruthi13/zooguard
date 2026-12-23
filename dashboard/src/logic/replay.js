// Looking things up in a replay by time. Pure functions, no React.

/** Index of the last item whose time is <= t, or -1. Items must be in time order. */
export function indexAt(items, t) {
  let low = 0;
  let high = items.length - 1;
  let found = -1;
  while (low <= high) {
    const mid = (low + high) >> 1;
    if (items[mid].t <= t) { found = mid; low = mid + 1; } else high = mid - 1;
  }
  return found;
}

const mix = (a, b, part) => a + (b - a) * part;

/** Position between items[i] and the next one (or items[i] itself if not smooth). */
export function positionAt(items, i, t, smooth, pick = (item) => item) {
  const a = pick(items[i]);
  if (!smooth || i + 1 >= items.length) return { x: a.x, y: a.y };
  const part = Math.min(1, Math.max(0, (t - items[i].t) / (items[i + 1].t - items[i].t)));
  const b = pick(items[i + 1]);
  return { x: mix(a.x, b.x, part), y: mix(a.y, b.y, part) };
}

/** The drones at time t. Battery and status never come from a later frame. */
export function dronesAt(frames, t, smooth) {
  const i = Math.max(0, indexAt(frames, t));
  const next = frames[Math.min(i + 1, frames.length - 1)];
  const part = smooth && next.t > frames[i].t ? Math.min(1, Math.max(0, (t - frames[i].t) / (next.t - frames[i].t))) : 0;
  return frames[i].drones.map((drone, n) => ({
    ...drone,
    ...positionAt(frames, i, t, smooth, (frame) => frame.drones[n]),
    altitude: mix(drone.altitude, next.drones[n].altitude, part),
  }));
}

/** Every report, in the order the control room heard about them. */
export function allObservations(frames) {
  return frames.flatMap((f) => f.observations).sort((a, b) => a.t_reported - b.t_reported);
}

/** Every thermal look, in time order. */
export function allSearches(frames) {
  return frames.flatMap((f) => f.searches).sort((a, b) => a.t - b.t);
}

/** Clock time such as "17:05" for t seconds after the start hour. */
export function clock(startHour, t) {
  const minutes = Math.floor(startHour * 60 + t / 60) % 1440;
  const two = (n) => String(n).padStart(2, '0');
  return `${two(Math.floor(minutes / 60))}:${two(minutes % 60)}`;
}
