// Turning numbers into plain sentences. Only say what the data supports.
import { VILLAGE_CALM_BELOW, VILLAGE_CAUTION_UP_TO, VILLAGE_WINDOW_MIN, WIDE_AREA_M } from '../config.js';
import { cellIndex, terrainNear } from './map.js';

export function distanceText(metres) {
  if (metres >= 975) return `${(metres / 1000).toFixed(1)} km`;
  const step = metres < 100 ? 10 : 50;
  return `${Math.max(10, Math.round(metres / step) * step)} m`;
}

export function percent(value) {
  if (value > 0 && value < 0.01) return 'under 1%';
  if (value > 0.99 && value <= 1) return 'over 99%';
  return `${Math.round(value * 100)}%`;
}

export function agoText(seconds) {
  if (seconds < 60) return 'less than a minute ago';
  const minutes = Math.floor(seconds / 60);
  if (minutes < 60) return `${minutes} min ago`;
  return `${Math.floor(minutes / 60)} h ${minutes % 60} min ago`;
}

/** Compass direction from one point to another (north is up, y grows downward). */
export function direction(from, to) {
  const names = ['east', 'north-east', 'north', 'north-west', 'west', 'south-west', 'south', 'south-east'];
  const angle = Math.atan2(from.y - to.y, to.x - from.x);
  return names[(Math.round(angle / (Math.PI / 4)) + 8) % 8];
}

/** Which third of the map a point is in, such as "in the north-east". */
export function mapPart(world, x, y) {
  const ns = y < world.height / 3 ? 'north' : y > (world.height * 2) / 3 ? 'south' : '';
  const ew = x < world.width / 3 ? 'west' : x > (world.width * 2) / 3 ? 'east' : '';
  const name = [ns, ew].filter(Boolean).join('-');
  return name ? `in the ${name} of the map` : 'near the middle of the map';
}

export function nearestVillage(world, x, y) {
  let best = null;
  for (const v of world.villages) {
    const distance = Math.hypot(v.x - x, v.y - y);
    if (!best || distance < best.distance) best = { ...v, distance };
  }
  return best;
}

/** A short description of the ground around a point. */
export function placeText(world, x, y) {
  const village = nearestVillage(world, x, y);
  if (village && village.distance <= village.radius + 200) return `near ${village.name} village`;
  if (world.fence_gaps.some(([gx, gy]) => Math.hypot(gx - x, gy - y) <= 200)) return 'near a gap in the fence';
  if (terrainNear(world, x, y, 'WATER', 150)) return 'near water';
  if (terrainNear(world, x, y, 'ROAD', 150)) return 'near a road';
  if (terrainNear(world, x, y, 'TRAIL', 100)) return 'near a trail';
  const ground = world.terrain_names[world.terrain[cellIndex(world, x, y)]];
  return { FOREST: 'in forest', SCRUB: 'in scrub', OPEN: 'on open ground' }[ground] ?? '';
}

/** The main answer: where is the tiger likely to be? */
/** What the movement predictor expects in 15 minutes, or null without a recent track. */
export function forecastText(forecast) {
  if (!forecast) return null;
  const moves = forecast.move_chance;
  if (moves >= 0.5) return `Likely to move on in the next 15 minutes (${percent(moves)}).`;
  return `Likely to stay close for the next 15 minutes (${percent(1 - moves)}).`;
}

export function whereSentence(world, estimate) {
  if (!estimate) return { title: 'Waiting for the first estimate', detail: 'The system reports once a minute.' };
  const { x, y, spread_m: spread, area90_km2: area } = estimate;
  const near = distanceText(spread);
  const outside = world.inside[cellIndex(world, x, y)] ? '' : ' The middle of the ring is outside the fence.';
  const part = mapPart(world, x, y);
  if (spread > WIDE_AREA_M) {
    return {
      title: 'It could be in a wide area',
      detail: `Even chance it is within ${near}, inside the orange ring. The search area is ${area.toFixed(1)} km².${outside}`,
    };
  }
  const place = spread <= 400 ? placeText(world, x, y) : '';
  return {
    title: `Tiger probably ${place || part}`,
    detail: `Even chance it is within ${near}, inside the orange ring.${outside}`,
  };
}

const KIND = {
  thermal: 'Drone heat camera',
  camera: 'Camera trap',
  pugmark: 'Paw prints found by a patrol',
  call: 'Roar heard by staff',
  public: 'Report from the public',
};
export const kindText = (kind) => KIND[kind] ?? 'Other report';

export function beliefText(belief) {
  const word = belief >= 0.9 ? 'Very likely genuine' : belief >= 0.7 ? 'Likely genuine'
    : belief >= 0.4 ? 'Not certain' : 'Doubtful';
  return `${word} (${percent(belief)})`;
}

export function lastSeen(estimate, t) {
  if (!estimate || estimate.last_seen_t === null) {
    return { when: 'Not yet seen', what: 'No sighting yet. The search starts at the escape point.', trust: null };
  }
  return {
    when: agoText(t - estimate.last_seen_t),
    what: kindText(estimate.last_seen_kind),
    trust: estimate.last_seen_belief === null ? null : beliefText(estimate.last_seen_belief),
  };
}

// The "situation" is decided from drone heat camera and camera trap sightings.
const SITUATION = {
  contact: { icon: '●', title: 'In contact', detail: 'A drone or camera trap saw it in the last 10 minutes.' },
  lost: { icon: '◐', title: 'Contact lost', detail: 'No drone or camera trap has seen it for over 10 minutes.' },
  searching: { icon: '○', title: 'Searching', detail: 'No drone or camera trap sighting in the last 30 minutes.' },
};
export const situationText = (situation) => SITUATION[situation] ?? SITUATION.searching;

export function villageLevel(risk) {
  const level = risk < VILLAGE_CALM_BELOW ? { id: 'calm', icon: '✓', word: 'Calm' }
    : risk <= VILLAGE_CAUTION_UP_TO ? { id: 'caution', icon: '!', word: 'Caution' }
      : { id: 'warning', icon: '▲', word: 'Warning' };
  return {
    ...level,
    detail: `${percent(risk)} chance it is near people (village, road or base) within ${VILLAGE_WINDOW_MIN} minutes.`,
  };
}

const STATUS = {
  ready: 'Ready at base', charging: 'Charging', climbing: 'Taking off',
  flying: 'Flying', returning: 'Returning', landing: 'Landing',
};
export const statusText = (status) => STATUS[status] ?? status;

export const capital = (word) => word.charAt(0).toUpperCase() + word.slice(1);
