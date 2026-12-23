// Draws one moment of the search on the map canvas. No React and no map library
// here: `view` gives project(x, y) in metres to pixels, and `scale` in pixels per metre.
import { drawnAt, goingHome, onGround, padOffset, roleOf } from '../logic/swarm.js';
import { capital } from '../logic/sentences.js';

const TIGER = '#ff9a3d';
const FONT = '"Atkinson Hyperlegible Next Variable", system-ui, sans-serif';

const circle = (g, x, y, r) => { g.beginPath(); g.arc(x, y, r, 0, Math.PI * 2); };

// A number between 0 and 1 that looks random but never changes for the same n.
const scatter = (n) => { const v = Math.sin(n * 127.1 + 11.7) * 43758.5453; return v - Math.floor(v); };

function text(g, look, words, x, y, { size = 13, weight = 600, align = 'center', colour = look.ink, halo = true } = {}) {
  g.font = `${weight} ${size}px ${FONT}`;
  g.textAlign = align;
  g.textBaseline = 'middle';
  if (halo) {
    g.lineWidth = 4;
    g.lineJoin = 'round';
    g.strokeStyle = look.paper;
    g.strokeText(words, x, y);
  }
  g.fillStyle = colour;
  g.fillText(words, x, y);
}

// Single trees appear once you are close enough to see them.
function trees(g, look, world, view) {
  const cell = world.cell_m * view.scale;
  if (cell < 30) return;
  const from = view.unproject(0, 0);
  const to = view.unproject(view.width, view.height);
  const c0 = Math.max(0, Math.floor(from.x / world.cell_m));
  const c1 = Math.min(world.cols - 1, Math.floor(to.x / world.cell_m));
  const r0 = Math.max(0, Math.floor(from.y / world.cell_m));
  const r1 = Math.min(world.rows - 1, Math.floor(to.y / world.cell_m));
  g.globalAlpha = Math.min(1, (cell - 30) / 20);
  for (const [colour, lift] of [[look.tree, 0], [look.treeLight, 0.16]]) {
    g.fillStyle = colour;
    g.beginPath();
    for (let r = r0; r <= r1; r += 1) {
      for (let c = c0; c <= c1; c += 1) {
        const i = r * world.cols + c;
        const kind = world.terrain_names[world.terrain[i]];
        if (kind !== 'FOREST' && kind !== 'SCRUB') continue;
        const count = Math.round(world.canopy[i] * 7);
        for (let k = 0; k < count; k += 1) { // the "random" places are fixed for each cell
          const a = scatter(i * 7 + k);
          const b = scatter(i * 13 + k * 5 + 3);
          const east = (c + a) * world.cell_m - world.base[0];
          const south = (r + b) * world.cell_m - world.base[1];
          if (Math.abs(east) < 112 && south > -78 && south < 58) continue; // the base is cleared ground
          const size = (4 + ((i + k * 7) % 5)) * view.scale;
          const p = view.project((c + a) * world.cell_m, (r + b) * world.cell_m);
          const s = lift ? size * 0.55 : size;
          g.moveTo(p.x - size * lift + s, p.y - size * lift);
          g.arc(p.x - size * lift, p.y - size * lift, s, 0, Math.PI * 2);
        }
      }
    }
    g.fill();
  }
  g.globalAlpha = 1;
}

function places(g, look, world, view, small) {
  for (const v of world.villages) {
    const p = view.project(v.x, v.y);
    g.fillStyle = look.house;
    const size = Math.max(2.5, 11 * view.scale);
    for (let k = 0; k < 9; k += 1) { // a handful of houses
      const a = k * 2.4;
      const d = v.radius * 0.75 * Math.sqrt((k + 0.5) / 9) * view.scale;
      const q = { x: p.x + Math.cos(a) * d, y: p.y + Math.sin(a) * d };
      const b = view.project(...world.base);
      if (Math.abs(q.x - b.x) < 120 * view.scale && Math.abs(q.y - b.y) < 85 * view.scale) continue;
      g.fillRect(q.x - size / 2, q.y - size / 2, size, size * 0.8);
    }
    text(g, look, v.name, p.x, p.y + v.radius * view.scale + 11, { size: small ? 12 : 14 });
  }
  if (view.scale > 0.4) {
    for (const [x, y] of world.cameras) {
      const p = view.project(x, y);
      g.fillStyle = look.ink;
      g.fillRect(p.x - 4, p.y - 3, 8, 6);
      if (view.scale > 0.4) text(g, look, 'Camera trap', p.x, p.y + 14, { size: 12, weight: 400 });
    }
    for (const [x, y] of world.fence_gaps) {
      const p = view.project(x, y);
      text(g, look, 'Gap in the fence', p.x, p.y, { size: 13, weight: 400 });
    }
  }
}

function pads(g, look, world, view, drones) {
  const base = view.project(...world.base);
  const waiting = drones.filter(onGround);
  if (view.scale < 0.55) { // far away: one clear "home" mark
    circle(g, base.x, base.y, 15);
    g.fillStyle = `rgba(${look.lamp},0.28)`;
    g.fill();
    g.fillStyle = look.ink;
    g.strokeStyle = look.paper;
    g.lineWidth = 2;
    g.beginPath();
    g.rect(base.x - 7, base.y - 7, 14, 14);
    g.fill();
    g.stroke();
    text(g, look, waiting.length ? `Base, ${waiting.length} waiting` : 'Base', base.x + 20, base.y, { size: 14, weight: 700, align: 'left' });
    return;
  }
  const w = 95 * view.scale;
  const h = 44 * view.scale;
  g.beginPath();
  g.roundRect(base.x - w, base.y - h, w * 2, h * 2, 10 * view.scale);
  g.fillStyle = look.paper;
  g.globalAlpha = 0.9;
  g.fill();
  g.globalAlpha = 1;
  g.strokeStyle = `rgba(${look.line},0.75)`;
  g.lineWidth = 2;
  g.stroke();
  text(g, look, w < 120 ? 'Base' : 'Base: every flight starts and ends here', base.x, base.y + h + 16, { size: 15, weight: 700 });
  for (const d of drones) {
    const o = padOffset(d.id);
    const p = view.project(world.base[0] + o.x, world.base[1] + o.y);
    circle(g, p.x, p.y, 12 * view.scale);
    g.strokeStyle = `rgba(${look.line},0.8)`;
    g.lineWidth = 2;
    g.stroke();
    if (onGround(d)) continue;
    text(g, look, d.id, p.x, p.y, { size: 12, weight: 400, halo: false });
    if (d.status !== 'climbing' && d.status !== 'landing') continue;
    // A line from the pad up to the drone shows how high it has climbed.
    const q = drawnAt(world, d);
    const up = view.project(q.x, q.y);
    g.beginPath(); g.moveTo(p.x, p.y); g.lineTo(up.x, up.y);
    g.strokeStyle = `rgba(${look.lamp},1)`;
    g.lineWidth = 3;
    g.stroke();
  }
}

function searchlight(g, look, view, d, strong) {
  // What this drone's heat camera can see (radius = 1.5 x height, as in the simulator).
  const p = view.project(d.x, d.y);
  const r = d.altitude * 1.5 * view.scale;
  if (r < 2 || d.status === 'climbing' || d.status === 'landing') return; // not looking yet
  const light = g.createRadialGradient(p.x, p.y, 0, p.x, p.y, r);
  light.addColorStop(0, `rgba(${look.lamp},${strong ? 0.36 : 0.22})`);
  light.addColorStop(1, `rgba(${look.lamp},0.08)`);
  circle(g, p.x, p.y, r);
  g.fillStyle = light;
  g.fill();
  g.strokeStyle = `rgba(${look.lamp},0.7)`;
  g.lineWidth = 1;
  g.stroke();
}

/** Nudge number badges apart so they never hide each other. Returns screen points. */
export function spreadOut(points, gap) {
  const out = points.map((p) => ({ ...p }));
  for (let round = 0; round < 12; round += 1) {
    for (let i = 0; i < out.length; i += 1) {
      for (let j = i + 1; j < out.length; j += 1) {
        let dx = out[j].x - out[i].x;
        const dy = out[j].y - out[i].y;
        let d = Math.hypot(dx, dy);
        if (d >= gap) continue;
        if (d < 0.01) { dx = 1; d = 1; }
        const push = (gap - d) / 2 / d;
        out[i].x -= dx * push; out[i].y -= dy * push;
        out[j].x += dx * push; out[j].y += dy * push;
      }
    }
  }
  return out;
}

export function drawScene(g, view, scene) {
  const { world, look, terrain, glow, drones, ai, trails, layers, searches, reports, sharing, tiger, selected } = scene;
  const small = view.width < 600;
  g.clearRect(0, 0, view.width, view.height);
  const a = view.project(0, 0);
  const b = view.project(world.width, world.height);
  g.imageSmoothingEnabled = true;
  g.drawImage(terrain, a.x, a.y, b.x - a.x, b.y - a.y);
  trees(g, look, world, view);

  if (layers.searched) {
    g.fillStyle = `rgba(${look.lamp},0.035)`;
    for (const s of searches) {
      const p = view.project(s.x, s.y);
      circle(g, p.x, p.y, s.radius * view.scale);
      g.fill();
    }
  }
  if (layers.likely && glow) g.drawImage(glow, a.x, a.y, b.x - a.x, b.y - a.y);
  places(g, look, world, view, small);
  pads(g, look, world, view, drones);

  const flying = drones.filter((d) => !onGround(d));
  flying.forEach((d) => searchlight(g, look, view, d, d.id === selected));

  // Trails, then a dashed line from each drone to where its job is.
  trails.forEach((points, n) => {
    if (sharing || points.length < 2 || onGround(drones[n]) || drones[n].status === 'climbing') return;
    g.beginPath();
    points.concat(drawnAt(world, drones[n])).forEach((q) => { const p = view.project(q.x, q.y); g.lineTo(p.x, p.y); });
    g.strokeStyle = `rgba(${look.lamp},0.8)`;
    g.lineWidth = 2;
    g.stroke();
  });
  if (layers.jobs) {
    g.setLineDash([3, 6]);
    g.strokeStyle = `rgba(${look.line},0.75)`;
    g.lineWidth = 1.5;
    for (const d of flying) {
      if (!d.target) continue;
      const from = view.project(d.x, d.y);
      const to = view.project(...d.target);
      g.beginPath(); g.moveTo(from.x, from.y); g.lineTo(to.x, to.y); g.stroke();
    }
    g.setLineDash([]);
  }

  for (const o of reports) {
    const p = view.project(o.x, o.y);
    g.save();
    g.translate(p.x, p.y);
    g.rotate(Math.PI / 4);
    g.fillStyle = TIGER;
    g.strokeStyle = look.paper;
    g.lineWidth = 1.5;
    g.fillRect(-4, -4, 8, 8);
    g.strokeRect(-4, -4, 8, 8);
    g.restore();
  }
  if (layers.likely && ai) {
    const e = ai.estimate;
    const p = view.project(e.x, e.y);
    circle(g, p.x, p.y, Math.max(12, e.spread_m * view.scale));
    g.strokeStyle = TIGER;
    g.lineWidth = 2.5;
    g.setLineDash([10, 6]);
    g.stroke();
    g.setLineDash([]);
  }

  const arrow = layers.next && ai?.forecast ? nextPlace(g, look, view, ai) : null;

  if (tiger) {
    g.beginPath();
    tiger.path.concat(tiger).forEach((q) => { const p = view.project(q.x, q.y); g.lineTo(p.x, p.y); });
    g.strokeStyle = look.ink;
    g.lineWidth = 2;
    g.stroke();
    const p = view.project(tiger.x, tiger.y);
    circle(g, p.x, p.y, 7);
    g.fillStyle = look.ink;
    g.fill();
    text(g, look, 'Real tiger', p.x, p.y + 20, { size: 14, weight: 700 });
  }

  // Number badges.
  const R = small ? 11 : 13;
  const shown = drones.filter((d) => !onGround(d) || view.scale >= 0.55);
  const badges = spreadOut(shown.map((d) => { const q = drawnAt(world, d); return view.project(q.x, q.y); }), R * 2 + 3);
  if (sharing) news(g, look, view, world, sharing, shown, badges);
  shown.forEach((d, n) => {
    const p = badges[n];
    const role = roleOf(ai, d.id)?.role;
    const tracker = role === 'tracker' && !goingHome(d);
    circle(g, p.x, p.y, R + (d.id === selected ? 4 : 0));
    g.fillStyle = onGround(d) ? look.paper : look.ink;
    g.fill();
    g.strokeStyle = tracker || d.id === selected ? TIGER : onGround(d) ? look.ink : look.paper;
    g.lineWidth = tracker || d.id === selected ? 3.5 : 2;
    g.stroke();
    text(g, look, d.id, p.x, p.y + 0.5, { size: R - 0.5, weight: 700, halo: false, colour: onGround(d) ? look.ink : look.paper });
    let words = '';
    if (d.status === 'climbing' || d.status === 'landing') words = `${Math.round(d.altitude)} m up`;
    else if (goingHome(d)) words = 'Going home';
    else if (!onGround(d) && role && role !== 'reserve') words = capital(role);
    else if (onGround(d) && view.scale > 0.9) words = d.status === 'ready' ? 'Ready' : `Charging, ${Math.round(d.battery_min)} min`;
    // Leave a label out if another badge is where it would go.
    const free = !badges.some((q, m) => m !== n && q.x > p.x && q.x - p.x < 95 && Math.abs(q.y - p.y) < 16);
    const above = d.status === 'climbing' || d.status === 'landing' || onGround(d);
    if (words && above) text(g, look, words, p.x, p.y + (onGround(d) ? 1 : -1) * (R + 13), { size: 14 });
    else if (words && (free || d.id === selected)) text(g, look, words, p.x + R + 6, p.y, { size: small ? 12 : 14, align: 'left' });
  });
  if (arrow) {
    // Of four places around the arrow tip, use the one furthest from any badge and its name.
    const room = (s) => Math.min(...badges.map((q) => Math.hypot((s.x - q.x - 35) / 2.5, s.y - q.y)), Infinity);
    const spots = [[0, 20], [0, -20], [0, 44], [0, -44]].map(([x, y]) => ({ x: arrow.x + x, y: arrow.y + y }));
    const best = spots.reduce((a1, b1) => (room(b1) > room(a1) + 6 ? b1 : a1));
    text(g, look, 'Maybe here in 15 min', Math.max(80, Math.min(view.width - 80, best.x)), best.y, { size: 14, weight: 700 });
  }
  return shown.map((d, n) => ({ id: d.id, ...badges[n] })); // so a click can find a drone
}

/** The movement predictor's guess: an arrow to where the tiger may be in 15 minutes. */
function nextPlace(g, look, view, ai) {
  const from = view.project(ai.estimate.x, ai.estimate.y);
  const to = view.project(ai.forecast.x, ai.forecast.y);
  const far = Math.hypot(to.x - from.x, to.y - from.y);
  if (far < 45) return null; // too close to draw; the status box says it will stay near
  const ux = (to.x - from.x) / far;
  const uy = (to.y - from.y) / far;
  const line = (width, colour) => {
    g.beginPath();
    g.moveTo(from.x, from.y); g.lineTo(to.x, to.y);
    g.moveTo(to.x - ux * 14 - uy * 9, to.y - uy * 14 + ux * 9);
    g.lineTo(to.x, to.y);
    g.lineTo(to.x - ux * 14 + uy * 9, to.y - uy * 14 - ux * 9);
    g.lineWidth = width;
    g.strokeStyle = colour;
    g.stroke();
  };
  line(8, look.paper);
  line(4, TIGER);
  return to;
}

/** One sighting spreading: finder to base, then base to every other drone in the air. */
function news(g, look, view, world, sharing, shown, badges) {
  const base = view.project(...world.base);
  const finder = badges[shown.findIndex((d) => d.id === sharing.by)];
  const spot = view.project(sharing.x, sharing.y);
  const ring = (sharing.part * 3) % 1;
  circle(g, spot.x, spot.y, 10 + ring * 46);
  g.strokeStyle = TIGER;
  g.globalAlpha = 1 - ring;
  g.lineWidth = 3;
  g.stroke();
  g.globalAlpha = 1;
  const send = (from, to, part) => {
    if (part <= 0) return;
    g.globalAlpha = Math.min(1, (1 - sharing.part) * 5); // fade out at the end
    const p = Math.min(1, part);
    g.beginPath();
    g.moveTo(from.x, from.y);
    g.lineTo(from.x + (to.x - from.x) * p, from.y + (to.y - from.y) * p);
    g.strokeStyle = TIGER;
    g.lineWidth = 3;
    g.stroke();
    circle(g, from.x + (to.x - from.x) * p, from.y + (to.y - from.y) * p, 6);
    g.fillStyle = TIGER;
    g.fill();
    g.globalAlpha = 1;
  };
  if (finder) send(finder, base, sharing.part / 0.35);
  shown.forEach((d, n) => { if (d.id !== sharing.by && !onGround(d)) send(base, badges[n], (sharing.part - 0.4) / 0.35); });
}
