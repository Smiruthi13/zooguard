// The History timeline: reports, AI reasons, situation changes and drone actions.
import { allObservations, indexAt } from './replay.js';
import { capital, kindText, percent, situationText } from './sentences.js';

export const CATEGORIES = [
  { id: 'report', label: 'Reports', icon: '◆' },
  { id: 'reason', label: 'AI reasons', icon: '✎' },
  { id: 'situation', label: 'Situation changes', icon: '●' },
  { id: 'action', label: 'Drone actions', icon: '➤' },
];

const AIR = ['climbing', 'flying'];
const HOME = ['returning', 'landing'];
const GROUND = ['ready', 'charging'];

function droneActions(frames, aiFrames) {
  const out = [];
  const roleNow = (t, id) => aiFrames[indexAt(aiFrames, t)]?.assignments.find((a) => a.drone_id === id)?.role;
  for (let i = 1; i < frames.length; i += 1) {
    const { t } = frames[i];
    frames[i].drones.forEach((drone, n) => {
      const was = frames[i - 1].drones[n].status;
      const is = drone.status;
      let text = null;
      if (GROUND.includes(was) && !GROUND.includes(is)) text = `${drone.id} launched from base`;
      else if (AIR.includes(was) && HOME.includes(is)) {
        const role = roleNow(t, drone.id);
        text = `${drone.id} started flying home${role && role !== 'reserve' ? ` (was ${capital(role)})` : ''}`;
      } else if (!GROUND.includes(was) && GROUND.includes(is)) text = `${drone.id} landed at base`;
      if (text) out.push({ t, type: 'action', text });
    });
  }
  for (let i = 1; i < aiFrames.length; i += 1) {
    for (const a of aiFrames[i].assignments) {
      const before = aiFrames[i - 1].assignments.find((b) => b.drone_id === a.drone_id);
      if (!before || before.role === a.role || a.role === 'reserve') continue;
      const from = before.role === 'reserve' ? '' : ` from ${capital(before.role)}`;
      out.push({ t: aiFrames[i].t, type: 'action', text: `${a.drone_id} changed job${from} to ${capital(a.role)}` });
    }
  }
  return out;
}

/** All events of a replay, oldest first. */
export function buildEvents(replay) {
  const aiFrames = replay.ai.frames;
  const reports = allObservations(replay.frames).map((o) => {
    const early = Math.round((o.t_reported - o.t_seen) / 60);
    const who = /^D\d/.test(o.source) ? ` by ${o.source}` : '';
    return {
      t: o.t_reported,
      type: 'report',
      text: `${kindText(o.kind)}${who}. Stated confidence ${percent(o.confidence)}${early >= 1 ? `, seen ${early} min earlier` : ''}.`,
    };
  });
  const reasons = aiFrames.flatMap((f) => f.reasons.map((r) => ({ t: r.t, type: 'reason', text: r.text })));
  const changes = aiFrames
    .filter((f, i) => i === 0 || f.situation !== aiFrames[i - 1].situation)
    .map((f) => {
      const s = situationText(f.situation);
      return { t: f.t, type: 'situation', text: `${s.title}. ${s.detail}` };
    });
  return [...reports, ...reasons, ...changes, ...droneActions(replay.frames, aiFrames)]
    .sort((a, b) => a.t - b.t)
    .map((e, id) => ({ ...e, id }));
}
