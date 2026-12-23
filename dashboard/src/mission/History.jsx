// What happened so far, newest first. Choosing an entry moves the replay there.
import { useState } from 'react';
import { CATEGORIES } from '../logic/events.js';
import { clock } from '../logic/replay.js';

export default function History({ events, t, startHour, onJump, onClose }) {
  const [kind, setKind] = useState('all');
  const shown = events.filter((e) => e.t <= t && (kind === 'all' || e.type === kind)).reverse().slice(0, 200);
  return (
    <aside className="drawer" aria-label="History">
      <div className="drawer-head"><h2>What happened so far</h2><button type="button" className="button" onClick={onClose}>Close</button></div>
      <label className="pick">Show
        <select value={kind} onChange={(e) => setKind(e.target.value)}>
          <option value="all">Everything</option>
          {CATEGORIES.map((c) => <option key={c.id} value={c.id}>{c.label}</option>)}
        </select>
      </label>
      {shown.length === 0 && <p className="note">Nothing yet. Press Play to start the search.</p>}
      <ol>
        {shown.map((e) => (
          <li key={e.id}><button type="button" onClick={() => onJump(e.t)}><time>{clock(startHour, e.t)}</time><span>{e.text}</span></button></li>
        ))}
      </ol>
    </aside>
  );
}
