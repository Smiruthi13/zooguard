// The full search. The map fills the screen; details open only when asked for.
import { useEffect, useMemo, useRef, useState } from 'react';
import SwarmMap from '../map/SwarmMap.jsx';
import DroneBar from './DroneBar.jsx';
import History from './History.jsx';
import Playback from './Playback.jsx';
import Status from './Status.jsx';
import useMediaQuery from '../hooks/useMediaQuery.js';
import usePlayback from '../hooks/usePlayback.js';
import { useMoment } from '../hooks/useMoment.js';
import { buildEvents } from '../logic/events.js';
import { actionView, baseView, onGround, wholeMap } from '../logic/swarm.js';

export default function Mission({ replay, prepared, reduced, name, onFile }) {
  const { world, frames } = replay;
  const start = frames[0].t;
  const end = frames[frames.length - 1].t;
  const player = usePlayback(start, end, start, !reduced);
  const { t } = player;
  const events = useMemo(() => buildEvents(replay), [replay]);
  const [layers, setLayers] = useState({ likely: true, searched: false, jobs: true, next: true });
  const [truth, setTruth] = useState(false);
  const [day, setDay] = useState(false);
  const [view, setView] = useState('action'); // action | base | tiger | all | free
  const [selected, setSelected] = useState(null);
  const [panel, setPanel] = useState(null); // null | 'history' | 'options'
  const wide = useMediaQuery('(min-width: 900px)');
  const zoom = useRef(null);

  const { scene, ai, drones, frame } = useMoment(replay, prepared, t, {
    layers, reduced, truth, selected, searchedFrom: t - 1800,
  });

  useEffect(() => {
    document.documentElement.dataset.look = day ? 'day' : 'dusk';
    return () => { delete document.documentElement.dataset.look; };
  }, [day]);
  useEffect(() => {
    const close = (e) => { if (e.key === 'Escape') { setPanel(null); setSelected(null); } };
    window.addEventListener('keydown', close);
    return () => window.removeEventListener('keydown', close);
  }, []);

  // Where to look. "free" means the person moved the map, so we leave it alone.
  const picked = selected && drones.find((d) => d.id === selected);
  const camera = useMemo(() => {
    if (view === 'free') return null;
    if (view === 'all') return wholeMap(world);
    if (view === 'base') return baseView(world);
    if (view === 'drone' && picked) {
      if (onGround(picked)) return { ...baseView(world), key: picked.id };
      return { id: 'drone', key: picked.id, bounds: [picked.x - 260, picked.y - 180, picked.x + 260, picked.y + 180] };
    }
    if (view === 'tiger' && ai) {
      const e = ai.estimate;
      const reach = Math.max(180, e.spread_m * 1.6);
      return { id: 'tiger', bounds: [e.x - reach, e.y - reach * 0.7, e.x + reach, e.y + reach * 0.7] };
    }
    return actionView(world, t, drones, ai);
  }, [view, world, ai, picked, drones, t]);

  const pick = (id) => { setSelected(id); if (id) setView('drone'); };
  const look = (v) => { setSelected(null); setView(v); };
  const options = [
    ['likely', 'Where the tiger probably is'],
    ['next', 'Where it may be in 15 minutes'],
    ['jobs', 'Lines to each drone’s job'],
    ['searched', 'Ground searched in the last 30 minutes'],
  ];
  const padding = wide ? { left: 370, top: 70, right: panel ? 380 : 80, bottom: 170 } : { left: 12, top: 250, right: 108, bottom: 180 };

  return (
    <div className="mission">
      <SwarmMap world={world} scene={scene} camera={camera} padding={padding} look={day ? 'day' : 'dusk'} reduced={reduced}
        controls={zoom} onUserMove={() => setView('free')} onSelect={pick} />

      <header className="top">
        <a className="brand" href="#story">ZooGuard</a>
        <span className="sim">Simulated data, not a real incident</span>
        <nav>
          <a className="button" href="#story">Story</a>
          <button type="button" className="button" aria-expanded={panel === 'history'} onClick={() => setPanel(panel === 'history' ? null : 'history')}>History</button>
          <button type="button" className="button" aria-expanded={panel === 'options'} onClick={() => setPanel(panel === 'options' ? null : 'options')}>Map options</button>
        </nav>
      </header>

      <Status world={world} ai={ai} t={t} />

      <div className="zoom">
        <div className="zoom-pair">
          <button type="button" aria-label="Zoom in" onClick={() => zoom.current.zoom(1)}>+</button>
          <button type="button" aria-label="Zoom out" onClick={() => zoom.current.zoom(-1)}>−</button>
        </div>
        {[['action', 'Follow'], ['tiger', 'Tiger'], ['base', 'Base'], ['all', 'Whole map']].map(([id, label]) => (
          <button key={id} type="button" aria-pressed={view === id} onClick={() => look(id)}>{label}</button>
        ))}
      </div>

      {panel === 'history' && <History events={events} t={t} startHour={replay.start_hour} onJump={player.seek} onClose={() => setPanel(null)} />}
      {panel === 'options' && (
        <aside className="drawer" aria-label="Map options">
          <div className="drawer-head"><h2>Map options</h2><button type="button" className="button" onClick={() => setPanel(null)}>Close</button></div>
          {options.map(([id, label]) => (
            <label key={id}><input type="checkbox" checked={layers[id]} onChange={() => setLayers({ ...layers, [id]: !layers[id] })} />{label}</label>
          ))}
          <label><input type="checkbox" checked={day} onChange={() => setDay(!day)} />Daylight colours</label>
          <label><input type="checkbox" checked={truth} onChange={() => setTruth(!truth)} />Show the real tiger</label>
          <p className="note">The real tiger is only for checking. ZooGuard never sees it while searching.</p>
          <h3>Open another run</h3>
          <p className="note">Now showing: {name}</p>
          <input type="file" accept=".json" aria-label="Open another run from a file" onChange={(e) => e.target.files[0] && onFile(e.target.files[0])} />
        </aside>
      )}

      <footer className="deck">
        <DroneBar drones={frame.drones} ai={ai} selected={selected} onPick={(id) => (id === selected ? look('action') : pick(id))} />
        <Playback player={player} start={start} end={end} startHour={replay.start_hour} shared={prepared.shared} />
      </footer>
    </div>
  );
}
