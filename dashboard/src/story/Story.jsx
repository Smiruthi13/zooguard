// The first page: one map that stays in view while the text scrolls past it.
import { useEffect, useMemo, useRef, useState } from 'react';
import SwarmMap from '../map/SwarmMap.jsx';
import { useMoment } from '../hooks/useMoment.js';
import useMediaQuery from '../hooks/useMediaQuery.js';
import { buildStory } from '../logic/story.js';
import { coverMap } from '../logic/swarm.js';
import { clock } from '../logic/replay.js';
import { RESULTS } from '../results.js';

const STEP_SECONDS = 9; // each step plays its part of the search in this time

const JOBS = [
  ['Scout', 'Sweeps the likely area from higher up', 'Checks the ground ahead of it'],
  ['Tracker', 'Checks the most likely spot', 'Stays with it, from a safe height'],
  ['Watcher', 'Watches open spots, trails and water', 'Waits where it may come out'],
  ['Guardian', 'Patrols the village and road side', 'Covers the side where people live'],
  ['Reserve', 'Stays charged at base', 'Takes over when a battery runs low'],
];

export default function Story({ replay, prepared, reduced }) {
  const { world } = replay;
  const steps = useMemo(() => buildStory(replay), [replay]);
  const [active, setActive] = useState(-1); // -1 is the opening screen
  const [t, setT] = useState(0);
  const parts = useRef([]);
  const wide = useMediaQuery('(min-width: 900px)');

  // The step nearest the middle of the screen is the active one.
  useEffect(() => {
    const seen = new IntersectionObserver((entries) => {
      for (const e of entries) if (e.isIntersecting) setActive(Number(e.target.dataset.step));
    }, { rootMargin: wide ? '-50% 0px -50% 0px' : '-72% 0px -27% 0px' });
    parts.current.forEach((el) => el && seen.observe(el));
    return () => seen.disconnect();
  }, [steps, wide]);

  // Play that step's part of the search once, then hold on its last moment.
  const step = steps[active];
  useEffect(() => {
    if (!step) { setT(0); return undefined; }
    if (reduced || step.from === step.to) { setT(step.to); return undefined; }
    setT(step.from);
    let shown = 0;
    let last = performance.now();
    const timer = setInterval(() => {
      const now = performance.now();
      shown += Math.min(now - last, 300) / 1000;
      last = now;
      const part = Math.min(1, Math.max(0, (shown - 1) / STEP_SECONDS)); // one second for the camera first
      setT(step.from + (step.to - step.from) * part);
      if (part >= 1) clearInterval(timer);
    }, 60);
    return () => clearInterval(timer);
  }, [step, reduced]);

  const layers = step?.layers ?? { likely: false, searched: false, jobs: false };
  const { scene } = useMoment(replay, prepared, t, { layers, reduced, truth: step?.truth, searchedFrom: step?.searchedFrom });
  const camera = step?.camera ?? coverMap(world);
  const padding = wide ? { left: Math.min(520, window.innerWidth * 0.4), top: 30, right: 30, bottom: 30 } : { left: 10, top: 84, right: 10, bottom: 10 };
  const mark = (i) => (el) => { parts.current[i + 1] = el; };

  return (
    <div className="story">
      <header className="top">
        <span className="brand">ZooGuard</span>
        <span className="sim">Simulated data, not a real incident</span>
        <a className="button" href="#mission">Open the mission</a>
      </header>

      <div className="stage">
        <div className="stage-map">
          <SwarmMap world={world} scene={scene} camera={camera} padding={padding} interactive={false} reduced={reduced} />
          {step && <p className="stage-clock">{clock(replay.start_hour, t)}</p>}
        </div>
        <div className="steps">
          <section className="opening" data-step={-1} ref={mark(-1)}>
            <h1>The tiger is out, and the trees are hiding it</h1>
            <p>Heat cameras on drones lose sight of an animal under thick leaves. ZooGuard works out where it probably went, then sends five drones to look there together.</p>
            <div className="actions">
              <a className="button main" href="#mission">Open the mission</a>
              <button type="button" className="button" onClick={() => parts.current[1]?.scrollIntoView({ behavior: reduced ? 'auto' : 'smooth', block: 'center' })}>See how the swarm works</button>
            </div>
            <p className="note">Inspired by the December 2026 Vandalur escape. The reserve, the tiger and the drones on this page are all invented.</p>
          </section>
          {steps.map((s, i) => (
            <section key={s.id} className={`step${i === active ? ' on' : ''}`} data-step={i} ref={mark(i)}>
              <div className="step-text">
                <h2>{s.title}</h2>
                {s.text.map((p) => <p key={p}>{p}</p>)}
              </div>
            </section>
          ))}
        </div>
      </div>

      <div className="after">
        <section>
          <h2>Five jobs, shared out again every minute</h2>
          <p className="lead">ZooGuard tries every way of matching jobs to drones and keeps the best one. It weighs the chance of a sighting, the flying time and the battery left.</p>
          <div className="scroll">
            <table>
              <thead><tr><th scope="col">Job</th><th scope="col">While searching</th><th scope="col">Once the tiger is seen</th></tr></thead>
              <tbody>{JOBS.map(([job, a, b]) => <tr key={job}><th scope="row">{job}</th><td>{a}</td><td>{b}</td></tr>)}</tbody>
            </table>
          </div>
        </section>
        {RESULTS && (
          <section>
            <h2>{RESULTS.title}</h2>
            <p className="lead">{RESULTS.lead}</p>
            <div className="scroll">
              <table className="numbers">
                <thead><tr>{RESULTS.head.map((h) => <th scope="col" key={h}>{h}</th>)}</tr></thead>
                <tbody>{RESULTS.rows.map(([name, ...cells]) => <tr key={name}><th scope="row">{name}</th>{cells.map((c, i) => <td key={RESULTS.head[i + 1]}>{c}</td>)}</tr>)}</tbody>
              </table>
            </div>
            <p className="note">{RESULTS.note}</p>
          </section>
        )}
        <section className="closing">
          <h2>Watch the whole search</h2>
          <p className="lead">Follow the swarm from take-off, zoom in to the landing pads or a single tree, and see why each drone went where it did. This run was picked because it shows every step.</p>
          <a className="button main" href="#mission">Open the mission</a>
        </section>
      </div>
    </div>
  );
}
