import { SPEEDS } from '../config.js';
import { clock } from '../logic/replay.js';

export default function Playback({ player, start, end, startHour, shared }) {
  const { t, seek, playing, toggle, speed, setSpeed, slow } = player;
  return (
    <div className="play">
      <button type="button" className="button main" onClick={toggle}>{playing ? 'Pause' : t >= end ? 'Play again' : 'Play'}</button>
      <button type="button" className="button" onClick={() => seek(start)}>Take-off</button>
      <div className="track">
        <input type="range" min={start} max={end} step={10} value={t} onChange={(e) => seek(Number(e.target.value))}
          aria-label="Time in the search" aria-valuetext={clock(startHour, t)} style={{ '--done': `${(100 * (t - start)) / (end - start)}%` }} />
        {shared.map((s) => (
          <button key={s.t} type="button" className="found" style={{ left: `calc(9px + (100% - 18px) * ${(s.t - start) / (end - start)})` }}
            title={`${s.by} found it at ${clock(startHour, s.t)}`} aria-label={`Go to ${clock(startHour, s.t)}, when ${s.by} found the tiger`} onClick={() => seek(Math.max(start, s.t - 20))} />
        ))}
      </div>
      <span className="time">{clock(startHour, t)}</span>
      <label className="speed"><span>{slow ? 'Slow for take-off' : 'Speed'}</span>
        <select value={speed} onChange={(e) => setSpeed(Number(e.target.value))}>{SPEEDS.map((s) => <option key={s} value={s}>{s}×</option>)}</select>
      </label>
    </div>
  );
}
