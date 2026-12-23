// Five drones in one row. Choosing one zooms to it and explains its job.
import { FULL_BATTERY_MIN } from '../config.js';
import { capital, statusText } from '../logic/sentences.js';
import { goingHome, onGround, roleOf } from '../logic/swarm.js';

function doing(d, job) {
  if (d.recalled) return 'Recalled';
  if (goingHome(d) || onGround(d)) return statusText(d.status);
  return job && job.role !== 'reserve' ? capital(job.role) : statusText(d.status);
}

export default function DroneBar({ drones, ai, selected, onPick }) {
  const open = drones.find((d) => d.id === selected);
  const job = open && roleOf(ai, open.id);
  const busy = open && !onGround(open) && !goingHome(open);
  return (
    <div className="drones">
      {open && (
        <p className="why" role="status">
          <strong>{open.id}, {doing(open, job)}.</strong>{' '}
          {busy && job ? job.text : onGround(open) ? `On its pad with ${Math.round(open.battery_min)} minutes of battery.` : `Flying back to its pad with ${Math.round(open.battery_min)} minutes of battery left.`}
          {!onGround(open) && ` Now ${Math.round(open.altitude)} m up.`}
        </p>
      )}
      <div className="chips">
        {drones.map((d) => {
          const minutes = Math.round(d.battery_min);
          return (
            <button key={d.id} type="button" className={`chip${onGround(d) ? ' down' : ''}`} aria-pressed={d.id === selected} onClick={() => onPick(d.id)}>
              <span className="chip-id">{d.id}</span>
              <span className="chip-role">{doing(d, roleOf(ai, d.id))}</span>
              <span className="chip-power" aria-label={`${minutes} minutes of battery`}>
                <span className={`bar${minutes <= 8 ? ' low' : ''}`}><i style={{ width: `${(100 * d.battery_min) / FULL_BATTERY_MIN}%` }} /></span>{minutes} min
              </span>
            </button>
          );
        })}
      </div>
    </div>
  );
}
