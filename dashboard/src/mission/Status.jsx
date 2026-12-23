// One card with the three answers: where, when last seen, and are people at risk.
import { forecastText, lastSeen, situationText, villageLevel, whereSentence } from '../logic/sentences.js';

export default function Status({ world, ai, t }) {
  const where = whereSentence(world, ai?.estimate);
  const seen = lastSeen(ai?.estimate, t);
  const village = ai && villageLevel(ai.village_risk);
  return (
    <section className="status" aria-label="Situation">
      <p className="situation">{ai ? situationText(ai.situation).title : 'Taking off'}</p>
      <h1>{where.title}</h1>
      <p className="detail">{where.detail}</p>
      <p>{seen.trust ? `Last sign ${seen.when}. ${seen.what}, ${seen.trust.charAt(0).toLowerCase()}${seen.trust.slice(1)}.` : seen.what}</p>
      {forecastText(ai?.forecast) && <p>{forecastText(ai.forecast)}</p>}
      {village && village.id !== 'calm' && <p className={`village ${village.id}`}>{village.icon} {village.word}: {village.detail}</p>}
    </section>
  );
}
