// Everything the map needs to show one moment of the replay.
import { useMemo } from 'react';
import { allObservations, allSearches, dronesAt, indexAt, positionAt } from '../logic/replay.js';
import { sharedSightings, sharingAt, trailsAt } from '../logic/swarm.js';

export function usePrepared(replay) {
  return useMemo(() => {
    const reports = allObservations(replay.frames);
    return { reports, searches: allSearches(replay.frames), shared: sharedSightings(reports, replay.ai.frames) };
  }, [replay]);
}

export function useMoment(replay, prepared, t, { layers, reduced, truth, searchedFrom = 0, selected }) {
  const { frames, world } = replay;
  const aiFrames = replay.ai.frames;
  const ai = aiFrames[indexAt(aiFrames, t)] ?? null; // never a later one
  const drones = dronesAt(frames, t, !reduced);
  const i = Math.max(0, indexAt(frames, t));
  const { reports, searches, shared } = prepared;
  const scene = {
    t, drones, ai, layers, selected,
    trails: trailsAt(world, frames, t),
    reports: reports.slice(indexAt(reports.map((o) => ({ t: o.t_reported })), t - 600) + 1, indexAt(reports.map((o) => ({ t: o.t_reported })), t) + 1),
    searches: layers.searched ? searches.slice(indexAt(searches, searchedFrom) + 1, indexAt(searches, t) + 1) : [],
    sharing: reduced ? null : sharingAt(shared, t),
    tiger: truth ? {
      ...positionAt(replay.truth, i, t, !reduced),
      path: replay.truth.slice(Math.max(0, i - 180), i + 1).filter((_, n) => n % 3 === 0),
    } : null,
  };
  return { scene, ai, drones, frame: frames[i] };
}
