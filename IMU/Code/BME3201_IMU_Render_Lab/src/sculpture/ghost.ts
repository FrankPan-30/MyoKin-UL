import { segmentIds, type Orientations, type Status, type SegmentId } from '../pose/PoseSource.ts';

/** applyCalibration retains undefined keys: a spread would erase the retained pose. */
export function mergeRetained(pose: Orientations, retained: Orientations): Orientations {
  const result: Orientations = {};
  for (const id of segmentIds) {
    const q = pose[id] ?? retained[id];
    if (q) result[id] = q;
  }
  return result;
}

/** Display-only cache. Callers scope it to one reference, source, side and clock epoch. */
export function createGhostCache() {
  let saved: Orientations = {};
  let previous = -Infinity;
  return {
    frame(q: Orientations, status: Status, t: number) {
      if (t < previous) saved = {}; // replay seek backwards must never leak a future pose
      previous = t;
      for (const id of segmentIds) if (q[id] && status[id] === 'ok') saved[id] = [...q[id]];
      const stale = {} as Record<SegmentId, boolean>;
      stale.trunk = !q.trunk || status.trunk !== 'ok';
      stale.upperArm = stale.trunk || !q.upperArm || status.upperArm !== 'ok';
      stale.forearm = stale.upperArm || !q.forearm || status.forearm !== 'ok';
      return { pose: { ...saved }, stale };
    },
  };
}
