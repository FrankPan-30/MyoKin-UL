import { segmentIds, type Orientations, type Quat, type SegmentId } from '../pose/PoseSource.ts';
import type { PoseRecord } from '../pose/poseRecord.ts';
import type { Acquisition } from '../imu/acquisition.ts';

function before<T extends { t: number }>(rows: readonly T[], t: number): T | undefined {
  let lo = 0, hi = rows.length;
  while (lo < hi) { const mid = (lo + hi) >>> 1; if (rows[mid].t <= t + 1e-8) lo = mid + 1; else hi = mid; }
  return rows[lo - 1];
}

/** Optional acquisition clock metadata is authoritative. No arrival/index matching. */
export function createReplayClock(acquisition?: Acquisition) {
  const observations = acquisition?.imu ?? [];
  return (t: number) => {
    const observation = before(observations, t);
    const segment = observation?.segment ?? (acquisition ? 'unknown' : 'legacy-single-record');
    return { segment, referenceValid: !acquisition || segment === acquisition.origin.segment };
  };
}

/** Seek-independent, display-only previous observations. Never sent to angle calculation.
 * The same last actual sample is shown whether replaying forward or dragging into a gap. */
export function createReplayRetention(record: PoseRecord, acquisition?: Acquisition) {
  const clock = createReplayClock(acquisition);
  const tracks: Record<SegmentId, { t: number; q: Quat; segment: number | string }[]> =
    { trunk: [], upperArm: [], forearm: [] };
  for (const row of record.samples) {
    const { segment } = clock(row.t);
    for (const id of segmentIds) if (row.q[id]) tracks[id].push({ t: row.t, q: row.q[id], segment });
  }
  return (t: number) => {
    const scope = clock(t), q: Orientations = {};
    for (const id of segmentIds) {
      const point = before(tracks[id], t);
      if (point && point.segment === scope.segment) q[id] = point.q;
    }
    return { ...scope, q };
  };
}
