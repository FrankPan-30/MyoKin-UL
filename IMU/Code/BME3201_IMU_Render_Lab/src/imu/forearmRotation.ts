import type { Orientations, Quat, Side } from '../pose/PoseSource.ts';
import type { PoseCalibrationInput, PoseRecord } from '../pose/poseRecord.ts';
import { applyCalibration, conjugate, multiply, normalizeQuat, sideSign, type Calibration } from '../pose/poseMath.ts';
import { resolveReference } from './reference.ts';
import type { Acquisition } from './acquisition.ts';
import { createReplayClock } from '../sculpture/replayRetention.ts';
import type { TrialOrigin } from './trial.ts';

export const rotationStyle = { label: 'Forearm rotation', color: '#B23F70' };
export type RotationPoint = { t: number; rotation: number | null };

export function rotationReference(input: PoseCalibrationInput | undefined, calibration: Calibration | null, origin?: TrialOrigin): Quat | null {
  // resolveReference may synthesize a neutral from offsets for legacy angle support;
  // that must NOT silently create an axial-rotation zero.
  // CSV conversion supplies coordinate templates, not a measured body neutral.
  if (!input?.neutral || !calibration || origin === 'matlab-fixture' || origin === 'matlab-unverified') return null;
  const q = applyCalibration(input.neutral, calibration.offsets);
  return q.upperArm && q.forearm ? multiply(conjugate(q.upperArm), q.forearm) : null;
}

/** Engineering swing/twist estimate about reference forearm local -Z, (-180,180].
 * Common world rotation cancels. Pronation positive on both anatomical sides.
 * Degenerate 180° swing has no unique twist and returns null. */
export function forearmRotation(pose: Orientations, reference: Quat | null, side: Side): number | null {
  if (!pose.upperArm || !pose.forearm || !reference) return null;
  const relative = multiply(conjugate(pose.upperArm), pose.forearm);
  const delta = normalizeQuat(multiply(conjugate(reference), relative));
  if (!delta || Math.hypot(delta[0], delta[3]) < 1e-7) return null;
  const degrees = 2 * Math.atan2(-delta[3], delta[0]) * 180 / Math.PI * sideSign(side);
  const wrapped = ((degrees + 180) % 360 + 360) % 360 - 180;
  return Math.abs(wrapped + 180) < 1e-8 ? 180 : Math.abs(wrapped) < 1e-10 ? 0 : wrapped;
}

export function recordedRotations(record: PoseRecord, acquisition?: Acquisition, origin?: TrialOrigin): RotationPoint[] {
  const calibration = resolveReference(record.calibration, record.side);
  const reference = rotationReference(record.calibration, calibration, origin);
  const clock = createReplayClock(acquisition);
  return record.samples.map(({ t, q }) => ({ t, rotation: forearmRotation(
    calibration ? applyCalibration(q, calibration.offsets) : q, clock(t).referenceValid ? reference : null, record.side,
  ) }));
}

/** Testable trace construction: inspect every sample before display decimation.
 * A missing sample, time gap or wrap breaks the stroke; never fill an interval. */
export function rotationRuns(points: readonly RotationPoint[], gap = .21): RotationPoint[][] {
  const runs: RotationPoint[][] = [];
  let current: RotationPoint[] | undefined;
  let previous: RotationPoint | undefined;
  for (const point of points) {
    if (point.rotation === null) { current = undefined; previous = undefined; continue; }
    if (!previous || point.t <= previous.t || point.t - previous.t > gap ||
        Math.abs(point.rotation - previous.rotation!) > 180) current = undefined;
    if (!current) { current = []; runs.push(current); }
    current.push(point); previous = point;
  }
  return runs;
}
