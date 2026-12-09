import { segmentIds, type Quat, type SegmentQuats, type Side } from '../pose/PoseSource.ts';
import {
  calibrate, conjugate, dot, identity, meanQuat, multiply, neutralPose, normalizeQuat,
  scale, type Calibration, type Vec3,
} from '../pose/poseMath.ts';
import type { PoseCalibrationInput, PoseRow } from '../pose/poseRecord.ts';
import { clipped, cross, unit } from './fusion.ts';
import { correctReading, type Intrinsics } from './intrinsics.ts';
import type { ImuPacket, ImuReading } from './protocol.ts';
import { createWearCapture } from './wearAlignment.ts';

export const referenceModes = ['seated-L', 'seated-N', 'forward-reach', 'wear'] as const;
export type ReferenceMode = typeof referenceModes[number];
export const mountAxes = ['+X', '-X', '+Y', '-Y', '+Z', '-Z'] as const;
export type MountAxis = typeof mountAxes[number];
export type MountAxes = [MountAxis, MountAxis, MountAxis];
export const forwardOffsets: SegmentQuats = { trunk: identity, upperArm: neutralPose.forearm, forearm: neutralPose.forearm };
export const neutralQuats: SegmentQuats = { trunk: identity, upperArm: identity, forearm: neutralPose.forearm };
export const degrees = Math.PI / 180;

function fromBasis(x: Vec3, y: Vec3, z: Vec3): Quat {
  // Rows of the MATLAB sensor-to-world matrix. Choose the largest quaternion component.
  const diagonal = [1 + x[0] + y[1] + z[2], 1 + x[0] - y[1] - z[2],
    1 - x[0] + y[1] - z[2], 1 - x[0] - y[1] + z[2]];
  const major = diagonal.indexOf(Math.max(...diagonal));
  const values = [
    [diagonal[0], z[1] - y[2], x[2] - z[0], y[0] - x[1]],
    [z[1] - y[2], diagonal[1], x[1] + y[0], x[2] + z[0]],
    [x[2] - z[0], x[1] + y[0], diagonal[2], y[2] + z[1]],
    [y[0] - x[1], x[2] + z[0], y[2] + z[1], diagonal[3]],
  ];
  return normalizeQuat(values[major]) ?? identity;
}

export function alignForward(accel: Vec3, axis: MountAxis): Quat {
  const up = unit(accel);
  if (!up) throw new Error('Gravity direction unavailable');
  const forward: Vec3 = [0, 0, 0];
  forward['XYZ'.indexOf(axis[1])] = axis[0] === '+' ? 1 : -1;
  const lateral = cross(up, forward);
  if (Math.hypot(...lateral) < .9) throw new Error('Mounting forward axis is too close to vertical');
  const left = unit(lateral)!;
  return fromBasis(cross(left, up), left, up);
}

export function makeReference(neutral: SegmentQuats, side: Side, mode: ReferenceMode) {
  // The contract calculates heading and desk height from the calibrated reference.
  const seated = calibrate(neutral, side);
  const offsets = mode === 'forward-reach' ? forwardOffsets
    : mode === 'seated-N' ? {
      ...seated.offsets,
      forearm: multiply(conjugate(neutral.forearm), seated.heading),
    } : seated.offsets;
  const calibration = calibrate(neutral, side, offsets);
  return { input: { neutral, offsets } satisfies PoseCalibrationInput, calibration };
}

export function resolveReference(input: PoseCalibrationInput | undefined, side: Side): Calibration | null {
  if (!input) return null;
  return calibrate(input.neutral ?? {
    trunk: conjugate(input.offsets!.trunk),
    upperArm: conjugate(input.offsets!.upperArm),
    forearm: multiply(neutralPose.forearm, conjugate(input.offsets!.forearm)),
  }, side, input.offsets);
}

export function meanVector(values: readonly Vec3[]): Vec3 {
  const sums: Vec3 = [0, 0, 0];
  for (const vector of values) vector.forEach((value, i) => { sums[i] += value; });
  return scale(sums, 1 / values.length);
}

function maxSd(values: readonly Vec3[], mean = meanVector(values)) {
  const sum: Vec3 = [0, 0, 0];
  for (const vector of values) vector.forEach((value, axis) => { sum[axis] += (value - mean[axis]) ** 2; });
  return Math.sqrt(Math.max(...sum) / Math.max(1, values.length - 1));
}

type Progress = { message: string; remaining: number };
type CaptureResult =
  | { kind: 'gyro'; intrinsics: Intrinsics }
  | { kind: 'reference'; input: PoseCalibrationInput; calibration: Calibration; aligned?: SegmentQuats };

export function createCapture(kind: 'gyro' | 'reference', side: Side, mode: ReferenceMode, axes: MountAxes) {
  if (kind === 'reference' && mode === 'wear') return createWearCapture(side);
  const duration = kind === 'gyro' ? 5 : 3;
  let window: { row: PoseRow; raw: ImuReading[]; corrected: ImuReading[] }[] = [];
  let message = kind === 'gyro' ? 'Keep all three sensors still on the desk.' : 'Hold the selected reference posture.';
  let remaining = duration;
  function reset(reason: string) {
    window = [];
    remaining = duration;
    message = reason;
  }

  return {
    get progress(): Progress { return { message, remaining }; },
    reset,
    push(packet: ImuPacket, row: PoseRow, intrinsics: Intrinsics): CaptureResult | undefined {
      const raw = segmentIds.map((id) => packet.readings[id]);
      if (!raw.every((reading): reading is ImuReading => Boolean(reading && !clipped(reading))) ||
          (kind === 'reference' && segmentIds.some((id) => !row.q[id]))) {
        reset('Sensor data incomplete. Waiting for all three IMUs.');
        return;
      }
      if (window.length && row.t - window.at(-1)!.row.t > .05) reset('Sample gap detected. Hold still again.');
      const corrected = raw.map((reading, i) => correctReading(reading, intrinsics, i));
      if (corrected.some(({ accel, gyro }) => Math.abs(Math.hypot(...accel) - 1) >= .15 ||
          (kind === 'reference' && Math.hypot(...gyro) > 8))) {
        reset('Movement detected. Hold still again.');
        return;
      }
      window.push({ row, raw, corrected });
      remaining = Math.max(0, duration - (row.t - window[0].row.t));
      if (window.length >= 20 && (window.length % 10 === 0 || remaining <= 1e-8)) {
        for (let index = 0; index < 3; index++) {
          const captureGyro = window.map((entry) => entry.corrected[index].gyro);
          const average = meanVector(captureGyro);
          if (maxSd(captureGyro, average) > (index === 0 ? 3 : 2) ||
              maxSd(window.map((entry) => entry.corrected[index].accel)) > .04 ||
              (kind === 'reference' && Math.hypot(...average) > (index === 0 ? 3 : 2)) ||
              (kind === 'gyro' && Math.hypot(...average) > 15)) {
            reset('Motion exceeded the stationary limits. Countdown restarted.');
            return;
          }
        }
      }
      if (remaining > 1e-8) return;
      if (window.length < duration * 80) {
        reset('Too few samples for calibration. Check the data rate.');
        return;
      }

      if (kind === 'gyro') return { kind, intrinsics: {
        ...intrinsics,
        gyro_bias_dps: segmentIds.map((_, index) => meanVector(window.map((entry) => entry.raw[index].gyro))) as Intrinsics['gyro_bias_dps'],
        gyro_valid: [true, true, true],
        saved_at: new Date().toISOString(),
      } };

      let aligned: SegmentQuats | undefined;
      if (mode === 'forward-reach') {
        try {
          aligned = Object.fromEntries(segmentIds.map((id, index) => [
            id, alignForward(meanVector(window.map((entry) => entry.corrected[index].accel)), axes[index]),
          ])) as SegmentQuats;
        } catch (error) {
          reset((error as Error).message);
          return;
        }
      }
      const neutral = aligned ?? Object.fromEntries(segmentIds.map((id) => [
        id, meanQuat(window.map((entry) => entry.row.q[id]!))!,
      ])) as SegmentQuats;
      return { kind, aligned, ...makeReference(neutral, side, mode) };
    },
  };
}
