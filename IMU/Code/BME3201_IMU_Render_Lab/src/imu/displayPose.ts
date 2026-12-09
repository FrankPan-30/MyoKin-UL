import type { Orientations } from '../pose/PoseSource.ts';
import { applyCalibration, type Calibration } from '../pose/poseMath.ts';

// Sensor-to-world orientations are not anatomical segment orientations until a
// body reference supplies sensor-to-segment offsets. Keep raw acquisition intact.
export function liveDisplayPose(raw: Orientations, reference: Calibration | null): Orientations {
  return reference ? applyCalibration(raw, reference.offsets) : {};
}
