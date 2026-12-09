import { Matrix4, Quaternion, Vector3 } from 'three';
import type { Orientations, Quat, SegmentId, Side } from '../pose/PoseSource.ts';
import { add, identity, rotate, scale, sideSign, type Vec3 } from '../pose/poseMath.ts';

/** Authored visual landmarks in the unmodified v1.12 sculpture's native Y-up space.
 * These are illustration rig parameters, not measured subject dimensions/calibration. */
export const sculptureRig = {
  version: 'sculpture-rig/v1', scale: .18,
  origin: [0, 3.15, 0] as Vec3,
  shoulder: [-2.13, 5.405, .20] as Vec3,
  elbow: [-3.336, 2.343, .172] as Vec3,
  wrist: [-3.98, 1.31, 3.46] as Vec3,
  shoulderBlend: [-.35, .70], elbowBlend: [-.52, .52],
};
const v = (a: Vec3) => new Vector3(...a);
const direction = (a: Vec3, b: Vec3) => v(b).sub(v(a)).normalize();
const upperNative = direction(sculptureRig.shoulder, sculptureRig.elbow);
const foreNative = direction(sculptureRig.elbow, sculptureRig.wrist);
const elbowPlane = upperNative.clone().add(foreNative).normalize();
const smooth = (lo: number, hi: number, x: number) => {
  const t = Math.max(0, Math.min(1, (x - lo) / (hi - lo)));
  return t * t * (3 - 2 * t);
};

/** Proper native→domain permutation [z,x,y]; only the mesh is reflected for left. */
export function nativeToDomain(p: Vec3, side: Side): Vec3 {
  const [x, y, z] = p;
  return [z * sculptureRig.scale, -sideSign(side) * x * sculptureRig.scale,
    (y - sculptureRig.origin[1]) * sculptureRig.scale];
}

export function skinWeights(p: Vec3): [number, number, number] {
  const fromShoulder = v(p).sub(v(sculptureRig.shoulder));
  const arm = smooth(1.65, 2.55, -p[0]) * smooth(...sculptureRig.shoulderBlend as [number, number], fromShoulder.dot(upperNative));
  const fore = smooth(...sculptureRig.elbowBlend as [number, number], v(p).sub(v(sculptureRig.elbow)).dot(elbowPlane));
  return [1 - arm, arm * (1 - fore), arm * fore];
}

/** Segment frame at bind: distal = -Z; +X palm/anterior, +Y completes RH frame.
 * Use the elbow bending plane to set roll, not shortest-arc direction alone. */
function bindFrame(distal: Vector3, bendNormal: Vector3): Quat {
  const z = distal.clone().negate();
  const y = bendNormal.clone().normalize();
  const x = y.clone().cross(z).normalize();
  y.copy(z).cross(x).normalize();
  const q = new Quaternion().setFromRotationMatrix(new Matrix4().makeBasis(x, y, z));
  return [q.w, q.x, q.y, q.z];
}

export function rigDefinition(side: Side) {
  const shoulder = nativeToDomain(sculptureRig.shoulder, side);
  const elbow = nativeToDomain(sculptureRig.elbow, side);
  const wrist = nativeToDomain(sculptureRig.wrist, side);
  const u = direction(shoulder, elbow), f = direction(elbow, wrist);
  // Choose the bending-plane normal toward domain +Y on either mirrored mesh.
  const normal = u.clone().cross(f).normalize();
  if (normal.y < 0) normal.negate();
  return { shoulder, elbow, wrist,
    upperLength: v(elbow).distanceTo(v(shoulder)), foreLength: v(wrist).distanceTo(v(elbow)),
    bind: { trunk: identity, upperArm: bindFrame(u, normal), forearm: bindFrame(f, normal) },
  };
}

/** Full, already-calibrated segment orientations. No sensor offset is applied here. */
export function sculptureJoints(pose: Orientations, side: Side) {
  const rig = rigDefinition(side);
  const shoulder = rotate(pose.trunk ?? identity, rig.shoulder);
  const elbow = add(shoulder, scale(rotate(pose.upperArm ?? identity, [0, 0, -1]), rig.upperLength));
  const wrist = add(elbow, scale(rotate(pose.forearm ?? identity, [0, 0, -1]), rig.foreLength));
  return { shoulder, elbow, wrist, trunk: rotate(pose.trunk ?? identity, [0, 0, -.48]) };
}

export const boneIds: SegmentId[] = ['trunk', 'upperArm', 'forearm'];
