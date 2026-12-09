import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { Vector3, Quaternion } from 'three';
import { buildSculpture, decodeSculpture } from '../src/sculpture/mesh.ts';
import { rigDefinition, nativeToDomain, sculptureJoints, skinWeights } from '../src/sculpture/rig.ts';
import { createGhostCache, mergeRetained } from '../src/sculpture/ghost.ts';
import { forearmRotation, recordedRotations, rotationReference, rotationRuns } from '../src/imu/forearmRotation.ts';
import { axisAngle, identity, multiply, neutralPose, toThreeQuaternion, toThreeVector } from '../src/pose/poseMath.ts';
import { makeReference, resolveReference } from '../src/imu/reference.ts';
import { jointAngles } from '../src/pose/jointAngles.ts';
import type { SegmentQuats, Side } from '../src/pose/PoseSource.ts';
import { createReplayRetention } from '../src/sculpture/replayRetention.ts';
import type { Acquisition } from '../src/imu/acquisition.ts';
import { Workstation } from '../src/imu/workstation.ts';
import { syntheticPacket, type TransportSink } from '../src/imu/transport.ts';
import { defaultIntrinsics } from '../src/imu/intrinsics.ts';

const bytes = readFileSync(new URL('../src/assets/upper-body-sculpture.bin', import.meta.url));
const binary = bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength);
const down: SegmentQuats = { trunk: identity, upperArm: identity, forearm: identity };
const ok = { trunk: 'ok', upperArm: 'ok', forearm: 'ok' } as const;
const fresh = { trunk: false, upperArm: false, forearm: false };
const close = (a: number, b: number, epsilon = 1e-5) => assert.ok(Math.abs(a - b) < epsilon, `${a} ≠ ${b}`);

test('original sculpture binary validates, skin weights sum to one and bind pose preserves every vertex on both sides', () => {
  const data = decodeSculpture(binary);
  assert.equal(data.count, 15479); assert.equal(data.indices.length, 90150);
  assert.throws(() => decodeSculpture(binary.slice(0, 100)));
  for (const side of ['left', 'right'] as Side[]) {
    const model = buildSculpture(binary, side, false);
    const positions = model.geometry.getAttribute('position');
    let maxError = 0;
    for (let i = 0; i < data.count; i++) {
      const point = Array.from(data.positions.slice(i * 3, i * 3 + 3)) as [number, number, number];
      const weights = skinWeights(point);
      close(weights.reduce((a, b) => a + b), 1, 1e-12);
      assert.ok(weights.every((w) => w >= 0 && w <= 1));
      const original = new Vector3().fromBufferAttribute(positions, i);
      maxError = Math.max(maxError, model.mesh.applyBoneTransform(i, original.clone()).distanceTo(original));
    }
    assert.ok(maxError < 1e-6, `bind error ${maxError}`);
    model.dispose();
  }
});

test('full absolute segment rotation reaches each bone once; anchors follow sculpture lengths and common trunk rotation', () => {
  for (const side of ['left', 'right'] as Side[]) {
    const model = buildSculpture(binary, side, false), rig = rigDefinition(side);
    const global = axisAngle([0, 0, 1], .7);
    const upper = axisAngle([0, 1, 0], -.6), fore = axisAngle([0, 1, 0], -1.4);
    const pose = { trunk: global, upperArm: multiply(global, upper), forearm: multiply(global, fore) };
    model.update(pose, fresh);
    const joints = sculptureJoints(pose, side);
    close(model.bones[1].getWorldPosition(new Vector3()).distanceTo(new Vector3(...toThreeVector(joints.shoulder))), 0);
    close(model.bones[2].getWorldPosition(new Vector3()).distanceTo(new Vector3(...toThreeVector(joints.elbow))), 0);
    for (const [i, q] of [pose.trunk, pose.upperArm, pose.forearm].entries()) {
      close(Math.abs(model.bones[i].getWorldQuaternion(new Quaternion()).dot(new Quaternion(...toThreeQuaternion(q)))), 1);
    }
    close(new Vector3(...joints.elbow).distanceTo(new Vector3(...joints.shoulder)), rig.upperLength);
    close(new Vector3(...joints.wrist).distanceTo(new Vector3(...joints.elbow)), rig.foreLength);
    model.dispose();
  }
});

test('forearm axial rotation moves hand surface without moving wrist/elbow or altering the original joint angles', () => {
  const model = buildSculpture(binary, 'right', false);
  const pose = { ...down, forearm: neutralPose.forearm };
  model.update(pose, fresh);
  const positions = model.geometry.getAttribute('position');
  // A finger/hand vertex distal to authored wrist.
  const data = decodeSculpture(binary);
  const index = Array.from({ length: data.count }, (_, i) => i).find((i) => data.positions[i * 3 + 2] > 4.8)!;
  const before = model.mesh.applyBoneTransform(index, new Vector3().fromBufferAttribute(positions, index));
  const rotated = { ...pose, forearm: multiply(pose.forearm, axisAngle([0, 0, -1], Math.PI / 2)) };
  model.update(rotated, fresh);
  const after = model.mesh.applyBoneTransform(index, new Vector3().fromBufferAttribute(positions, index));
  assert.ok(before.distanceTo(after) > .03);
  assert.deepEqual(jointAngles(pose, 'right'), jointAngles(rotated, 'right'));
  assert.deepEqual(sculptureJoints(pose, 'right'), sculptureJoints(rotated, 'right'));
  model.dispose();
});

test('rotation cancels common motion, respects reference and anatomical side, survives antipodal quaternions', () => {
  for (const side of ['left', 'right'] as Side[]) {
    const sign = side === 'left' ? 1 : -1;
    const baseline = neutralPose.forearm;
    for (const degrees of [-90, 0, 90, 180]) {
      const twist = axisAngle([0, 0, -1], degrees * sign * Math.PI / 180);
      const q = multiply(baseline, twist);
      const common = multiply(axisAngle([1, 0, 0], .5), axisAngle([0, 0, 1], 1.1));
      const pose = { upperArm: common, forearm: multiply(common, q) };
      close(forearmRotation(pose, baseline, side)!, degrees);
      close(forearmRotation({ ...pose, forearm: pose.forearm.map((v) => -v) as typeof q }, baseline, side)!, degrees);
    }
    close(forearmRotation({ ...down, forearm: axisAngle([0, 1, 0], -1.1) }, identity, side)!, 0);
  }
  assert.equal(forearmRotation({ ...down, forearm: axisAngle([1, 0, 0], Math.PI) }, identity, 'left'), null);
  assert.equal(forearmRotation({ upperArm: identity }, identity, 'left'), null);
  assert.equal(forearmRotation(down, null, 'left'), null);
});

test('old records require explicit neutral; native timestamps and missing rows stay intact; wrap and gap break curve', () => {
  const input = makeReference(down, 'left', 'seated-N').input;
  const resolved = resolveReference(input, 'left');
  assert.ok(rotationReference(input, resolved));
  assert.equal(rotationReference({ offsets: input.offsets }, resolved), null);
  assert.equal(rotationReference(input, resolved, 'matlab-unverified'), null);
  assert.equal(rotationReference(input, resolved, 'matlab-fixture'), null);
  const record = { trialId: 'synthetic', side: 'left' as const, calibration: input,
    samples: [{ t: 17.03, q: down }, { t: 17.04, q: { upperArm: identity } }, { t: 18.03, q: down }] };
  const points = recordedRotations(record);
  assert.deepEqual(points.map((p) => p.t), [17.03, 17.04, 18.03]);
  assert.deepEqual(points.map((p) => p.rotation), [0, null, 0]);
  assert.equal(rotationRuns(points).length, 2);
  assert.equal(rotationRuns([{ t: 0, rotation: 179 }, { t: .01, rotation: -179 }]).length, 2);
  assert.ok(recordedRotations({ ...record, calibration: { offsets: input.offsets } }).every((p) => p.rotation === null));
});

test('ghost poses never supply metrics, clear on backwards seek/new context and propagate dependent loss', () => {
  const cache = createGhostCache();
  cache.frame(down, ok, 5);
  const missing = cache.frame({ trunk: identity, forearm: identity }, { ...ok, upperArm: 'lost' }, 5.1);
  assert.deepEqual(missing.pose.upperArm, identity);
  assert.deepEqual(missing.stale, { trunk: false, upperArm: true, forearm: true });
  assert.equal(forearmRotation({ trunk: identity, forearm: identity }, identity, 'left'), null);
  assert.deepEqual(cache.frame({}, { trunk: 'lost', upperArm: 'lost', forearm: 'lost' }, 1).pose, {});
  assert.deepEqual(createGhostCache().frame({}, ok, 10).pose, {});
  const left = nativeToDomain([-3, 2, 4], 'left'), right = nativeToDomain([-3, 2, 4], 'right');
  close(left[0], right[0]); close(left[1], -right[1]); close(left[2], right[2]);
});

test('dragging directly into a replay gap retains its previous observations, never a visited future or another device clock', () => {
  const future = { ...down, forearm: neutralPose.forearm };
  const record = { trialId: 'synthetic-gap', side: 'left' as const, calibration: makeReference(down, 'left', 'seated-N').input,
    samples: [{ t: 0, q: down }, { t: 1, q: {} }, { t: 2, q: future }, { t: 3, q: {} }, { t: 4, q: down }] };
  const read = createReplayRetention(record);
  assert.deepEqual(read(3).q, future);
  assert.deepEqual(read(1).q, down);
  assert.deepEqual(mergeRetained({ trunk: identity, upperArm: undefined, forearm: undefined }, read(1).q), down);
  const acquisition = {
    origin: { event: 'first-recorded-imu', deviceUs: 1000, segment: 0 },
    imu: [{ t: 0, segment: 0 }, { t: 1, segment: 1 }, { t: 2, segment: 1 }, { t: 4, segment: 1 }],
  } as Acquisition;
  const scoped = createReplayRetention(record, acquisition);
  assert.deepEqual(scoped(1).q, {});
  assert.equal(scoped(1).referenceValid, false);
  assert.deepEqual(recordedRotations(record, acquisition).map((p) => p.rotation), [0, null, null, null, null]);
});

test('live rotation trace keeps device-native rows including missing observations and resets with reference/connection', async () => {
  const station = new Workstation();
  let sink: TransportSink;
  await station.connect({ async connect(value) { sink = value; value.state(true, 'synthetic'); }, async disconnect() {} });
  const feed = (seq: number, mask = 7) => sink.bytes(new TextEncoder().encode(
    syntheticPacket(seq, seq * 10000, [identity, identity, identity], [identity, identity, identity], defaultIntrinsics, mask)));
  feed(0); station.mode = 'seated-N'; station.beginCapture('reference');
  for (let i = 1; i <= 301; i++) feed(i);
  assert.ok(station.reference);
  for (let i = 302; i <= 311; i++) feed(i, i === 307 ? 5 : 7);
  const points = station.getRotationGraph();
  assert.equal(points.length, 11);
  assert.equal(points.find((p) => Math.abs(p.t - 3.07) < 1e-8)!.rotation, null);
  close(points.at(-1)!.t, 3.11);
  station.beginCapture('gyro'); station.capture = undefined;
  station.setIntrinsics(defaultIntrinsics);
  assert.equal(station.getRotationGraph().length, 0);
  await station.disconnect();
  assert.equal(station.getRotationGraph().length, 0);
});
