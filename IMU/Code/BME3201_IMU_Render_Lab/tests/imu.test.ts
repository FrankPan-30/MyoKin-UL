import test from 'node:test';
import assert from 'node:assert/strict';
import { segmentIds, type Quat, type SegmentQuats } from '../src/pose/PoseSource.ts';
import { createLivePose } from '../src/pose/livePose.ts';
import { jointAngles } from '../src/pose/jointAngles.ts';
import { applyCalibration, axisAngle, conjugate, identity, multiply, neutralPose, rotate, slerp, toThreeQuaternion, toThreeVector } from '../src/pose/poseMath.ts';
import { parsePoseRecord, type PoseRecord, type PoseRow } from '../src/pose/poseRecord.ts';
import { createFrameClock, createLineDecoder, parseSerialLine } from '../src/imu/protocol.ts';
import { defaultIntrinsics, parseIntrinsics } from '../src/imu/intrinsics.ts';
import { createFusion } from '../src/imu/fusion.ts';
import { alignForward, createCapture, degrees, forwardOffsets, makeReference, neutralQuats, referenceModes } from '../src/imu/reference.ts';
import { syntheticPacket } from '../src/imu/transport.ts';
import { convertPoseCsv, decodeTrial, encodeTrial, readVirtualCsv, type PhaseEvent } from '../src/imu/trial.ts';
import { assessImu, exportCommon9Csv, exportFrameCsv } from '../src/imu/imuAssessment.ts';
import { Workstation } from '../src/imu/workstation.ts';
import { liveDisplayPose } from '../src/imu/displayPose.ts';

const calibration = defaultIntrinsics;
const still: [Quat, Quat, Quat] = [identity, identity, identity];
const synthetic = (seq: number, mask = 7) => syntheticPacket(seq, seq * 10_000, still, still, calibration, mask);
const packet = (line: string) => {
  const value = parseSerialLine(line);
  assert.equal(value.kind, 'imu');
  if (value.kind !== 'imu') throw new Error('No IMU packet');
  return value.packet;
};
const close = (actual: number | null, expected: number, tolerance = 1e-6) => {
  assert.notEqual(actual, null);
  assert.ok(Math.abs(actual! - expected) < tolerance, actual + ' differs from ' + expected);
};

test('firmware I-line, independent mask, diagnostic counters and malformed input', () => {
  const value = packet(synthetic(0, 5));
  assert.deepEqual(Object.keys(value.readings), ['trunk', 'forearm']);
  assert.equal(value.mask, 5);
  assert.equal(parseSerialLine(synthetic(1, 0)).kind, 'imu');
  assert.equal(parseSerialLine(synthetic(0, 5).replace(',nan', ',0')).kind, 'invalid');
  assert.equal(parseSerialLine(synthetic(0).replace(/,[-.\d]+,/, ',inf,')).kind, 'invalid');
  for (const line of ['I,1,0,7', 'I,,0,7', 'I,1,4294967296,7', 'junk']) assert.equal(parseSerialLine(line).kind, 'invalid');
  assert.deepEqual(parseSerialLine('# IMU_STATS configured=101 read_failures=1,2,3 read_retries=4,5,6'), {
    kind: 'stats', stats: { configured: [true, false, true], failures: [1, 2, 3], retries: [4, 5, 6] },
  });
  assert.equal(parseSerialLine('E,arbitrary,payload').kind, 'invalid');
  assert.equal(parseSerialLine('# boot message').kind, 'comment');
  const lines: string[] = [];
  const encoder = new TextEncoder();
  let dropped = 0;
  const decoder = createLineDecoder((line) => lines.push(line), () => dropped++);
  decoder.push(encoder.encode('E,data\n' + synthetic(0).slice(0, 20)));
  decoder.push(encoder.encode(synthetic(0).slice(20) + 'x'.repeat(9000)));
  decoder.push(encoder.encode('rest\n# end\r\n'));
  assert.deepEqual(lines.map((line) => parseSerialLine(line).kind), ['invalid', 'imu', 'comment']);
  assert.equal(dropped, 1);
});

test('microsecond and sequence rollover, duplicate rejection, sequence loss and reboot', () => {
  const clock = createFrameClock();
  assert.deepEqual(clock.push({ seq: 0xfffffffe, startUs: 0xfffffff0 }, 0), { t: 0, skipped: 0, reset: false });
  const wrapped = clock.push({ seq: 0, startUs: 19984 }, 20)!;
  close(wrapped.t, .02);
  assert.equal(wrapped.skipped, 1);
  assert.equal(wrapped.reset, false);
  assert.equal(clock.push({ seq: 0, startUs: 19984 }, 24), null);
  close(clock.push({ seq: 31, startUs: 329984 }, 330)!.t, .33);
  assert.equal(clock.push({ seq: 0, startUs: 0 }, 1000)!.reset, true);
  close(clock.push({ seq: 1, startUs: 10000 }, 1010)!.t, 1.01);
});

test('loads the measured input and refuses corrupt intrinsics', () => {
  assert.equal(calibration.saved_at, '2026-11-30 23:06:11');
  assert.deepEqual(calibration.accel_valid, [true, true, true]);
  close(calibration.gyro_bias_dps[0][0], 4.083408);
  assert.throws(() => parseIntrinsics({ ...calibration, accel_scale: [[1, 1, 1], [1, 1, 1], [1, 0, 1]] }), /accel_scale/);
  assert.deepEqual(toThreeVector([1, 2, 3]), [1, 3, -2]);
  assert.deepEqual(toThreeQuaternion([0, 1, 2, 3]), [1, 3, -2, 0]);
});

for (const mode of referenceModes.filter(mode => mode !== 'wear')) {
  test(mode + ' known motions with measured intrinsics (synthetic bench input)', () => {
    const pitch = (angle: number) => axisAngle([0, 1, 0], angle * degrees);
    const initial = mode === 'seated-L' ? neutralQuats : { trunk: identity, upperArm: identity, forearm: identity };
    const offsets = makeReference(initial, 'right', mode).calibration.offsets;
    const rest = applyCalibration(initial, offsets) as SegmentQuats;
    const torsoLean = pitch(30);
    const abduct = axisAngle([1, 0, 0], -Math.PI / 2);
    const movements: [string, SegmentQuats, keyof ReturnType<typeof jointAngles>, number][] = [
      ['straight down', { trunk: identity, upperArm: identity, forearm: identity }, 'elbow', 0],
      ['forward', { trunk: identity, upperArm: pitch(-90), forearm: pitch(-90) }, 'flexion', 90],
      ['elbow bend', { trunk: identity, upperArm: identity, forearm: pitch(-90) }, 'elbow', 90],
      ['abduction', { trunk: identity, upperArm: abduct, forearm: abduct }, 'abduction', 90],
      ['trunk lean', { trunk: torsoLean, upperArm: torsoLean, forearm: torsoLean }, 'trunkForward', 30],
    ];
    for (const [label, target, key, expected] of movements) {
      const filter = createFusion();
      const capture = createCapture('reference', 'right', mode, ['+X', '+X', '+X']);
      let aligned: ReturnType<typeof makeReference>['calibration'] | undefined;
      let row: PoseRow | undefined;
      let last = segmentIds.map((id) => initial[id]) as [Quat, Quat, Quat];
      for (let i = 0; i <= 720; i++) {
        const progress = Math.max(0, Math.min(1, (i - 320) / 250));
        const sensor = segmentIds.map((id) => multiply(slerp(rest[id], target[id], progress), conjugate(offsets[id]))) as [Quat, Quat, Quat];
        const reading = packet(syntheticPacket(i, i * 10000, sensor, last, calibration));
        last = sensor;
        row = filter.push(reading, i / 100, calibration);
        if (!aligned) {
          const result = capture.push(reading, row, calibration);
          if (result?.kind === 'reference') {
            aligned = result.calibration;
            if (result.aligned) filter.align(result.aligned, row.t);
          }
        }
      }
      assert.ok(aligned, 'reference captured for ' + label);
      const angles = jointAngles(applyCalibration(row!.q, aligned.offsets), 'right', aligned.heading);
      close(angles[key], expected, 1);
    }
  });
}

test('forward-mount alignment follows MATLAB XY basis and rejects vertical mounting', () => {
  const q = alignForward([0, 1, 0], '+Z');
  rotate(q, [0, 0, 1]).forEach((value, i) => close(value, [1, 0, 0][i]));
  rotate(q, [0, 1, 0]).forEach((value, i) => close(value, [0, 0, 1][i]));
  assert.throws(() => alignForward([0, 0, 1], '-Z'), /too close to vertical/);
});

test('vertical chest mounting is hidden before body reference and tracks anatomical elbow motion afterward', () => {
  const mounted: SegmentQuats = {
    trunk: axisAngle([1, 0, 0], Math.PI / 2),
    upperArm: axisAngle([0, 1, 0], Math.PI / 3),
    forearm: axisAngle([0, 0, 1], Math.PI / 4),
  };
  const preserved = structuredClone(mounted);
  assert.deepEqual(liveDisplayPose(mounted, null), {});
  const reference = makeReference(mounted, 'left', 'seated-L').calibration;
  const rest = liveDisplayPose(mounted, reference);
  rotate(rest.trunk!, [0, 0, 1]).forEach((v, i) => close(v, [0, 0, 1][i]));
  close(jointAngles(rest, 'left', reference.heading).elbow, 90);
  const targets: SegmentQuats = { trunk: reference.heading, upperArm: reference.heading,
    forearm: multiply(reference.heading, axisAngle([0, 1, 0], -Math.PI / 3)) };
  const raw = Object.fromEntries(segmentIds.map(id => [id,
    multiply(targets[id], conjugate(reference.offsets[id])),
  ])) as SegmentQuats;
  close(jointAngles(liveDisplayPose(raw, reference), 'left', reference.heading).elbow, 60);
  assert.equal(liveDisplayPose({ trunk: raw.trunk, forearm: raw.forearm }, reference).upperArm, undefined);
  assert.deepEqual(liveDisplayPose(raw, null), {}); // Gyro zero / reconnect clears the body reference.
  assert.deepEqual(mounted, preserved); // Display never changes recorded sensor quaternions.
});

test('online gyro zero uses five continuous seconds and motion restarts capture', () => {
  const filter = createFusion();
  const capture = createCapture('gyro', 'right', 'seated-L', ['+X', '+X', '+X']);
  const unstable = packet(synthetic(0));
  unstable.readings.trunk!.accel[0] += 1;
  capture.push(unstable, { t: 0, q: {} }, calibration);
  assert.match(capture.progress.message, /Movement/);
  for (let i = 0; i <= 500; i++) {
    const value = packet(synthetic(i));
    const result = capture.push(value, filter.push(value, i / 100, calibration), calibration);
    if (i !== 500) assert.equal(result, undefined);
    else {
      assert.equal(result?.kind, 'gyro');
      if (result?.kind === 'gyro') close(result.intrinsics.gyro_bias_dps[0][0], calibration.gyro_bias_dps[0][0], .001);
    }
  }
});

test('single-sensor dropout longer than 500 ms leaves other segments live and recovers', () => {
  let time = 0;
  const live = createLivePose('right', segmentIds, () => time, {
    bufferSeconds: 2, maxSamples: 400, dropoutMs: 500, playbackDelaySec: 0,
  });
  const filter = createFusion();
  for (let i = 0; i < 70; i++) {
    time = 10 * i;
    live.push(filter.push(packet(synthetic(i, i > 0 && i < 60 ? 5 : 7)), time / 1000, calibration));
    const frame = live.source.getFrameAt(time / 1000);
    assert.equal(frame.status.trunk, 'ok');
    assert.equal(frame.status.forearm, 'ok');
    assert.equal(frame.status.upperArm, i >= 50 && i < 60 ? 'lost' : 'ok');
    assert.equal(Boolean(frame.q.upperArm), i < 50 || i >= 60);
  }
  const clippedPacket = packet(synthetic(70));
  clippedPacket.readings.upperArm!.gyro[0] = 490;
  assert.equal(filter.push(clippedPacket, .7, calibration).q.upperArm, undefined);
});

test('short segment gaps use the two actual surrounding observations for SLERP', () => {
  let ms = 0;
  const live = createLivePose('right', segmentIds, () => ms);
  const target = axisAngle([0, 1, 0], -Math.PI / 2);
  live.push({ t: 0, q: neutralQuats });
  ms = 100;
  live.push({ t: .1, q: { trunk: identity, forearm: identity } });
  ms = 200;
  live.push({ t: .2, q: { trunk: identity, upperArm: target, forearm: identity } });
  const observation = live.source.getFrameAt(.1);
  assert.equal(observation.status.upperArm, 'ok');
  close(jointAngles(observation.q, 'right').flexion, 45);
});

const csvHeader = 'time_s,q1_w,q1_x,q1_y,q1_z,q2_w,q2_x,q2_y,q2_z,q3_w,q3_x,q3_y,q3_z,body_valid,fixture_elbow_deg,phase';
const csvLine = '1,0,0,0,1,0,0,0,1,0,0,0';
test('MATLAB CSV validates reference flags, applies distal offsets and round-trips independent IDs', () => {
  const { record, metadata } = convertPoseCsv('\uFEFF' + csvHeader + '\r\n' +
    ['-0.02,' + csvLine + ',1,NaN,REST', '0,' + csvLine + ',0,NaN,REACH', '0.02,' + csvLine + ',1,NaN,REACH'].join('\r\n'),
  'custom-id', 'left');
  assert.equal(metadata.origin, 'matlab-body');
  assert.deepEqual(record.samples[1].q, {});
  for (const id of segmentIds) record.calibration?.offsets?.[id].forEach((value, index) => close(value, forwardOffsets[id][index]));
  close(jointAngles(applyCalibration(record.samples[0].q, forwardOffsets), 'left').flexion, 90);
  const raw = JSON.parse(encodeTrial(record, metadata, 'ST09-BA-paretic-01'));
  assert.equal(parsePoseRecord(raw, 'ST09-BA-paretic-01').samples.length, 3);
  assert.equal(decodeTrial(raw).metadata.events[1].phase, 'REACH');
  assert.throws(() => parsePoseRecord(raw, 'other'), /does not match/);
  assert.throws(() => decodeTrial({ ...raw, samples: [{ t: 0, q: { trunk: [.2, 0, 0, 0] } }] }), /Sample 1.*unit quaternion/);
  assert.throws(() => convertPoseCsv('time_s,q1_w\n0,1', 'bad', 'right'), /column missing/);
  const fixture = convertPoseCsv(csvHeader + '\n0,' + csvLine + ',0,0,REST', 'fixture', 'right');
  assert.equal(fixture.metadata.origin, 'matlab-fixture');
  assert.equal(readVirtualCsv(synthetic(0)).length, 1);
});

test('assessment uses actual trajectories and task_features.py column order and angle signs', () => {
  const ref = makeReference({ trunk: identity, upperArm: identity, forearm: identity }, 'right', 'seated-N').input;
  const samples = Array.from({ length: 101 }, (_, i): PoseRow => {
    const t = i / 100;
    const alpha = Math.PI / 3 * t;
    const trunk = axisAngle([0, 1, 0], alpha / 2);
    const upperArm = multiply(trunk, axisAngle([0, 1, 0], -alpha));
    const forearm = multiply(upperArm, axisAngle([0, 1, 0], -alpha));
    return { t, q: { trunk, upperArm, forearm } };
  });
  const record: PoseRecord = { trialId: 'known', side: 'right', samples, calibration: ref };
  const events: PhaseEvent[] = [{ t: 0, phase: 'LIFT_TRANSFER' }];
  const result = assessImu(record, events);
  close(result.elbowRom, 60);
  close(result.trunkForwardPeak, 30);
  close(result.trunkLateralPeak, 0);
  close(result.shoulderElbowIC, 1);
  close(result.abductionPeak, 0);
  assert.equal(result.abductionAlert, false);
  assert.ok(result.holdSd! > 8 && result.transportVariation! > 10);
  assert.equal(result.durations.LIFT_TRANSFER, 1);
  assert.ok(result.score! >= 0 && result.score! <= 100);
  const rows = exportCommon9Csv(record).trim().split('\r\n');
  assert.equal(rows.length, 52);
  const last = rows.at(-1)!.split(',').map(Number);
  assert.equal(last.length, 9);
  close(last[0], 0);
  close(last[1], Math.sqrt(3) / 2);
  close(last[2], -.5);
  close(last[6], Math.PI / 3);
  close(last[7], -30);
  close(last[8], 0);
  assert.ok(exportFrameCsv(record, events).startsWith('\uFEFFtime_s,phase,q1_w'));
});

test('serial bytes, reference capture, 100 Hz recording and event markers integrate', async () => {
  const station = new Workstation();
  let sink: import('../src/imu/transport.ts').TransportSink | undefined;
  await station.connect({
    async connect(value) { sink = value; value.state(true, 'test stream'); },
    async disconnect() {},
  });
  const feed = (seq: number, mask = 7) => sink!.bytes(new TextEncoder().encode(synthetic(seq, mask)));
  feed(0);
  station.mode = 'seated-N';
  station.beginCapture('reference');
  for (let seq = 1; seq <= 301; seq++) feed(seq);
  assert.ok(station.reference);
  station.startRecording();
  for (let seq = 302; seq <= 401; seq++) {
    feed(seq, seq === 330 ? 5 : 7);
    if (seq === 332) station.mark('LIFT_TRANSFER');
    if (seq === 350) station.mark('MARK');
  }
  const trial = station.makeTrial('qa', 'synthetic');
  assert.equal(trial.record.samples.length, 100);
  assert.equal(trial.record.samples[28].q.upperArm, undefined);
  close(trial.record.samples.at(-1)!.t, .99);
  assert.deepEqual(trial.events.map((event) => event.phase), ['REST', 'LIFT_TRANSFER', 'MARK']);
  await station.disconnect();
});

test('explicit IMU maintenance cancels calibration, closes the old recording and starts a separate native clock segment', async () => {
  const station=new Workstation();let sink!:import('../src/imu/transport.ts').TransportSink;
  await station.connect({async connect(s){sink=s;s.state(true,'synthetic maintenance check');},async disconnect(){}});
  const line=(s:string)=>sink.bytes(new TextEncoder().encode(s+'\n'));
  const feed=(seq:number)=>line(synthetic(seq));
  feed(0);station.mode='seated-N';station.beginCapture('reference');
  for(let seq=1;seq<=301;seq++)feed(seq);
  station.startRecording();feed(302);feed(303);
  line('E,0,0,3030000,3034000,T,1,5,1,2,3,4,5');
  const before=structuredClone(station.recording);
  line('# IMU_MAINTENANCE BEGIN epoch=1 start_us=3040000 bus0_hz=50000 bus1_hz=100000 BENCH_ONLY');
  assert.equal(station.reference,undefined);assert.equal(station.hasData,false);
  assert.match(station.recording!.interrupted!,/maintenance/i);
  feed(304);line('E,1,5,3040000,3044000,T,1,5,6,7,8,9,10');
  assert.deepEqual(station.recording!.imu,before!.imu);
  assert.deepEqual(station.recording!.emg,before!.emg);
  line('# IMU_MAINTENANCE END epoch=1 start_us=3700000 bus0_hz=50000 bus1_hz=100000 configured=111 BENCH_ONLY');
  feed(370);
  assert.equal(station.reference,undefined);assert.match(station.message,/IMUs reinitialized/);
  const oldTrial=station.makeTrial('qa','synthetic maintenance interruption');
  assert.equal(oldTrial.acquisition!.imu.at(-1)!.startUs,3030000);
  assert.match(oldTrial.acquisition!.interrupted!,/maintenance/i);
  station.recording=undefined;station.beginCapture('reference');
  for(let seq=371;seq<=673;seq++)feed(seq);
  assert.ok(station.reference);station.startRecording();feed(674);feed(675);
  const newTrial=station.makeTrial('qa','synthetic post-maintenance segment');
  assert.equal(newTrial.acquisition!.imu[0].startUs,6740000);
  assert.ok(newTrial.acquisition!.origin.segment>oldTrial.acquisition!.origin.segment);
  station.recording=undefined;station.beginCapture('gyro');
  line('# IMU_MAINTENANCE BEGIN epoch=2 start_us=6760000 bus0_hz=50000 bus1_hz=100000 BENCH_ONLY');
  assert.equal(station.capture,undefined);assert.equal(station.reference,undefined);
  await station.disconnect();
});

test('bench recovery is explicit USB-only, refuses external input and active recording or calibration', async () => {
  const station=new Workstation();let sink!:import('../src/imu/transport.ts').TransportSink,count=0;
  await assert.rejects(station.recoverImus(),/USB/);
  await station.connect({async connect(s){sink=s;s.state(true,'synthetic USB');},async disconnect(){},async recoverImus(){count++;}});
  const feed=(s:string)=>sink.bytes(new TextEncoder().encode(s+'\n'));
  await assert.rejects(station.recoverImus(),/internal test/);
  feed('E,0,0,0,4000,E,1,5,1,2,3,4,5');await assert.rejects(station.recoverImus(),/internal test/);
  feed('E,1,5,5000,9000,T,1,5,1,2,3,4,5');await station.recoverImus();assert.equal(count,1);
  feed(synthetic(1));station.beginCapture('gyro');await assert.rejects(station.recoverImus(),/calibration/);
  station.capture=undefined;station.mode='seated-N';station.beginCapture('reference');
  for(let i=2;i<=303;i++)feed(synthetic(i));
  station.startRecording();await assert.rejects(station.recoverImus(),/recording/);assert.equal(count,1);
  await station.disconnect();
});
