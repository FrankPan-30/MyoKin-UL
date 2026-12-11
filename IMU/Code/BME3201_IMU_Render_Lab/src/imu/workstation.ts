import { segmentIds, type PoseFrame, type Side } from '../pose/PoseSource.ts';
import { createLivePose } from '../pose/livePose.ts';
import { jointAngles } from '../pose/jointAngles.ts';
import { applyCalibration, type Calibration } from '../pose/poseMath.ts';
import type { PoseCalibrationInput, PoseRow } from '../pose/poseRecord.ts';
import { assessImu, type AnglePoint } from './imuAssessment.ts';
import { defaultIntrinsics, type Intrinsics } from './intrinsics.ts';
import { createFusion } from './fusion.ts';
import { createLineDecoder, parseSerialLine, type ImuStats, type EmgMode } from './protocol.ts';
import { createAcquisitionClock } from './acquisitionClock.ts';
import { emgSamples, type EmgBlock, type ImuObservation, type AcquisitionTransport } from './acquisition.ts';
import { createCapture, resolveReference, type MountAxes, type ReferenceMode } from './reference.ts';
import { VirtualHardwareTransport, type SerialTransport } from './transport.ts';
import { phaseAt, type ImuTrial, type PhaseEvent } from './trial.ts';
import { forearmRotation, rotationReference, type RotationPoint } from './forearmRotation.ts';

export type Recording = {
  id: string;
  origin?: number;
  mode: ReferenceMode;
  side: Side;
  calibration?: PoseCalibrationInput;
  events: PhaseEvent[];
  samples: PoseRow[];
  simulated: boolean;
  emg: EmgBlock[];
  imu: ImuObservation[];
  interrupted?: string;
  transport?: AcquisitionTransport;
};

const freshStats = () => ({ skipped: 0, resets: 0, invalid: 0, ignored: 0, clipping: [0, 0, 0] });
export class Workstation {
  side: Side = 'right';
  mode: ReferenceMode = 'seated-L';
  axes: MountAxes = ['+X', '+X', '+X'];
  intrinsics: Intrinsics = defaultIntrinsics;
  connected = false;
  detail = 'Disconnected';
  diagnostics?: ImuStats;
  comment = '';
  counters = freshStats();
  reference?: PoseCalibrationInput;
  referenceSince?: number;
  referenceMode?: ReferenceMode;
  capture?: ReturnType<typeof createCapture>;
  recording?: Recording;
  message = '';
  time = 0;
  emgMode?: EmgMode;
  emgMask = 0;
  emgMissing = 0;
  emgInvalid = 0;
  private emg: EmgBlock[] = [];
  private emgArrivals: { wall: number; count: number }[] = [];
  private chart: AnglePoint[] = [];
  private rotations: RotationPoint[] = [];
  private rateTimes: number[] = [];
  private transport?: SerialTransport;
  private fusion = createFusion();
  private clock = createAcquisitionClock();
  private live = createLivePose(this.side, segmentIds);
  private decoder = createLineDecoder((line) => this.receive(line), () => this.counters.invalid++);
  private imuMaintenance = false;
  private restartReason?: string;

  get virtual() { return this.transport instanceof VirtualHardwareTransport ? this.transport : undefined; }
  get paired() { return Boolean(this.transport); }
  get connectionKind() { return this.transport?.metadata?.kind ?? 'usb'; }
  get hasData() { return this.live.source.hasData; }
  get age() { return this.referenceSince === undefined ? undefined : Math.max(0, (performance.now() - this.referenceSince) / 1000); }
  get effectiveCalibration(): Calibration | null { return resolveReference(this.reference, this.side); }

  async connect(transport: SerialTransport) {
    if (this.transport) throw new Error('Disconnect the current source before pairing a different source.');
    this.transport = transport;
    this.clock = createAcquisitionClock();
    this.live = createLivePose(this.side, segmentIds);
    this.fusion.reset();
    this.decoder.reset();
    this.chart = []; this.rotations = [];
    this.rateTimes = [];
    this.counters = freshStats();
    this.diagnostics = undefined;
    this.comment = '';
    this.imuMaintenance = false;this.restartReason = undefined;
    this.time = 0;
    this.emg = []; this.emgArrivals = []; this.emgMode = undefined; this.emgMask = 0; this.emgMissing = 0; this.emgInvalid = 0;
    this.reference = undefined;
    this.referenceSince = undefined;
    this.referenceMode = undefined;
    this.message = '';
    this.detail = 'Opening source…';
    try {
      await transport.connect({
        bytes: (data) => { if (this.transport === transport) this.decoder.push(data); },
        state: (connected, detail) => {
          if (this.transport !== transport) return;
          this.connected = connected;
          this.detail = detail;
          this.decoder.reset();
          if (!connected) {
            this.rateTimes = [];
            this.rotations = [];
            this.capture?.reset('Source disconnected. Waiting for fresh samples.');
            this.reference = undefined; this.referenceSince = undefined;
            if (this.recording) this.recording.interrupted = 'Connection interrupted; recording closed at the last valid device segment.';
          } else this.clock.restart();
        },
      });
    } catch (error) {
      if (this.transport === transport) {
        this.transport = undefined;
        this.detail = 'Disconnected';
      }
      throw error;
    }
  }

  async disconnect() {
    const transport = this.transport;
    this.transport = undefined;
    this.connected = false;
    this.rotations = [];
    this.detail = 'Disconnected';
    this.capture = undefined;
    this.imuMaintenance = false;this.restartReason = undefined;
    this.reference = undefined; this.referenceSince = undefined;
    if (this.recording) this.recording.interrupted = 'Source disconnected; save the captured segment before starting a new trial.';
    await transport?.disconnect();
  }
  async setEmgMode(mode: EmgMode) {
    if (this.recording) throw new Error('Stop recording before changing ADS mode.');
    if (!this.connected || !this.transport?.send) throw new Error('This source does not support device commands.');
    await this.transport.send(mode);
    this.message = 'ADS mode requested; waiting for the returned stream to confirm it.';
  }
  async recoverImus() {
    if (this.recording || this.capture) throw new Error('Stop recording or calibration before IMU recovery.');
    if (!this.connected || !this.transport?.recoverImus) throw new Error('IMU recovery requires a USB connection.');
    if (this.emgMode !== 'T' && this.emgMode !== 'N') throw new Error('Select internal test or input short before bench IMU recovery.');
    await this.transport.recoverImus();
    this.message = 'IMU recovery requested. Wait for completion, then set a new reference.';
  }
  get emgRate() {
    const last = this.emg.at(-1);
    if (!last || !this.connected || performance.now() - last.hostRxMs > 2000) return 0;
    const blocks = this.emg.filter((b) => b.segment === last.segment && b.t >= last.t - 1);
    const duration = last.t + last.spanUs / 1e6 - blocks[0].t;
    return duration > 0 ? Math.round((blocks.reduce((n, b) => n + b.counts.length, 0) - 1) / duration) : 0;
  }
  getEmg(seconds = 5) {
    const last = this.emg.at(-1);
    if (!last || !this.connected || performance.now() - last.hostRxMs > 2000) return [];
    return emgSamples(this.emg.filter((block) => block.t >= this.time - seconds - .01));
  }

  setIntrinsics(value: Intrinsics) {
    if (this.recording || this.capture) throw new Error('Finish recording or calibration before replacing sensor parameters.');
    this.intrinsics = value;
    this.reference = undefined;
    this.referenceSince = undefined;
    this.referenceMode = undefined;
    this.fusion.reset();
    this.live = createLivePose(this.side, segmentIds);
    this.chart = []; this.rotations = [];
    this.message = 'Sensor parameters loaded. Set a new reference posture.';
  }

  changeSide(side: Side) {
    if (this.recording || this.capture) return;
    this.side = side;
    this.chart = []; this.rotations = [];
  }

  beginCapture(kind: 'gyro' | 'reference') {
    if (!this.connected || !this.hasData) throw new Error('Connect a source and wait for IMU data.');
    if (this.recording) throw new Error('Stop recording before calibration.');
    if (kind === 'reference' && !this.intrinsics.gyro_valid.every(Boolean)) throw new Error('Gyro zero is required for all three IMUs.');
    if (kind === 'reference' && !this.intrinsics.accel_valid.every(Boolean)) throw new Error('Import valid accelerometer calibration for all three IMUs.');
    if (kind === 'reference' && this.mode === 'wear') {
      this.reference = undefined;
      this.referenceSince = undefined;
      this.chart = []; this.rotations = [];
    }
    this.message = '';
    this.capture = createCapture(kind, this.side, this.mode, [...this.axes]);
  }

  startRecording() {
    if (!this.connected || !this.hasData || this.capture || this.recording) throw new Error('A connected, ready source is required to record.');
    if (!this.reference) throw new Error('Set a reference posture before recording.');
    this.recording = {
      id: crypto.randomUUID(), side: this.side, mode: this.referenceMode ?? this.mode, calibration: this.reference,
      events: [{ t: 0, phase: 'REST' }], samples: [], simulated: Boolean(this.virtual),
      emg: [], imu: [],
      transport: this.transport?.metadata && { ...this.transport.metadata },
    };
  }

  mark(phase: PhaseEvent['phase']) {
    const recording = this.recording;
    if (!recording?.samples.length) return;
    const t = recording.samples.at(-1)!.t;
    if (phase !== 'MARK' && phaseAt(recording.events, t) === phase) return;
    recording.events.push({ t, phase });
  }

  makeTrial(subject: string, notes: string): ImuTrial {
    const entry = this.recording;
    if (!entry?.samples.some((row) => segmentIds.some((id) => row.q[id]))) throw new Error('The recording contains no usable IMU samples.');
    const record = { trialId: entry.id, side: entry.side, calibration: entry.calibration, samples: [...entry.samples] };
    const events = [...entry.events];
    const origin = entry.origin!;
    const first = entry.imu[0];
    return {
      id: entry.id, subject, notes, mode: entry.mode, created: new Date().toISOString(), origin: entry.simulated ? 'virtual' : entry.transport?.kind === 'ble' ? 'ble' : 'serial',
      record, events, assessment: assessImu(record, events),
      acquisition: {
        schema: 'emg-imu-acquisition/v1', clock: 'ESP32 micros',
        origin: { event: 'first-recorded-imu', deviceUs: first.deviceUs, segment: first.segment },
        timing: { emg: 'linear interpolation between first/last DRDY timestamps', imu: 'I2C polling-start timestamp', host: 'diagnostic arrival time only' },
        emg: entry.emg.map((b) => ({ ...b, t: b.t - origin })),
        imu: entry.imu.map((p) => ({ ...p, t: p.t - origin })),
        ...(entry.interrupted && { interrupted: entry.interrupted }),
        ...(entry.transport && { transport: entry.transport }),
      },
    };
  }

  view(): PoseFrame {
    return this.live.source.getFrameAt(this.live.time()?.t ?? this.time);
  }

  getGraph() { return this.chart.slice(); }
  getRotationGraph() { return this.rotations.slice(); }

  get rate() {
    return this.rateTimes.filter((time) => time > performance.now() - 1000).length;
  }

  private receive(line: string) {
    const parsed = parseSerialLine(line);
    if (parsed.kind === 'ignored') {
      if (line.trimStart().startsWith('E,')) this.counters.ignored++;
      return;
    }
    if (parsed.kind === 'invalid') { this.counters.invalid++; if (line.trimStart().startsWith('E,')) this.emgInvalid++; return; }
    if (parsed.kind === 'stats') {
      this.diagnostics = parsed.stats;
      this.live.setSegments(segmentIds.filter((_, i) => parsed.stats.configured[i]));
      return;
    }
    if (parsed.kind === 'comment') {
      this.comment = parsed.text;
      if (/^# IMU_MAINTENANCE BEGIN /.test(parsed.text)) {
        this.imuMaintenance = true;
        this.capture = undefined;this.reference = undefined;this.referenceSince = undefined;
        this.chart = [];this.rotations = [];this.fusion.reset();
        this.live = createLivePose(this.side, segmentIds);
        this.message = 'IMU maintenance started. Recording interrupted; set a new reference after recovery.';
        if (this.recording) this.recording.interrupted = this.message;
      }
      if (/^# IMU_MAINTENANCE END /.test(parsed.text)) {
        this.imuMaintenance = false;
        this.restartReason = 'IMUs reinitialized. Set a new reference; acquisition segments are kept separate.';
        this.clock.restart();
      }
      if (parsed.text.startsWith('# BME3201_EMG_IMU_V') || parsed.text.startsWith('# Commands: R=reboot')) this.clock.restart();
      // T/N/E resets ADC indexing in the firmware, but not ESP32 micros().
      // Reset the EMG counter guard without shifting either stream's clock.
      if (/^# MODE [TNE] READY/.test(parsed.text)) this.clock.resetStream('emg');
      return;
    }
    if (parsed.kind !== 'imu' && parsed.kind !== 'emg') return;
    if (this.imuMaintenance && parsed.kind === 'imu') return;
    const arrival = performance.now();
    const clock = parsed.kind === 'imu'
      ? this.clock.push({ stream: 'imu', index: parsed.packet.seq, rawUs: parsed.packet.startUs })
      : this.clock.push({ stream: 'emg', index: parsed.packet.adcIndex, rawUs: parsed.packet.firstUs,
        count: parsed.packet.counts.length, spanUs: parsed.packet.spanUs });
    if (!clock) return;
    this.time = Math.max(this.time, clock.endT);
    if (clock.reset) {
      this.counters.resets++;
      this.capture?.reset('Device clock restarted. Collecting a fresh window.');
      this.reference = undefined; this.referenceSince = undefined; this.chart = []; this.rotations = [];
      this.fusion.reset(); this.live = createLivePose(this.side, segmentIds);
      this.message = this.restartReason ?? 'Device clock restarted. Set a new reference; samples from different clock segments are not aligned.';
      this.restartReason = undefined;
      if (this.recording) this.recording.interrupted ??= this.message;
    }
    if (parsed.kind === 'emg') {
      const p = parsed.packet;
      const block: EmgBlock = { t: clock.t, deviceUs: clock.deviceUs, segment: clock.segment, hostRxMs: arrival,
        block: p.block, adcIndex: p.adcIndex, spanUs: p.spanUs, mode: p.mode, mask: p.mask, counts: p.counts,
        ...(p.channelCounts && { channelCounts: p.channelCounts }) };
      this.emgMode = p.mode; this.emgMask = p.mask; this.emgMissing += clock.skipped;
      this.emg.push(block);while (this.emg.length && this.emg[0].t < clock.endT - 10) this.emg.shift();
      this.emgArrivals.push({ wall: arrival, count: p.counts.length });
      while (this.emgArrivals[0]?.wall < arrival - 1000) this.emgArrivals.shift();
      if (this.recording && !this.recording.interrupted) this.recording.emg.push(block);
      return;
    }
    this.counters.skipped += clock.skipped;
    this.rateTimes.push(arrival);
    while (this.rateTimes[0] < arrival - 1000) this.rateTimes.shift();
    for (let i = 0; i < segmentIds.length; i++) {
      if (parsed.packet.readings[segmentIds[i]]?.gyro.some((value) => Math.abs(value) >= 490)) this.counters.clipping[i]++;
    }

    let row = this.fusion.push(parsed.packet, clock.t, this.intrinsics);
    const result = this.capture?.push(parsed.packet, row, this.intrinsics);
    if (result) {
      this.capture = undefined;
      if (result.kind === 'gyro') {
        this.setIntrinsics(result.intrinsics);
        this.message = 'Gyro zero saved for this session. Set a posture reference.';
        row = this.fusion.push(parsed.packet, clock.t, this.intrinsics);
      } else {
        this.reference = result.input;
        this.referenceMode = this.mode;
        this.referenceSince = arrival;
        this.message = this.mode === 'wear'
          ? 'Wear alignment set. Return upright; check arm down, elbow bent, then forward.'
          : 'Posture reference set.';
        this.chart = []; this.rotations = [];
        if (result.aligned) {
          this.fusion.align(result.aligned, clock.t);
          const configured = segmentIds.filter((_, i) => this.diagnostics?.configured[i] !== false);
          this.live = createLivePose(this.side, configured);
          row = { t: clock.t, q: result.aligned };
        }
      }
    }

    this.live.push(row);
    const calibration = this.effectiveCalibration;
    if (calibration) {
      this.rotations.push({ t: clock.t, rotation: forearmRotation(applyCalibration(row.q, calibration.offsets),
        rotationReference(this.reference, calibration), this.side) });
      while (this.rotations[0].t < clock.t - 20) this.rotations.shift();
    }
    if (calibration && (!this.chart.length || clock.t - this.chart.at(-1)!.t >= .049)) {
      this.chart.push({ t: clock.t, angles: jointAngles(applyCalibration(row.q, calibration.offsets), this.side, calibration.heading) });
      while (this.chart[0].t < clock.t - 20) this.chart.shift();
    }
    const recording = this.recording;
    if (recording && !recording.interrupted) {
      recording.origin ??= clock.t;
      recording.samples.push({ t: clock.t - recording.origin, q: row.q });
      recording.imu.push({ ...parsed.packet, t: clock.t, deviceUs: clock.deviceUs, segment: clock.segment, hostRxMs: arrival });
    }
  }
}
