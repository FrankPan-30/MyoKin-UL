import { segmentIds, type Quat } from '../pose/PoseSource.ts';
import { axisAngle, conjugate, multiply, rotate, sideSign, type Vec3 } from '../pose/poseMath.ts';
import type { Side } from '../pose/PoseSource.ts';
import type { Intrinsics } from './intrinsics.ts';
import { degrees, neutralQuats } from './reference.ts';
import type { EmgMode } from './protocol.ts';
import type { AcquisitionTransport } from './acquisition.ts';

export interface TransportSink {
  bytes(chunk: Uint8Array): void;
  state(connected: boolean, detail: string): void;
}
export interface SerialTransport {
  readonly metadata?: AcquisitionTransport;
  connect(sink: TransportSink): Promise<void>;
  disconnect(): Promise<void>;
  send?(command: EmgMode): Promise<void>;
  recoverImus?(): Promise<void>;
}

type SerialPort = EventTarget & {
  readable: ReadableStream<Uint8Array> | null;
  writable: WritableStream<Uint8Array> | null;
  open(options: { baudRate: number; bufferSize?: number }): Promise<void>;
  close(): Promise<void>;
  getInfo(): { usbVendorId?: number; usbProductId?: number };
};
type Serial = EventTarget & { requestPort(): Promise<SerialPort>; getPorts(): Promise<SerialPort[]> };
const serialApi = () => (navigator as Navigator & { serial?: Serial }).serial;

export class WebSerialTransport implements SerialTransport {
  readonly metadata = { kind: 'usb' as const };
  private active = false;
  private reader?: ReadableStreamDefaultReader<Uint8Array>;
  private reading?: Promise<void>;
  private removeListener?: () => void;
  private port?: SerialPort;

  async connect(sink: TransportSink) {
    const serial = serialApi();
    if (!serial) throw new Error('Web Serial requires Chrome or Edge on HTTPS or localhost.');
    if (this.active) throw new Error('Serial is already connected');
    this.active = true;
    try {
      const original = await serial.requestPort();
      if (!this.active) return;
      await this.open(original, sink);
      const onConnect = (event: Event) => {
        const target = event.target;
        void serial.getPorts().then((ports) => {
          if (!this.active || this.reading) return;
          const candidate = ports.find((port) => port === original || port === target && ports.length === 1 &&
            port.getInfo().usbVendorId === original.getInfo().usbVendorId &&
            port.getInfo().usbProductId === original.getInfo().usbProductId);
          if (candidate) void this.open(candidate, sink).catch((error: Error) => sink.state(false, error.message));
        }).catch((error: Error) => sink.state(false, error.message));
      };
      serial.addEventListener('connect', onConnect);
      this.removeListener = () => serial.removeEventListener('connect', onConnect);
    } catch (error) {
      this.active = false;
      throw error;
    }
  }

  private async open(port: SerialPort, sink: TransportSink) {
    if (!this.active || this.reading) return;
    let opened: () => void = () => {};
    let failed: (error: unknown) => void = () => {};
    const ready = new Promise<void>((resolve, reject) => { opened = resolve; failed = reject; });
    this.reading = (async () => {
      // Full-rate six-channel ASCII + IMU bursts need room across UI stalls.
      await port.open({ baudRate: 921600, bufferSize: 65536 });
      this.port = port;
      let errorMessage = '';
      try {
        opened();
        if (!this.active || !port.readable) return;
        const reader = this.reader = port.readable.getReader();
        sink.state(true, 'USB serial');
        try {
          while (this.active) {
            const { done, value } = await reader.read();
            if (done) break;
            if (value) sink.bytes(value);
          }
        } catch (error) {
          errorMessage = (error as Error).message;
        } finally {
          reader.releaseLock();
          this.reader = undefined;
        }
      } finally {
        this.port = undefined;
        await port.close().catch(() => {});
        if (this.active) sink.state(false, errorMessage || 'USB disconnected · waiting for device');
      }
    })();
    const task = this.reading;
    void task.catch(failed).finally(() => { if (this.reading === task) this.reading = undefined; });
    await ready;
  }

  async disconnect() {
    this.active = false;
    this.removeListener?.();
    this.removeListener = undefined;
    await this.reader?.cancel().catch(() => {});
    await this.reading?.catch(() => {});
  }
  async send(command: EmgMode) {
    await this.writeCommand(command);
  }
  async recoverImus() { await this.writeCommand('C'); }
  private async writeCommand(command: string) {
    if (!this.active || !this.port?.writable) throw new Error('Connect the serial port first.');
    const writer = this.port.writable.getWriter();
    try { await writer.write(new TextEncoder().encode(command + '\n')); }
    finally { writer.releaseLock(); }
  }
}

export type VirtualMotion = 'demo' | 'still-L' | 'still-N' | 'still-forward' | 'flexion' | 'abduction' | 'elbow' | 'trunk';
export function virtualPose(time: number, motion: VirtualMotion, side: Side): [Quat, Quat, Quat] {
  const turn = Math.PI / 2 * Math.max(0, Math.min(1, (time - .5) / 2));
  const x: Vec3 = [1, 0, 0];
  const y: Vec3 = [0, 1, 0];
  const flex = (angle: number) => axisAngle(y, -angle);
  const abd = (angle: number) => axisAngle(x, angle * sideSign(side));
  const [trunk, upper, fore] = segmentIds.map((id) => neutralQuats[id]) as [Quat, Quat, Quat];
  switch (motion) {
    case 'still-N': case 'still-forward': return [trunk, upper, upper];
    case 'flexion': return [trunk, flex(turn), multiply(flex(turn), fore)];
    case 'abduction': return [trunk, abd(turn), multiply(abd(turn), fore)];
    case 'elbow': return [trunk, upper, flex(turn)];
    case 'trunk': {
      const lean = axisAngle(y, turn / 3);
      return [lean, lean, multiply(lean, fore)];
    }
    case 'demo': {
      const cycle = (time % 12) / 12;
      const lift = Math.sin(Math.PI * cycle) ** 2;
      const lean = axisAngle(y, lift * .19);
      const arm = multiply(lean, multiply(abd(.32 * lift), flex(1.01 * lift)));
      return [lean, arm, multiply(arm, flex(Math.PI / 2 - lift * .76))];
    }
    default: return [trunk, upper, fore];
  }
}

export function syntheticPacket(
  seq: number, startUs: number, current: [Quat, Quat, Quat], previous: [Quat, Quat, Quat], params: Intrinsics, mask = 7,
) {
  const fields = current.flatMap((q, index) => {
    if (!(mask & (1 << index))) return Array<string>(6).fill('nan');
    const gravity = rotate(conjugate(q), [0, 0, 1]);
    const delta = multiply(conjugate(previous[index]), q);
    const sign = delta[0] >= 0 ? 1 : -1;
    const magnitude = Math.hypot(...delta.slice(1));
    const angular = magnitude > 1e-9 ? 2 * Math.atan2(magnitude, Math.abs(delta[0])) * 100 / degrees * sign / magnitude : 0;
    const accel = gravity.map((value, axis) => value / params.accel_scale[index][axis] + params.accel_offset_g[index][axis]);
    const gyro = delta.slice(1).map((value, axis) => value * angular + params.gyro_bias_dps[index][axis]);
    return [...accel, ...gyro].map((value) => value.toFixed(3));
  });
  return ['I', seq >>> 0, startUs >>> 0, mask, ...fields].join(',') + '\n';
}

export class VirtualHardwareTransport implements SerialTransport {
  readonly metadata = { kind: 'virtual' as const };
  private timer?: ReturnType<typeof setInterval>;
  private sink?: TransportSink;
  private reconnectTimer?: ReturnType<typeof setTimeout>;
  private seq = 0;
  private faults = [0, 0, 0];
  private drop?: { mask: number; until: number };
  private motion: VirtualMotion = 'demo';
  private motionStart = 0;
  private started = 0;
  private emgMode: EmgMode = 'T';
  private options: { side: () => Side; intrinsics: Intrinsics; serialLines?: readonly string[] };

  constructor(options: { side: () => Side; intrinsics: Intrinsics; serialLines?: readonly string[] }) {
    this.options = options;
  }

  setMotion(motion: VirtualMotion) {
    this.motion = motion;
    this.motionStart = this.seq / 100;
  }

  dropout(index: number, ms = 900) {
    this.drop = { mask: 7 & ~(1 << index), until: performance.now() + ms };
    this.faults[index]++;
  }

  reconnect() {
    const sink = this.sink;
    if (!sink || this.reconnectTimer) return;
    clearInterval(this.timer);
    sink.state(false, 'Virtual hardware disconnected');
    this.reconnectTimer = setTimeout(() => {
      this.reconnectTimer = undefined;
      if (this.sink) void this.connect(sink);
    }, 1200);
  }

  async connect(sink: TransportSink) {
    this.sink = sink;
    this.started = performance.now();
    this.seq = 0;
    this.motionStart = 0;
    sink.state(true, this.options.serialLines ? 'Virtual CSV serial' : 'Virtual hardware');
    const encoder = new TextEncoder();
    sink.bytes(encoder.encode('# BME3201 virtual hardware\n'));
    this.timer = setInterval(() => {
      const available = 1 + Math.floor((performance.now() - this.started) / 10);
      const end = Math.min(available, this.seq + 30);
      const lines: string[] = [];
      for (; this.seq < end; this.seq++) {
        if (this.options.serialLines) {
          const line = this.options.serialLines[this.seq];
          if (line === undefined) {
            clearInterval(this.timer);
            sink.state(false, 'Virtual CSV completed');
            break;
          }
          lines.push(line + '\n');
          continue;
        }
        const time = this.seq / 100 - this.motionStart;
        const pose = (t: number) => virtualPose(t, this.motion, this.options.side());
        const mask = this.drop && this.drop.until > performance.now() ? this.drop.mask : 7;
        lines.push(syntheticPacket(this.seq, this.seq * 10_000, pose(time), pose(Math.max(0, time - .01)), this.options.intrinsics, mask));
        if (this.seq % 100 === 0) lines.push('# IMU_STATS configured=111 read_failures=' + this.faults.join(',') + ' read_retries=0,0,0\n');
        for (let block = 0; block < 2; block++) {
          const first = this.seq * 10_000 + block * 5000;
          const counts = Array.from({ length: 10 }, (_, k) => {
            const seconds = (first + k * 500) / 1e6;
            return Math.round(this.emgMode === 'T' ? (Math.sin(seconds * 2 * Math.PI) >= 0 ? 20000 : -20000) :
              this.emgMode === 'N' ? 3 * Math.sin(seconds * 271) : 500 * Math.sin(seconds * 2 * Math.PI * 80));
          });
          lines.push(['E', (this.seq * 2 + block) >>> 0, (this.seq * 20 + block * 10) >>> 0,
            first >>> 0, (first + 4500) >>> 0, this.emgMode, 1, 10, ...counts].join(',') + '\n');
        }
      }
      if (lines.length) sink.bytes(encoder.encode(lines.join('')));
    }, 10);
  }

  async disconnect() {
    clearInterval(this.timer);
    clearTimeout(this.reconnectTimer);
    this.reconnectTimer = undefined;
    this.sink = undefined;
  }
  async send(command: EmgMode) { this.emgMode = command; }
}
