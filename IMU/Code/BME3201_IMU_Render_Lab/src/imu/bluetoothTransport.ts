import type { EmgMode } from './protocol.ts';
import type { SerialTransport, TransportSink } from './transport.ts';
import { bleInfo, bleRx, bleService, bleTx, createBleDecoder } from './bleProtocol.ts';

export type BleCharacteristic = EventTarget & {
  value?: DataView;
  startNotifications(): Promise<BleCharacteristic>;
  stopNotifications(): Promise<BleCharacteristic>;
  readValue(): Promise<DataView>;
  writeValueWithResponse(data: Uint8Array): Promise<void>;
};
type BleService = { getCharacteristic(uuid: string): Promise<BleCharacteristic> };
export type BleGatt = { connected: boolean; connect(): Promise<BleGatt>; disconnect(): void; getPrimaryService(uuid: string): Promise<BleService> };
export type BleDevice = EventTarget & { id: string; name?: string; gatt?: BleGatt };
export type BleApi = { requestDevice(options: { filters: { services: string[] }[] }): Promise<BleDevice> };

export class WebBluetoothTransport implements SerialTransport {
  private active = false;
  private ready = false;
  private device?: BleDevice;
  private tx?: BleCharacteristic;
  private control?: BleCharacteristic;
  private bootId?: number;
  private sink?: TransportSink;
  private rejectReady?: (error: Error) => void;
  private waiter?: { mode: EmgMode; resolve(): void; reject(error: Error): void };
  private encoder = new TextEncoder();
  private commandQueue: Promise<void> = Promise.resolve();
  private decoder = createBleDecoder((line, boot) => this.consume(line, boot), () => {
    if (this.ready) this.sink?.bytes(this.encoder.encode('BLE_INVALID\n'));
  });
  private api: () => BleApi | undefined;
  constructor(api = () => typeof navigator === 'undefined' ? undefined :
    (navigator as Navigator & { bluetooth?: BleApi }).bluetooth) { this.api = api; }

  get metadata() { return { kind: 'ble' as const, protocol: 'bme3201-ble/v1', ...(this.bootId !== undefined && { bootId: this.bootId }) }; }
  private check() { if (!this.active) throw new Error('BLE connection cancelled.'); }
  private notification = (event: Event) => {
    if (!this.active) return;
    const view = (event.target as BleCharacteristic).value;
    if (view) this.decoder.push(new Uint8Array(view.buffer, view.byteOffset, view.byteLength));
  };
  private disconnected = () => {
    if (!this.active) return;
    this.active = false; this.ready = false; this.decoder.reset();
    const error = new Error('BLE disconnected · disconnect and connect again.');
    this.rejectReady?.(error); this.waiter?.reject(error);
    this.sink?.state(false, error.message);
  };
  private consume(line: string, boot: number) {
    if (!this.active) return;
    if (this.bootId !== undefined && this.bootId !== boot) {
      this.disconnected(); this.device?.gatt?.disconnect(); return;
    }
    this.bootId = boot;
    if (line.startsWith('# BLE_ERROR')) { this.rejectReady?.(new Error(line.trim().slice(2))); return; }
    if (!this.ready) {
      const session = /^# BLE_SESSION boot=(\d+) mtu=(\d+) protocol=1 emg_sps=1000 imu_hz=100 mode=([TNE]) BENCH_ONLY\n$/.exec(line);
      if (!session || +session[1] !== boot || +session[2] < 185) return;
      this.ready = true;
      this.sink?.state(true, 'BLE · ' + (this.device?.name || 'BME3201'));
      this.sink?.bytes(this.encoder.encode(`# BLE_BOOT id=${boot} protocol=bme3201-ble/v1\n`));
      this.finishReady?.();
    }
    this.sink?.bytes(this.encoder.encode(line));
    if (this.waiter && line.startsWith('# MODE ' + this.waiter.mode + ' READY')) this.waiter.resolve();
  }
  private finishReady?: () => void;

  async connect(sink: TransportSink) {
    const api = this.api();
    if (!api) throw new Error('Bluetooth LE requires a BLE adapter and Chrome, Edge or the desktop app.');
    if (this.active) throw new Error('BLE is already connected.');
    this.active = true; this.ready = false; this.bootId = undefined; this.sink = sink; this.decoder.reset();
    let timer: ReturnType<typeof setTimeout> | undefined;
    try {
      const device = await api.requestDevice({ filters: [{ services: [bleService] }] });
      this.check(); this.device = device;
      if (!device.gatt) throw new Error('Selected device has no BLE GATT server.');
      device.addEventListener('gattserverdisconnected', this.disconnected);
      const server = await device.gatt.connect();
      // A cancelled in-flight GATT connect can still succeed after disconnect().
      // Close that local server too; it is no longer reachable through this.device.
      if (!this.active) { server.disconnect(); this.check(); }
      const service = await server.getPrimaryService(bleService); this.check();
      const info = await service.getCharacteristic(bleInfo); this.check();
      const infoValue = await info.readValue(); this.check();
      if (!new TextDecoder().decode(infoValue).startsWith('BME3201 BLE/v1;')) throw new Error('Unsupported BME3201 BLE firmware.');
      this.control = await service.getCharacteristic(bleRx); this.check();
      this.tx = await service.getCharacteristic(bleTx); this.check();
      this.tx.addEventListener('characteristicvaluechanged', this.notification);
      await this.tx.startNotifications(); this.check();
      const ready = new Promise<void>((resolve, reject) => {
        this.finishReady = resolve; this.rejectReady = reject;
        timer = setTimeout(() => reject(new Error('BLE stream did not start. Check firmware and negotiated MTU.')), 8000);
      });
      // Attach a handler before the write can fail or a disconnect can reject readiness.
      void ready.catch(() => {});
      await this.control.writeValueWithResponse(this.encoder.encode('S')); this.check();
      await ready; this.check();
    } catch (error) {
      await this.disconnect();
      throw error;
    } finally {
      clearTimeout(timer); this.rejectReady = undefined; this.finishReady = undefined;
    }
  }

  async send(mode: EmgMode) {
    const operation = this.commandQueue.catch(() => {}).then(async () => {
      if (!this.ready || !this.control) throw new Error('Connect Bluetooth LE first.');
      let timer: ReturnType<typeof setTimeout> | undefined;
      const acknowledgement = new Promise<void>((resolve, reject) => {
        this.waiter = { mode, resolve, reject };
        timer = setTimeout(() => reject(new Error('BLE mode change was not confirmed.')), 4000);
      });
      void acknowledgement.catch(() => {});
      try { await this.control.writeValueWithResponse(this.encoder.encode(mode)); await acknowledgement; }
      finally { clearTimeout(timer); this.waiter = undefined; }
    });
    this.commandQueue = operation;
    return operation;
  }

  async disconnect() {
    this.active = false; this.ready = false;
    this.rejectReady?.(new Error('BLE connection cancelled.'));
    this.waiter?.reject(new Error('BLE disconnected.'));
    this.tx?.removeEventListener('characteristicvaluechanged', this.notification);
    this.device?.removeEventListener('gattserverdisconnected', this.disconnected);
    // Disconnect immediately; do not wait indefinitely for a remote GATT operation.
    this.device?.gatt?.disconnect();
    this.tx = undefined; this.control = undefined; this.device = undefined; this.sink = undefined;
    this.decoder.reset();
  }
}
