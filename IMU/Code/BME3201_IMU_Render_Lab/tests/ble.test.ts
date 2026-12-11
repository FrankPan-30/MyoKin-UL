import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import { bleCrc, bleHeader, bleInfo, bleRx, bleService, bleTx, createBleDecoder } from '../src/imu/bleProtocol.ts';
import { WebBluetoothTransport, type BleCharacteristic, type BleDevice, type BleGatt } from '../src/imu/bluetoothTransport.ts';
import { parseSerialLine } from '../src/imu/protocol.ts';
import { Workstation } from '../src/imu/workstation.ts';
import { syntheticPacket } from '../src/imu/transport.ts';
import { defaultIntrinsics } from '../src/imu/intrinsics.ts';
import { identity } from '../src/pose/poseMath.ts';
import { decodeTrial, encodeTrial } from '../src/imu/trial.ts';
import { alignEmg } from '../src/imu/acquisition.ts';
const { createBluetoothSelection } = createRequire(import.meta.url)('../electron/bluetooth-selection.cjs');

function notifications(type: number, body: Uint8Array, sequence = 0, boot = 1234, mtu = 247) {
  const full = new Uint8Array(body.length + 2); full.set(body);
  new DataView(full.buffer).setUint16(body.length, bleCrc(body), true);
  const result: Uint8Array[] = [];
  for (let offset = 0; offset < full.length; offset += mtu - 3 - bleHeader) {
    const part = full.subarray(offset, offset + mtu - 3 - bleHeader), p = new Uint8Array(bleHeader + part.length), d = new DataView(p.buffer);
    p.set([0xb3, 1, type, 0]); d.setUint32(4, boot, true); d.setUint16(8, sequence, true);
    d.setUint16(10, full.length, true); d.setUint16(12, offset, true); p.set(part, bleHeader); result.push(p);
  }
  return result;
}
function emgBody(index = 100, first = 0xfffff000, mode = 'T') {
  const p = new Uint8Array(199), d = new DataView(p.buffer);
  d.setUint32(0, 5, true); d.setUint32(4, index, true); d.setUint32(8, first, true); d.setUint32(12, (first + 9000) >>> 0, true);
  p.set([mode.charCodeAt(0), 63, 10], 16);
  for (let i = 0; i < 60; i++) {
    const value = [-0x800000, -1, 0, 1, 123456, 0x7fffff][i % 6];
    p[19 + i * 3] = value; p[20 + i * 3] = value >> 8; p[21 + i * 3] = value >> 16;
  }
  return p;
}
function imuBody(sequence = 9, startUs = 0xabcdef01, mask = 7) {
  const p = new Uint8Array(45), d = new DataView(p.buffer);
  d.setUint32(0, sequence, true); d.setUint32(4, startUs, true); p[8] = mask;
  for (let i = 0; i < 18; i++) d.setInt16(9 + i * 2, [0, -8192, 16384, 655, -131, 32750][i % 6], true);
  return p;
}

test('BLE binary reproduces signed six-channel counts and raw DRDY timestamps even across micros rollover', () => {
  assert.equal(bleCrc(new TextEncoder().encode('123456789')), 0x29b1);
  for (const mtu of [23, 185, 247]) {
    const lines: string[] = [], decoder = createBleDecoder(line => lines.push(line), () => assert.fail('Invalid fragment'));
    notifications(1, emgBody(), 65535, 1234, mtu).forEach(p => decoder.push(p));
    const parsed = parseSerialLine(lines[0]); assert.equal(parsed.kind, 'emg');
    if (parsed.kind !== 'emg') throw new Error('No EMG');
    assert.equal(parsed.packet.firstUs, 0xfffff000); assert.equal(parsed.packet.spanUs, 9000);
    assert.equal(parsed.packet.adcIndex, 100); assert.equal(parsed.packet.channelCounts?.length, 6);
    assert.deepEqual(parsed.packet.channelCounts?.map(ch => ch[9]), [-0x800000, -1, 0, 1, 123456, 0x7fffff]);
  }
});

test('BLE IMU native raw scaling, masks and sequence preserve existing USB semantics', () => {
  const lines: string[] = [], decoder = createBleDecoder(line => lines.push(line), () => assert.fail());
  notifications(2, imuBody(55, 123456789, 5)).forEach(p => decoder.push(p));
  const p = parseSerialLine(lines[0]); assert.equal(p.kind, 'imu');
  if (p.kind !== 'imu') throw new Error('No IMU');
  assert.equal(p.packet.seq, 55); assert.equal(p.packet.startUs, 123456789); assert.equal(p.packet.mask, 5);
  assert.equal(p.packet.readings.upperArm, undefined);
  assert.deepEqual(p.packet.readings.trunk, { accel: [0, -.5, 1], gyro: [10, -2, 500] });
});

test('BLE bounded bundles preserve all native records and reject a malformed bundle atomically', () => {
  const records = [emgBody(100, 1000000), imuBody(100, 1000000), emgBody(110, 1010000), imuBody(101, 1010000)];
  const bundle = new Uint8Array(records.reduce((sum, b) => sum + b.length + 3, 0));
  let offset = 0;
  records.forEach((body, i) => { bundle[offset] = i % 2 ? 2 : 1; new DataView(bundle.buffer).setUint16(offset + 1, body.length, true); bundle.set(body, offset + 3); offset += body.length + 3; });
  for (const mtu of [185, 247]) {
    const lines: string[] = []; let invalid = 0;
    const decoder = createBleDecoder(line => lines.push(...line.trim().split('\n')), () => invalid++);
    notifications(4, bundle, 1, 1234, mtu).forEach(p => decoder.push(p));
    assert.deepEqual(lines.map(line => parseSerialLine(line).kind), ['emg', 'imu', 'emg', 'imu']);
    const last = parseSerialLine(lines[3]); assert.equal(last.kind, 'imu');
    if (last.kind === 'imu') assert.equal(last.packet.startUs, 1010000);
    const malformed = bundle.slice(); malformed[malformed.length - 46] = 255;
    notifications(4, malformed, 2, 1234, mtu).forEach(p => decoder.push(p));
    assert.equal(lines.length, 4); assert.equal(invalid, 1);
  }
});

test('BLE rejects missing/reordered/overlapped/corrupt/oversized fragments, recovers without filling, handles sequence wrap and reset', () => {
  const lines: string[] = []; let invalid = 0;
  const decoder = createBleDecoder(line => lines.push(line), () => invalid++);
  const fragments = notifications(1, emgBody(), 1, 1234, 23);
  decoder.push(fragments[0]); decoder.push(fragments[2]);
  assert.equal(lines.length, 0); assert.ok(invalid > 0);
  const corrupt = notifications(2, imuBody(), 2)[0]; corrupt[15] ^= 1; decoder.push(corrupt);
  decoder.push(new Uint8Array(500));
  const valid = notifications(2, imuBody(), 65535)[0]; decoder.push(valid); decoder.push(valid);
  assert.equal(lines.length, 1);
  notifications(2, imuBody(10), 0).forEach(p => decoder.push(p)); assert.equal(lines.length, 2);
  notifications(2, imuBody(11), 40000).forEach(p => decoder.push(p)); assert.equal(lines.length, 3); // long transport gap
  decoder.reset(); notifications(2, imuBody(0), 0, 555).forEach(p => decoder.push(p)); assert.equal(lines.length, 4);
});

class Characteristic extends EventTarget implements BleCharacteristic {
  value?: DataView;
  onWrite: (data: Uint8Array) => void = () => {};
  info = '';
  async readValue() { return new DataView(new TextEncoder().encode(this.info).buffer); }
  async startNotifications() { return this; }
  async stopNotifications() { return this; }
  async writeValueWithResponse(data: Uint8Array) { this.onWrite(data); }
  emit(p: Uint8Array) {
    const offsetBuffer = new Uint8Array(p.length + 5); offsetBuffer.set(p, 3);
    this.value = new DataView(offsetBuffer.buffer, 3, p.length);
    this.dispatchEvent(new Event('characteristicvaluechanged'));
  }
}
function mockBle() {
  const tx = new Characteristic(), rx = new Characteristic(), info = new Characteristic();
  info.info = 'BME3201 BLE/v1; emg=1000x6; imu=100x3; MIN_MTU=185; BENCH_ONLY';
  let sequence = 0, boot = 1234;
  const emit = (type: number, body: Uint8Array) => notifications(type, body, sequence++, boot, 185).forEach(p => tx.emit(p));
  const text = (s: string) => emit(3, new TextEncoder().encode(s));
  const device = new EventTarget() as BleDevice; Object.assign(device, { id: 'selected', name: 'BME3201-A1B2C3' });
  const server: BleGatt = {
    connected: false, async connect() { this.connected = true; return this; }, disconnect() { this.connected = false; },
    async getPrimaryService(uuid) { assert.equal(uuid, bleService); return { async getCharacteristic(id) {
      const c = ({ [bleTx]: tx, [bleRx]: rx, [bleInfo]: info })[id]; if (!c) throw new Error('Unknown characteristic'); return c;
    } }; },
  };
  device.gatt = server;
  const commands: string[] = [];
  rx.onWrite = bytes => {
    const command = new TextDecoder().decode(bytes); commands.push(command);
    if (command === 'S') text(`# BLE_SESSION boot=${boot} mtu=185 protocol=1 emg_sps=1000 imu_hz=100 mode=T BENCH_ONLY\n`);
    else text(`# MODE ${command} READY; adc_sps=1000; active_mask=63; BENCH_ONLY\n`);
  };
  return { device, server, tx, rx, info, emit, text, commands,
    api: { async requestDevice(options: unknown) { assert.deepEqual(options, { filters: [{ services: [bleService] }] }); return device; } },
    reboot() { boot++; sequence = 0; emit(2, imuBody()); },
    drop() { server.connected = false; device.dispatchEvent(new Event('gattserverdisconnected')); },
  };
}

test('Web Bluetooth explicitly selects service, checks firmware, waits for session and mode acknowledgement, cleans listeners', async () => {
  const m = mockBle(), transport = new WebBluetoothTransport(() => m.api), states: boolean[] = [], lines: string[] = [];
  await transport.connect({ state: ok => states.push(ok), bytes: b => lines.push(new TextDecoder().decode(b)) });
  assert.deepEqual(states, [true]); assert.deepEqual(m.commands, ['S']);
  assert.deepEqual(transport.metadata, { kind: 'ble', protocol: 'bme3201-ble/v1', bootId: 1234 });
  m.emit(1, emgBody()); assert.ok(lines.some(l => l.startsWith('E,5,100,')));
  await transport.send('N'); assert.equal(m.commands.at(-1), 'N'); assert.ok(lines.some(l => l.startsWith('# MODE N READY')));
  await transport.disconnect(); const count = lines.length;
  m.emit(2, imuBody()); assert.equal(lines.length, count); assert.equal(m.server.connected, false);
});

test('BLE unexpected disconnect/reboot cannot feed a second clock into an active acquisition', async () => {
  for (const reboot of [false, true]) {
    const m = mockBle(), transport = new WebBluetoothTransport(() => m.api), states: boolean[] = [], lines: string[] = [];
    await transport.connect({ state: ok => states.push(ok), bytes: b => lines.push(new TextDecoder().decode(b)) });
    if (reboot) m.reboot(); else m.drop();
    assert.deepEqual(states, [true, false]); const count = lines.length;
    m.emit(1, emgBody()); assert.equal(lines.length, count);
    await assert.rejects(transport.send('T')); await transport.disconnect();
  }
});

test('BLE startup failure closes GATT; cancelled chooser never opens a device', async () => {
  const m = mockBle(); m.info.info = 'wrong firmware';
  await assert.rejects(new WebBluetoothTransport(() => m.api).connect({ state() {}, bytes() {} }), /Unsupported/);
  assert.equal(m.server.connected, false);
  let resolve!: (d: BleDevice) => void;
  const t = new WebBluetoothTransport(() => ({ requestDevice: () => new Promise(r => { resolve = r; }) }));
  const pending = t.connect({ state() {}, bytes() {} }); await t.disconnect(); resolve(m.device);
  await assert.rejects(pending, /cancelled/); assert.equal(m.server.connected, false);
});

test('BLE cancellation also closes a GATT connection that completes after disconnect', async () => {
  const m = mockBle(); let finish!: () => void;
  m.server.connect = () => new Promise(resolve => { finish = () => { m.server.connected = true; resolve(m.server); }; });
  const transport = new WebBluetoothTransport(() => m.api);
  const pending = transport.connect({ state() {}, bytes() {} });
  await Promise.resolve(); await transport.disconnect(); finish();
  await assert.rejects(pending, /cancelled/); assert.equal(m.server.connected, false);
});

test('BLE Workstation recording retains native timing, raw samples, boot metadata and gaps in the existing JSON schema', async () => {
  const m = mockBle(), station = new Workstation();
  await station.connect(new WebBluetoothTransport(() => m.api));
  const feed = (seq: number) => {
    const line = parseSerialLine(syntheticPacket(seq, seq * 10000, [identity, identity, identity], [identity, identity, identity], defaultIntrinsics));
    if (line.kind !== 'imu') throw new Error('No synthetic packet');
    const p = imuBody(seq, seq * 10000), d = new DataView(p.buffer);
    Object.values(line.packet.readings).forEach((r, i) => [...r.accel, ...r.gyro].forEach((v, axis) => d.setInt16(9 + (i * 6 + axis) * 2, Math.round(v * (axis < 3 ? 16384 : 65.5)), true)));
    m.emit(2, p);
  };
  feed(0); station.mode = 'seated-N'; station.beginCapture('reference');
  for (let i = 1; i <= 301; i++) feed(i);
  assert.ok(station.reference); station.startRecording();
  feed(302); m.emit(1, emgBody(500, 3020000)); feed(303); feed(305); // explicit skipped native IMU
  const trial = station.makeTrial('synthetic', 'BLE transport test');
  assert.equal(trial.origin, 'ble'); assert.equal(trial.acquisition?.transport?.bootId, 1234);
  assert.equal(trial.record.samples.length, 3);
  assert.equal(trial.acquisition?.imu[0].startUs, 3020000);
  assert.equal(trial.acquisition?.emg[0].deviceUs, 3020000);
  assert.equal(trial.acquisition?.emg[0].channelCounts?.[0][0], -0x800000);
  assert.ok(station.counters.skipped > 0);
  assert.ok(alignEmg(trial.acquisition!).some(r => r.dt !== null));
  const decoded = decodeTrial(JSON.parse(encodeTrial(trial.record, trial)));
  assert.deepEqual(decoded.metadata.acquisition?.transport, trial.acquisition?.transport);
  m.drop(); assert.ok(station.recording?.interrupted); assert.equal(station.reference, undefined);
  await station.disconnect();
});

test('Electron BLE chooser filters devices, requires explicit choice and resolves callbacks exactly once', async () => {
  let options: { buttons: string[] } | undefined, callbackCount = 0, selected = '';
  const chooser = createBluetoothSelection(async (o: { buttons: string[] }) => { options = o; return { response: 0 }; }, { initialDelay: 1, timeout: 1000 });
  chooser.update([{ deviceId: 'other', deviceName: 'Headphones' }, { deviceId: 'mine', deviceName: 'BME3201-A1B2C3' }], (id: string) => { callbackCount++; selected = id; });
  chooser.update([{ deviceId: 'mine', deviceName: 'BME3201-A1B2C3' }], () => assert.fail('Changed callback'));
  await new Promise(r => setTimeout(r, 15));
  assert.equal(selected, 'mine'); assert.equal(callbackCount, 1); assert.equal(options?.buttons.length, 3);
  chooser.cancel(); assert.equal(callbackCount, 1);
  const cancel = createBluetoothSelection(async () => assert.fail('Must not show'), { initialDelay: 100 });
  cancel.update([], (id: string) => { assert.equal(id, ''); callbackCount++; }); cancel.cancel();
  assert.equal(callbackCount, 2);
});

test('Electron BLE discovery waits for a delayed scan-response name before showing the chooser', async () => {
  let shown=0,selected='';
  const chooser=createBluetoothSelection(async (options:{buttons:string[]})=>{shown++;assert.match(options.buttons[0],/BME3201/);return {response:0};},{initialDelay:1,timeout:1000});
  chooser.update([], (id:string)=>{selected=id;});
  await new Promise(r=>setTimeout(r,10));assert.equal(shown,0);
  chooser.update([{deviceId:'mine',deviceName:'BME3201-A1B2C3'}],()=>assert.fail('Changed callback'));
  await new Promise(r=>setTimeout(r,275));assert.equal(shown,1);assert.equal(selected,'mine');
});
