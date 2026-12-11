import { segmentIds } from '../pose/PoseSource.ts';

export const bleService = 'b3e32010-7e2b-4fea-9732-5b084195c86f';
export const bleTx = 'b3e32011-7e2b-4fea-9732-5b084195c86f';
export const bleRx = 'b3e32012-7e2b-4fea-9732-5b084195c86f';
export const bleInfo = 'b3e32013-7e2b-4fea-9732-5b084195c86f';
export const bleHeader = 14;

export function bleCrc(data: Uint8Array): number {
  let crc = 0xffff;
  for (const value of data) {
    crc ^= value << 8;
    for (let i = 0; i < 8; i++) crc = ((crc & 0x8000) ? (crc << 1) ^ 0x1021 : crc << 1) & 0xffff;
  }
  return crc;
}

function packetLine(type: number, body: Uint8Array): string {
  const d = new DataView(body.buffer, body.byteOffset, body.byteLength);
  if (type === 4) {
    const records: string[] = [];
    for (let offset = 0; offset < body.length;) {
      if (offset + 3 > body.length || ![1, 2].includes(body[offset])) throw new Error('Invalid BLE bundle');
      const kind = body[offset], length = d.getUint16(offset + 1, true); offset += 3;
      if (!length || offset + length > body.length) throw new Error('Incomplete BLE bundle');
      records.push(packetLine(kind, body.subarray(offset, offset + length))); offset += length;
    }
    if (!records.length) throw new Error('Empty BLE bundle');
    return records.join('');
  }
  if (type === 1) {
    if (body.length < 19) throw new Error('Incomplete EMG header');
    const count = d.getUint8(18), mask = d.getUint8(17), mode = String.fromCharCode(d.getUint8(16));
    if (mask !== 63 || !'TNE'.includes(mode) || count < 1 || count > 10 || body.length !== 19 + count * 18) throw new Error('Invalid BLE EMG payload');
    const counts = Array.from({ length: count * 6 }, (_, i) => {
      const at = 19 + i * 3;
      const v = d.getUint8(at) | d.getUint8(at + 1) << 8 | d.getUint8(at + 2) << 16;
      return v & 0x800000 ? v - 0x1000000 : v;
    });
    return ['E', d.getUint32(0, true), d.getUint32(4, true), d.getUint32(8, true), d.getUint32(12, true), mode, mask, count, ...counts].join(',') + '\n';
  }
  if (type === 2) {
    if (body.length !== 45 || body[8] > 7) throw new Error('Invalid BLE IMU payload');
    const mask = body[8];
    const values = segmentIds.flatMap((_, sensor) => Array.from({ length: 6 }, (_, axis) =>
      mask & (1 << sensor) ? (d.getInt16(9 + (sensor * 6 + axis) * 2, true) / (axis < 3 ? 16384 : 65.5)).toFixed(6) : 'nan'));
    return ['I', d.getUint32(0, true), d.getUint32(4, true), mask, ...values].join(',') + '\n';
  }
  if (type === 3) {
    const text = new TextDecoder('utf-8', { fatal: true }).decode(body);
    if (!text.startsWith('#') || text.includes('\0') || text.includes('\r')) throw new Error('Invalid BLE diagnostic');
    return text.endsWith('\n') ? text : text + '\n';
  }
  throw new Error('Unknown BLE message type');
}

/** Reassembly is bounded and transport-only. Native sample times/indices are never changed.
 * Missing, duplicate, overlapped or reordered fragments never become fabricated samples. */
export function createBleDecoder(consume: (line: string, bootId: number) => void, invalid: () => void) {
  let pending: { boot: number; sequence: number; type: number; body: Uint8Array; offset: number } | undefined;
  let last: { boot: number; sequence: number } | undefined;
  const reject = () => { pending = undefined; invalid(); };
  return {
    reset() { pending = undefined; last = undefined; },
    push(bytes: Uint8Array) {
      if (bytes.length <= bleHeader || bytes.length > 244) { reject(); return; }
      const d = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
      const type = bytes[2], boot = d.getUint32(4, true), sequence = d.getUint16(8, true);
      const length = d.getUint16(10, true), offset = d.getUint16(12, true);
      const data = bytes.subarray(bleHeader);
      if (bytes[0] !== 0xb3 || bytes[1] !== 1 || bytes[3] !== 0 || ![1, 2, 3, 4].includes(type) ||
          length < 3 || length > 512 || offset + data.length > length) { reject(); return; }
      if (offset === 0) {
        if (last?.boot === boot) {
          if (sequence === last.sequence) return; // complete-packet duplicate
        }
        if (pending) invalid();
        pending = { boot, sequence, type, body: new Uint8Array(length), offset: 0 };
      }
      if (!pending || pending.boot !== boot || pending.sequence !== sequence || pending.type !== type ||
          pending.body.length !== length || pending.offset !== offset) { reject(); return; }
      pending.body.set(data, offset); pending.offset += data.length;
      if (pending.offset !== length) return;
      const full = pending.body, expected = full[length - 2] | full[length - 1] << 8;
      pending = undefined;
      if (bleCrc(full.subarray(0, -2)) !== expected) { invalid(); return; }
      let line: string;
      try { line = packetLine(type, full.subarray(0, -2)); } catch { invalid(); return; }
      last = { boot, sequence };
      consume(line, boot);
    },
  };
}
