import type { ImuPacket, EmgMode } from './protocol.ts';

export const countsToUv = (counts: number) => counts * 2.4e6 / (6 * 0x800000);
export const clippedEmg = (counts: number) => Math.abs(counts) >= .99 * 0x800000;
export type EmgBlock = {
  t: number; deviceUs: number; segment: number; hostRxMs: number;
  block: number; adcIndex: number; spanUs: number; mode: EmgMode; mask: number; counts: number[]; channelCounts?: number[][];
};
export type ImuObservation = ImuPacket & { t: number; deviceUs: number; segment: number; hostRxMs: number };
export type AcquisitionTransport = { kind: 'usb' | 'ble' | 'virtual'; protocol?: string; bootId?: number };
export type Acquisition = {
  schema: 'emg-imu-acquisition/v1'; clock: 'ESP32 micros';
  origin: { event: 'first-recorded-imu'; deviceUs: number; segment: number };
  timing: { emg: 'linear interpolation between first/last DRDY timestamps'; imu: 'I2C polling-start timestamp'; host: 'diagnostic arrival time only' };
  emg: EmgBlock[]; imu: ImuObservation[]; interrupted?: string;
  transport?: AcquisitionTransport;
};
export type EmgSample = { t: number; deviceUs: number; segment: number; counts: number; mode: EmgMode; adcIndex: number; channelCounts?: number[] };
export function emgSamples(blocks: readonly EmgBlock[]): EmgSample[] {
  return blocks.flatMap((block) => block.counts.map((counts, index) => {
    const offsetUs = block.counts.length > 1 ? block.spanUs * index / (block.counts.length - 1) : 0;
    return { t: block.t + offsetUs / 1e6, deviceUs: block.deviceUs + offsetUs,
      segment: block.segment, counts, mode: block.mode, adcIndex: (block.adcIndex + index) >>> 0,
      ...(block.channelCounts && { channelCounts: block.channelCounts.map(ch => ch[index]) }) };
  }));
}

export function exportEmgCsv(data: Acquisition) {
  const header = 'time_s,clock_segment,device_time_us,adc_index,mode,ch1_counts,ch1_uV,ch1_clipped,ch2_uV,ch3_uV,ch4_uV,ch5_uV,ch6_uV';
  return '\uFEFF' + [header, ...emgSamples(data.emg).map((s) =>
    [s.t, s.segment, s.deviceUs, s.adcIndex, s.mode, s.counts, countsToUv(s.counts), +clippedEmg(s.counts),
      ...[1, 2, 3, 4, 5].map(ch => s.channelCounts ? countsToUv(s.channelCounts[ch]) : '')].join(','))].join('\r\n') + '\r\n';
}

// Nearest physical IMU observation, never an extrapolated/duplicated pose.
// Signed dt is saved, unmatched rows remain blank. At 100 Hz, half a normal
// period is 5 ms. No matching is permitted across reboot/reconnect segments.
export function alignEmg(data: Acquisition, tolerance = .005001) {
  const imu = data.imu;
  let cursor = 0;
  return emgSamples(data.emg).map((sample) => {
    while (cursor + 1 < imu.length && imu[cursor + 1].t <= sample.t) cursor++;
    const candidates = [imu[cursor], imu[cursor + 1]].filter((row): row is ImuObservation =>
      Boolean(row) && row.segment === sample.segment && row.mask === 7 && Math.abs(row.t - sample.t) <= tolerance);
    const match = candidates.sort((a, b) => Math.abs(a.t - sample.t) - Math.abs(b.t - sample.t))[0];
    return { sample, imu: match, dt: match ? match.t - sample.t : null };
  });
}
export function exportAlignedCsv(data: Acquisition) {
  const header = 'emg_time_s,clock_segment,emg_device_time_us,adc_index,mode,ch1_uV,imu_time_s,imu_sequence,imu_valid_mask,imu_minus_emg_ms,matched,ch2_uV,ch3_uV,ch4_uV,ch5_uV,ch6_uV';
  return '\uFEFF' + [header, ...alignEmg(data).map(({ sample: s, imu, dt }) =>
    [s.t, s.segment, s.deviceUs, s.adcIndex, s.mode, countsToUv(s.counts), imu?.t ?? '', imu?.seq ?? '', imu?.mask ?? '', dt === null ? '' : dt * 1000, +Boolean(imu),
      ...[1, 2, 3, 4, 5].map(ch => s.channelCounts ? countsToUv(s.channelCounts[ch]) : '')].join(','))].join('\r\n') + '\r\n';
}

export function readAcquisition(value: unknown): Acquisition | undefined {
  if (value === undefined) return undefined;
  const d = value as Acquisition;
  if (!d || d.schema !== 'emg-imu-acquisition/v1' || d.clock !== 'ESP32 micros' ||
      !d.origin || d.origin.event !== 'first-recorded-imu' || !Number.isFinite(d.origin.deviceUs) ||
      !Number.isInteger(d.origin.segment) || !Array.isArray(d.emg) || !Array.isArray(d.imu) ||
      d.timing?.emg !== 'linear interpolation between first/last DRDY timestamps' ||
      d.timing?.imu !== 'I2C polling-start timestamp' || d.timing?.host !== 'diagnostic arrival time only' ||
      (d.interrupted !== undefined && typeof d.interrupted !== 'string')) throw new Error('Invalid EMG/IMU acquisition metadata');
  let last = -Infinity;
  if (d.transport && (!['usb', 'ble', 'virtual'].includes(d.transport.kind) ||
      (d.transport.protocol !== undefined && typeof d.transport.protocol !== 'string') ||
      (d.transport.bootId !== undefined && (!Number.isInteger(d.transport.bootId) || d.transport.bootId < 0 || d.transport.bootId > 0xffffffff)))) {
    throw new Error('Invalid acquisition transport metadata');
  }
  for (const b of d.emg) {
    if (!Number.isFinite(b.t) || b.t < last || !Number.isFinite(b.deviceUs) || !Number.isInteger(b.segment) ||
        !Number.isFinite(b.hostRxMs) || !Number.isInteger(b.block) || !Number.isInteger(b.adcIndex) ||
        ![1, 63].includes(b.mask) || !['T', 'N', 'E'].includes(b.mode) || !Number.isFinite(b.spanUs) || b.spanUs < 0 ||
        !Array.isArray(b.counts) || b.counts.length < 1 || b.counts.length > 10 ||
        b.counts.some((x) => !Number.isInteger(x) || x < -0x800000 || x > 0x7fffff)) throw new Error('Invalid recorded EMG block');
    last = b.t;
    if (b.mask === 63) {
      if (!Array.isArray(b.channelCounts) || b.channelCounts.length !== 6 ||
          b.channelCounts.some(ch => !Array.isArray(ch) || ch.length !== b.counts.length || ch.some(x => !Number.isInteger(x) || x < -0x800000 || x > 0x7fffff)) ||
          b.channelCounts[0].some((x, i) => x !== b.counts[i])) throw new Error('Invalid six-channel EMG payload');
    } else if (b.channelCounts !== undefined) throw new Error('Unexpected multi-channel payload on CH1-only block');
  }
  last = -Infinity;
  for (const p of d.imu) {
    if (!Number.isFinite(p.t) || p.t <= last || !Number.isFinite(p.deviceUs) || !Number.isInteger(p.segment) ||
        !Number.isFinite(p.hostRxMs) || !Number.isInteger(p.seq) || !Number.isInteger(p.startUs) || !Number.isInteger(p.mask) || p.mask < 0 || p.mask > 7) throw new Error('Invalid recorded IMU timestamps');
    last = p.t;
  }
  return d;
}
