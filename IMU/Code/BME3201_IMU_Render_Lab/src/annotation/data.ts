import { countsToUv, emgSamples, readAcquisition } from '../imu/acquisition.ts';
import { csvRows } from '../imu/trial.ts';

export type SignalRow = {
  sourceTime: number; deviceUs: number; segment: number; adcIndex: number;
  mode: 'T' | 'N' | 'E'; uv: (number | null)[];
};
export type SignalRun = {
  id: string; segment: number; mode: SignalRow['mode']; reason: string;
  rows: SignalRow[]; times: number[]; fs: number; start: number; end: number;
};
export type SignalFile = {
  name: string; sha256: string; bytes: number; runs: SignalRun[]; samples: number;
  kind: 'csv' | 'combined-json'; synthetic: boolean;
};
export const annotationLabels = ['TRIAL', 'REST', 'GRIP', 'REACH', 'LIFT_TRANSFER', 'RETURN', 'ARTIFACT', 'OTHER'] as const;
export type AnnotationLabel = typeof annotationLabels[number];
export type Interval = {
  id: string; runId: string; repetition: number; label: AnnotationLabel; note: string;
  start: number; end: number; startDeviceUs: number; endDeviceUs: number;
  startAdcIndex: number; endAdcIndex: number; segment: number;
  channels: [1, 2, 3, 4, 5, 6]; provenance: 'manual';
};
const fail = (message: string): never => { throw new Error(message); };
const number = (value: string | undefined, name: string): number => {
  if (value === undefined || !value.trim() || !Number.isFinite(Number(value))) return fail('Missing or invalid ' + name);
  return Number(value);
};
const integer = (value: number, name: string) => Number.isInteger(value) && value >= 0 ? value : fail('Invalid ' + name);
const median = (values: number[]) => {
  const sorted = [...values].sort((a, b) => a - b);return sorted[Math.floor(sorted.length / 2)];
};

export function parseSignalRows(content: string): { rows: SignalRow[]; kind: SignalFile['kind']; synthetic: boolean } {
  const text = content.replace(/^\uFEFF/, '').trim();
  if (text.startsWith('{')) {
    const raw = JSON.parse(text);
    if (raw.schema !== 'motion-lab-imu/v1') return fail('Import an EMG CSV or a combined Motion Lab JSON.');
    const acquisition = readAcquisition(raw.imuLab?.acquisition);
    if (!acquisition?.emg.length) return fail('This JSON contains no recorded EMG.');
    return { kind: 'combined-json', synthetic: raw.imuLab?.origin === 'virtual',
      rows: emgSamples(acquisition.emg).map(s => ({ sourceTime: s.t, deviceUs: s.deviceUs, segment: s.segment,
        adcIndex: s.adcIndex, mode: s.mode, uv: Array.from({ length: 6 }, (_, ch) =>
          ch === 0 ? countsToUv(s.counts) : s.channelCounts ? countsToUv(s.channelCounts[ch]) : null) })) };
  }
  const [header, ...data] = csvRows(text);
  if (!header) return fail('The file is empty.');
  const columns = new Map(header.map((name, i) => [name, i]));
  const aligned = columns.has('emg_device_time_us');
  const field = (row: string[], key: string) => row[columns.get(key) ?? -1];
  const rows = data.map((row, i): SignalRow => {
    try {
      const mode = field(row, 'mode');
      if (mode !== 'T' && mode !== 'N' && mode !== 'E') return fail('Expected mode T, N or E.');
      return { sourceTime: number(field(row, aligned ? 'emg_time_s' : 'time_s'), 'time_s'),
        deviceUs: number(field(row, aligned ? 'emg_device_time_us' : 'device_time_us'), 'device_time_us'),
        segment: integer(number(field(row, 'clock_segment'), 'clock_segment'), 'clock_segment'),
        adcIndex: integer(number(field(row, 'adc_index'), 'adc_index'), 'adc_index'), mode,
        uv: Array.from({ length: 6 }, (_, ch) => {
          const cell = field(row, `ch${ch + 1}_uV`);
          return cell === undefined || !cell.trim() ? null : number(cell, `CH${ch + 1}`);
        }) };
    } catch (error) { return fail('Row ' + (i + 2) + ': ' + (error as Error).message); }
  });
  if (!rows.length || !rows.some(row => row.uv.some(v => v !== null))) return fail('No EMG samples found.');
  return { rows, kind: 'csv', synthetic: false };
}

// Work only on native ESP32 times. Never sort/reorder acquisition rows or fill
// missing frames. Every discontinuity becomes a separate selectable run.
export function splitSignalRuns(rows: SignalRow[]): SignalRun[] {
  const dt = rows.slice(1).flatMap((r, i) => {
    const p = rows[i];return r.segment === p.segment && r.deviceUs > p.deviceUs && ((r.adcIndex - p.adcIndex) >>> 0) === 1
      ? [r.deviceUs - p.deviceUs] : [];
  });
  const nominal = dt.length ? median(dt) : 1000;
  const groups: { rows: SignalRow[]; reason: string }[] = [];
  for (const [i, row] of rows.entries()) {
    const previous = rows[i - 1];let reason = '';
    if (!previous) reason = 'Recording start';
    else if (row.segment !== previous.segment) reason = 'Clock segment changed';
    else if (row.deviceUs <= previous.deviceUs) reason = 'Device time restarted';
    else if (row.mode !== previous.mode) reason = 'Input mode changed';
    else if (((row.adcIndex - previous.adcIndex) >>> 0) !== 1) reason = 'Missing ADC samples';
    else if (row.deviceUs - previous.deviceUs > nominal * 2.5) reason = 'Timestamp gap';
    else if (Math.abs((row.sourceTime - previous.sourceTime) * 1e6 - (row.deviceUs - previous.deviceUs)) > Math.max(2, nominal * .1))
      reason = 'Export time discontinuity';
    if (reason) groups.push({ rows: [], reason });
    groups.at(-1)!.rows.push(row);
  }
  return groups.map((group, i) => {
    const first = group.rows[0];
    const times = group.rows.map(row => first.sourceTime + (row.deviceUs - first.deviceUs) / 1e6);
    return { id: 'run-' + i, segment: first.segment, mode: first.mode, reason: group.reason, rows: group.rows, times,
      fs: group.rows.length > 1 ? (group.rows.length - 1) * 1e6 / (group.rows.at(-1)!.deviceUs - first.deviceUs) : 0,
      start: times[0], end: times.at(-1)! };
  });
}

export function nearestSample(run: SignalRun, t: number): number {
  let lo = 0, hi = run.times.length - 1;
  while (lo < hi) { const mid = (lo + hi) >>> 1; if (run.times[mid] < t) lo = mid + 1; else hi = mid; }
  return lo > 0 && Math.abs(run.times[lo - 1] - t) <= Math.abs(run.times[lo] - t) ? lo - 1 : lo;
}
export function makeInterval(run: SignalRun, start: number, end: number, label: AnnotationLabel, repetition: number, note = '', id: string = crypto.randomUUID()): Interval {
  if (!Number.isFinite(start) || !Number.isFinite(end) || start < run.start - 1e-7 || end > run.end + 1e-7 || end <= start)
    return fail('Choose an increasing interval inside one continuous run.');
  if (!annotationLabels.includes(label) || !Number.isInteger(repetition) || repetition < 1) return fail('Choose a label and a positive repetition number.');
  const a = nearestSample(run, start), b = nearestSample(run, end);
  if (a >= b) return fail('Select at least two native samples.');
  return { id, runId: run.id, repetition, label, note, start: run.times[a], end: run.times[b],
    startDeviceUs: run.rows[a].deviceUs, endDeviceUs: run.rows[b].deviceUs,
    startAdcIndex: run.rows[a].adcIndex, endAdcIndex: run.rows[b].adcIndex, segment: run.segment,
    channels: [1, 2, 3, 4, 5, 6], provenance: 'manual' };
}
export function annotationDocument(file: SignalFile, intervals: Interval[]) {
  return { schema: 'emg-annotations/v1', source: { name: file.name, sha256: file.sha256, bytes: file.bytes, samples: file.samples },
    clock: 'ESP32 device timestamps', timeUnit: 's', channelScope: 'All six EMG channels',
    runs: file.runs.map(run => ({ id: run.id, clockSegment: run.segment, mode: run.mode, reason: run.reason,
      firstDeviceUs: run.rows[0].deviceUs, firstSourceTime_s: run.rows[0].sourceTime,
      lastDeviceUs: run.rows.at(-1)!.deviceUs, nativeRate_SPS: run.fs })),
    timingNotes: ['EMG device times may be interpolated between DRDY block endpoints.',
      'IMU times in combined sources are polling-start timestamps; no new EMG/IMU matching or resampling is performed.',
      'Manually selected bounds snap to native samples. Human selection accuracy is not native sampling precision.'],
    intervals };
}
export function readAnnotations(value: unknown, file: SignalFile): Interval[] {
  const doc = value as ReturnType<typeof annotationDocument>;
  if (!doc || doc.schema !== 'emg-annotations/v1' || doc.source?.sha256 !== file.sha256 || doc.source.bytes !== file.bytes || !Array.isArray(doc.intervals))
    return fail('These annotations do not belong to the loaded source file.');
  const ids = new Set<string>();
  return doc.intervals.map(interval => {
    const run = file.runs.find(run => run.id === interval.runId);
    if (!run || typeof interval.id !== 'string' || !interval.id || ids.has(interval.id) || typeof interval.note !== 'string' ||
      interval.provenance !== 'manual' || JSON.stringify(interval.channels) !== '[1,2,3,4,5,6]') return fail('Invalid annotation interval.');
    ids.add(interval.id);
    const checked = makeInterval(run, interval.start, interval.end, interval.label, interval.repetition, interval.note, interval.id);
    if (checked.segment !== interval.segment || Math.abs(checked.startDeviceUs - interval.startDeviceUs) > .01 ||
      Math.abs(checked.endDeviceUs - interval.endDeviceUs) > .01 || checked.startAdcIndex !== interval.startAdcIndex || checked.endAdcIndex !== interval.endAdcIndex)
      return fail('Annotation timestamp or clock segment mismatch.');
    return checked;
  });
}
export function annotationsCsv(file: SignalFile, intervals: Interval[]): string {
  const cell = (s: string | number) => '"' + String(s).replaceAll('"', '""') + '"';
  const header = ['source_sha256', 'run_id', 'clock_segment', 'repetition', 'label', 'start_time_s', 'end_time_s',
    'start_device_time_us', 'end_device_time_us', 'start_adc_index', 'end_adc_index', 'channels', 'provenance', 'note'];
  return '\uFEFF' + [header.join(','), ...intervals.map(i => [file.sha256, i.runId, i.segment, i.repetition, i.label, i.start, i.end,
    i.startDeviceUs, i.endDeviceUs, i.startAdcIndex, i.endAdcIndex, '1|2|3|4|5|6', i.provenance, i.note].map(cell).join(','))].join('\r\n');
}
