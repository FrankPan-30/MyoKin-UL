import { baPhases, type BaPhase } from '../ba.ts';
import { segmentIds, type Side } from '../pose/PoseSource.ts';
import { object, readCalibration, readPoseRow, readSide, type PoseRecord, type PoseRow } from '../pose/poseRecord.ts';
import { forwardOffsets, neutralQuats, referenceModes, type ReferenceMode } from './reference.ts';
import { readAcquisition, type Acquisition } from './acquisition.ts';

export type PhaseEvent = { t: number; phase: BaPhase | 'MARK' };
export type TrialOrigin = 'serial' | 'ble' | 'virtual' | 'matlab-body' | 'matlab-fixture' | 'matlab-unverified' | 'import';
export type ImuTrial = {
  id: string;
  subject: string;
  created: string;
  notes: string;
  mode?: ReferenceMode;
  origin: TrialOrigin;
  events: PhaseEvent[];
  record: PoseRecord;
  assessment?: import('./imuAssessment.ts').ImuAssessment;
  acquisition?: Acquisition;
};
export type TrialMetadata = Pick<ImuTrial, 'subject' | 'notes' | 'mode' | 'events' | 'origin' | 'acquisition'>;
const origins: TrialOrigin[] = ['serial', 'ble', 'virtual', 'matlab-body', 'matlab-fixture', 'matlab-unverified', 'import'];

export function decodeTrial(value: unknown): { record: PoseRecord; metadata: TrialMetadata } {
  const raw = object(value);
  if (raw.schema !== 'motion-lab-imu/v1') throw new Error('Expected schema motion-lab-imu/v1');
  if (typeof raw.trialId !== 'string' || !raw.trialId.trim()) throw new Error('Expected a non-empty trialId');
  const side = readSide(raw.side);
  const calibration = readCalibration(raw.calibration);
  if (!Array.isArray(raw.samples) || !raw.samples.length) throw new Error('Expected at least one pose sample');
  let previous = -Infinity;
  const samples = raw.samples.map((input, index) => {
    try {
      const sample = readPoseRow(input);
      if (sample.t <= previous) throw new Error('timestamps must strictly increase');
      previous = sample.t;
      return sample;
    } catch (error) {
      throw new Error('Sample ' + (index + 1) + ' — ' + (error as Error).message);
    }
  });
  const record: PoseRecord = { trialId: raw.trialId, side, samples, calibration };
  if (!record.samples.some((row) => segmentIds.some((id) => row.q[id]))) throw new Error('No segment orientations in this trial');
  const meta = raw.imuLab === undefined ? {} : object(raw.imuLab);
  const events: PhaseEvent[] = [];
  if (meta.events !== undefined) {
    if (!Array.isArray(meta.events)) throw new Error('IMU Lab phase events must be an array');
    let last = -Infinity;
    for (const value of meta.events) {
      const event = object(value);
      if (typeof event.t !== 'number' || !Number.isFinite(event.t) || event.t < last ||
          event.t < record.samples[0].t || event.t > record.samples.at(-1)!.t ||
          (event.phase !== 'MARK' && !baPhases.includes(event.phase as BaPhase))) throw new Error('Invalid IMU Lab phase event');
      events.push({ t: event.t, phase: event.phase as PhaseEvent['phase'] });
      last = event.t;
    }
  }
  return { record, metadata: {
    subject: typeof meta.subject === 'string' ? meta.subject : '',
    notes: typeof meta.notes === 'string' ? meta.notes : '',
    mode: referenceModes.find((mode) => mode === meta.mode),
    origin: origins.find((origin) => origin === meta.origin) ?? 'import',
    events,
    acquisition: readAcquisition(meta.acquisition),
  } };
}

export function encodeTrial(record: PoseRecord, metadata?: TrialMetadata, trialId = record.trialId) {
  return JSON.stringify({ schema: 'motion-lab-imu/v1', ...record, trialId, ...(metadata && { imuLab: metadata }) });
}

// Firmware and writetable exports use unquoted numeric cells. Handle quoted cells too,
// including embedded delimiters, doubled quotes and CRLF, for spreadsheet round-trips.
export function csvRows(text: string): string[][] {
  const rows: string[][] = [];
  let row: string[] = [];
  let cell = '';
  let quoted = false;
  const input = text.replace(/^\uFEFF/, '');
  for (let i = 0; i < input.length; i++) {
    const c = input[i];
    if (c === '"') {
      if (quoted && input[i + 1] === '"') { cell += '"'; i++; }
      else quoted = !quoted;
    } else if (!quoted && (c === ',' || c === '\n' || c === '\r')) {
      row.push(cell.trim());
      cell = '';
      if (c !== ',') {
        if (row.some(Boolean)) rows.push(row);
        row = [];
        if (c === '\r' && input[i + 1] === '\n') i++;
      }
    } else cell += c;
  }
  if (quoted) throw new Error('Unterminated CSV quote');
  row.push(cell.trim());
  if (row.some(Boolean)) rows.push(row);
  return rows;
}

const num = (value: string | undefined) => !value || /^nan$/i.test(value) ? NaN : Number(value);
const empty = (value: string | undefined) => value === undefined || !value || /^nan$/i.test(value);

export function convertPoseCsv(text: string, trialId: string, side: Side): { record: PoseRecord; metadata: TrialMetadata } {
  const [header, ...data] = csvRows(text);
  if (!header || !data.length) throw new Error('CSV contains no pose rows');
  const columns = new Map(header.map((name, i) => [name.toLowerCase(), i]));
  const keys = segmentIds.map((_, i) => ['w', 'x', 'y', 'z'].map((suffix) => 'q' + (i + 1) + '_' + suffix));
  for (const key of ['time_s', ...keys.flat()]) {
    if (!columns.has(key)) throw new Error('CSV column missing: ' + key);
  }
  const fixtureCols = header.filter((name) => /^fixture_.*_deg$/i.test(name)).map((name) => columns.get(name.toLowerCase())!);
  const validCol = columns.get('body_valid');
  const hasBody = validCol !== undefined && data.some((row) => /^(1|true)$/i.test(row[validCol] ?? ''));
  const hasFixture = data.some((row) => fixtureCols.some((index) => Number.isFinite(num(row[index]))));
  const origin: TrialOrigin = hasBody ? 'matlab-body' : hasFixture ? 'matlab-fixture' : 'matlab-unverified';
  const events: PhaseEvent[] = [];
  let phase: BaPhase | undefined;
  let previous = -Infinity;
  const samples = data.map((row, index): PoseRow => {
    const t = num(row[columns.get('time_s')!]);
    const rowError = (message: string) => new Error('CSV row ' + (index + 2) + ' — ' + message);
    if (!Number.isFinite(t) || t <= previous) throw rowError('timestamps must be finite and strictly increasing');
    previous = t;
    const value = columns.has('phase') ? row[columns.get('phase')!] as BaPhase : undefined;
    if (value && value !== phase) {
      if (!baPhases.includes(value)) throw rowError('unknown phase ' + value);
      events.push({ t, phase: value });
    }
    phase = value;
    // SensorMetrics retains stale quaternions after invalidation. Preserve time without
    // presenting those rows as observed poses once the file declares a reference type.
    const valid = columns.has('pose_valid')
      ? /^(1|true)$/i.test(row[columns.get('pose_valid')!] ?? '')
      : hasBody ? /^(1|true)$/i.test(row[validCol!] ?? '')
        : hasFixture ? fixtureCols.some((column) => Number.isFinite(num(row[column]))) : true;
    const q = valid ? Object.fromEntries(segmentIds.flatMap((id, segment) => {
      const cells = keys[segment].map((key) => row[columns.get(key)!]);
      return cells.every(empty) ? [] : [[id, cells.map(num)]];
    })) : {};
    try { return readPoseRow({ t, q }); }
    catch (error) { throw rowError((error as Error).message); }
  });
  const calibration = { neutral: { ...neutralQuats, forearm: neutralQuats.trunk }, offsets: forwardOffsets };
  return decodeTrial({
    schema: 'motion-lab-imu/v1', trialId, side, samples, calibration,
    imuLab: { subject: '', notes: '', mode: 'forward-reach', events, origin },
  });
}

export function readVirtualCsv(text: string) {
  const raw = text.replace(/^\uFEFF/, '').split(/\r?\n/).map((line) => line.trim()).filter(Boolean);
  if (raw.some((line) => line.startsWith('I,'))) return raw.filter((line) => /^(I,|E,|#)/.test(line));
  const [header, ...rows] = csvRows(text);
  const channels = segmentIds.flatMap((_, i) => ['ax', 'ay', 'az', 'gx', 'gy', 'gz'].map((axis) => axis + (i + 1)));
  const columns = ['seq', 'startUs', 'mask', ...channels].map((name) =>
    header?.findIndex((column) => column.toLowerCase() === name.toLowerCase()) ?? -1);
  if (columns.includes(-1) || !rows.length) {
    throw new Error('Virtual serial CSV needs firmware I-lines or seq,startUs,mask,ax1…gz3 columns.');
  }
  return rows.map((row) => 'I,' + columns.map((i) => row[i]).join(','));
}

export function phaseAt(events: readonly PhaseEvent[], time: number): BaPhase | undefined {
  for (let i = events.length - 1; i >= 0; i--) {
    if (events[i].t <= time + 1e-8 && events[i].phase !== 'MARK') return events[i].phase as BaPhase;
  }
  return undefined;
}

export function phaseIntervals(events: readonly PhaseEvent[], end: number) {
  const phases = events.filter((event): event is { t: number; phase: BaPhase } => event.phase !== 'MARK' && event.t <= end);
  return phases.map(({ t, phase }, i) => ({ phase, start: t, end: phases[i + 1]?.t ?? end }));
}
