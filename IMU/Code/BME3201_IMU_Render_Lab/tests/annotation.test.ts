import { test } from 'node:test';
import assert from 'node:assert/strict';
import { annotationDocument, annotationsCsv, makeInterval, parseSignalRows, readAnnotations, splitSignalRuns, type SignalFile, type SignalRow } from '../src/annotation/data.ts';
import { centredRms, envelopeChannels, filterEmg } from '../src/annotation/processing.ts';

const rows = (n = 10): SignalRow[] => Array.from({ length: n }, (_, i) => ({ sourceTime: -.004 + i * .001,
  deviceUs: 4000000000 + i * 1000, segment: 0, adcIndex: 100 + i, mode: 'E', uv: [i, -i, null, null, null, i * 5] }));
const source = (): SignalFile => ({ name: 'synthetic-test.csv', sha256: 'a'.repeat(64), bytes: 500, samples: 10,
  kind: 'csv', synthetic: true, runs: splitSignalRuns(rows()) });

test('offline CSV keeps shared native device time, source offset, absent channels and input mode', () => {
  const csv = '\uFEFFtime_s,clock_segment,device_time_us,adc_index,mode,ch1_uV,ch6_uV\r\n-.004,0,4000000000,100,E,1,6\r\n-.003,0,4000001000,101,E,2,7\r\n';
  const parsed = parseSignalRows(csv), run = splitSignalRuns(parsed.rows)[0];
  assert.equal(parsed.kind, 'csv');assert.deepEqual(parsed.rows[0].uv, [1, null, null, null, null, 6]);
  assert.equal(run.start, -.004);assert.equal(run.end, -.003);assert.equal(run.fs, 1000);
  const aligned = csv.replaceAll('time_s', 'emg_time_s').replaceAll('device_time_us', 'emg_device_time_us');
  assert.deepEqual(parseSignalRows(aligned).rows, parsed.rows);
  assert.throws(() => parseSignalRows(csv.replace('4000001000', 'invalid')), /Row 3/);
});

test('clock restarts, dropped ADC samples and time gaps never become continuous label ranges', () => {
  const r = rows();r[5].adcIndex += 1;
  const runs = splitSignalRuns(r);assert.equal(runs.length, 3);
  assert.equal(runs[1].reason, 'Missing ADC samples');
  assert.throws(() => makeInterval(runs[0], runs[0].start, runs[2].end, 'TRIAL', 1), /continuous run/);
  const reboot = rows();reboot[5] = { ...reboot[5], segment: 1, deviceUs: 100, sourceTime: 0 };
  assert.ok(splitSignalRuns(reboot).some(run => run.reason === 'Clock segment changed'));
  const timed = rows();for (let i = 5; i < timed.length; i++) { timed[i].deviceUs += 10000;timed[i].sourceTime += .01; }
  assert.equal(splitSignalRuns(timed)[1].reason, 'Timestamp gap');
});

test('manual intervals snap to native samples and source-bound JSON round trips reject wrong files or edited timestamps', () => {
  const file = source(), run = file.runs[0];
  const first = makeInterval(run, -.0038, .0013, 'GRIP', 1, 'manual, note');
  assert.equal(first.startDeviceUs, 4000000000);assert.equal(first.endDeviceUs, 4000005000);
  assert.deepEqual(first.channels, [1, 2, 3, 4, 5, 6]);
  const second = makeInterval(run, .002, .005, 'TRIAL', 2);
  const json = annotationDocument(file, [first, second]);
  assert.deepEqual(readAnnotations(JSON.parse(JSON.stringify(json)), file), [first, second]);
  assert.throws(() => readAnnotations(json, { ...file, sha256: 'b'.repeat(64) }), /source file/);
  const corrupt = structuredClone(json);corrupt.intervals[0].startDeviceUs += 1000;
  assert.throws(() => readAnnotations(corrupt, file), /mismatch/);
  assert.match(annotationsCsv(file, [first]), /start_device_time_us/);
  assert.match(annotationsCsv(file, [first]), /"manual, note"/);
  assert.throws(() => makeInterval(run, .003, -.002, 'GRIP', 1), /increasing/);
});

test('offline envelope suppresses low frequency / line tones, preserves non-line energy and missing channels', () => {
  const fs = 1000, x = Array.from({ length: 6000 }, (_, i) => 100 * Math.sin(2 * Math.PI * 10 * i / fs)
    + 100 * Math.sin(2 * Math.PI * 80 * i / fs) + 2000 * Math.sin(2 * Math.PI * 50 * i / fs));
  const y = filterEmg(x, fs), amp = (hz: number) => {
    let re = 0, im = 0;for (let i = 1000; i < 5000; i++) { re += y[i] * Math.cos(2 * Math.PI * hz * i / fs);im -= y[i] * Math.sin(2 * Math.PI * hz * i / fs); }
    return 2 * Math.hypot(re, im) / 4000;
  };
  assert.ok(amp(10) < 1);assert.ok(amp(50) < .1);assert.ok(amp(80) > 95 && amp(80) < 102);
  assert.deepEqual(centredRms([1, 1, 1, 1], 2), [1, 1, 1, 1]);
  const run = splitSignalRuns(rows(20))[0], env = envelopeChannels(run);
  assert.ok(env[0].every(v => v !== null && Number.isFinite(v)));
  assert.ok(env[2].every(v => v === null));
  assert.throws(() => filterEmg(x, 800), /900 SPS/);
});
