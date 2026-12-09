import type { SignalRun } from './data.ts';

// Offline display only. No resampling, gap filling or changes to raw input.
// Same cookbook biquads and reflection / steady-state forward-reverse pass
// as the existing MATLAB review, tested against its saved RMS values.
function zeroPhase(x: number[], b: number[], a: number[], fs: number): number[] {
  const p = Math.min(x.length - 1, Math.round(2 * fs));
  const z = [...x.slice(1, p + 1).reverse().map(v => 2 * x[0] - v), ...x,
    ...x.slice(-p - 1, -1).reverse().map(v => 2 * x.at(-1)! - v)];
  const u = b[1] - a[1] * b[0], v = b[2] - a[2] * b[0];
  const zi0 = (u + v) / (1 + a[1] + a[2]), zi1 = v - a[2] * zi0;
  const pass = (values: number[]) => {
    let s0 = zi0 * values[0], s1 = zi1 * values[0];
    return values.map(value => { const y = b[0] * value + s0; s0 = b[1] * value - a[1] * y + s1; s1 = b[2] * value - a[2] * y; return y; });
  };
  return pass(pass(z).reverse()).reverse().slice(p, p + x.length);
}
export function filterEmg(x: number[], fs: number, hp = 30): number[] {
  if (fs <= 900 || x.length < 3 || x.some(v => !Number.isFinite(v))) throw new Error('Offline envelope requires finite samples above 900 SPS.');
  let y = x;
  for (const hz of [hp, 450]) for (const q of [.541196100146197, 1.306562964876377]) {
    const w = 2 * Math.PI * hz / fs, c = Math.cos(w), alpha = Math.sin(w) / (2 * q);
    const b = hz === hp ? [(1 + c) / 2, -(1 + c), (1 + c) / 2] : [(1 - c) / 2, 1 - c, (1 - c) / 2];
    const a = [1 + alpha, -2 * c, 1 - alpha], a0 = a[0];
    y = zeroPhase(y, b.map(v => v / a0), a.map(v => v / a0), fs);
  }
  for (let hz = 50; hz <= 450 && hz < fs / 2 - 2; hz += 50) {
    const gain = 1 / (1 + Math.tan(Math.PI * 4 / fs));
    y = zeroPhase(y, [gain, -2 * gain * Math.cos(2 * Math.PI * hz / fs), gain],
      [1, -2 * gain * Math.cos(2 * Math.PI * hz / fs), 2 * gain - 1], fs);
  }
  return y;
}
export function centredRms(x: number[], width: number): number[] {
  const n = Math.max(1, Math.round(width)), before = Math.floor(n / 2), after = n - before - 1;
  const sum = new Float64Array(x.length + 1);
  x.forEach((v, i) => { sum[i + 1] = sum[i] + v * v; });
  return x.map((_, i) => {
    const a = Math.max(0, i - before), b = Math.min(x.length, i + after + 1);
    return Math.sqrt(Math.max(0, (sum[b] - sum[a]) / (b - a)));
  });
}
export function envelopeChannels(run: SignalRun, hp = 30): (number | null)[][] {
  return Array.from({ length: 6 }, (_, ch) => {
    const output: (number | null)[] = run.rows.map(() => null);
    let start = 0;
    while (start < run.rows.length) {
      while (start < run.rows.length && run.rows[start].uv[ch] === null) start++;
      let end = start;while (end < run.rows.length && run.rows[end].uv[ch] !== null) end++;
      if (end - start >= 3 && run.fs > 900) {
        const values = run.rows.slice(start, end).map(r => r.uv[ch]!);
        const processed = centredRms(filterEmg(values, run.fs, hp), .25 * run.fs);
        processed.forEach((v, i) => { output[start + i] = v; });
      }
      start = end + 1;
    }
    return output;
  });
}
