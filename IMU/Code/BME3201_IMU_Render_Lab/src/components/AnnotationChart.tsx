import { useEffect, useRef, useState, type PointerEvent } from 'react';
import { nearestSample, type Interval, type SignalRun } from '../annotation/data.ts';

const left = 78, right = 18, lane = 91, top = 22, bottom = 34;
const height = top + 6 * lane + bottom;
const muscles = ['Biceps', 'Triceps', 'Anterior delt.', 'Middle delt.', 'Forearm flexor', 'Forearm extensor'];
export default function AnnotationChart({ run, values, view, selection, intervals, cursor, envelope, onCursor, onSelect }: {
  run: SignalRun; values: (number | null)[][]; view: [number, number]; selection: [number, number];
  intervals: Interval[]; cursor: number; envelope: boolean;
  onCursor: (time: number) => void; onSelect: (start: number, end: number) => void;
}) {
  const ref = useRef<HTMLCanvasElement>(null), anchor = useRef<number | null>(null);
  const [width, setWidth] = useState(900);
  useEffect(() => {
    const canvas = ref.current!;
    const observer = new ResizeObserver(([entry]) => setWidth(Math.max(300, entry.contentRect.width)));
    observer.observe(canvas);return () => observer.disconnect();
  }, []);
  useEffect(() => {
    const canvas = ref.current!, scale = window.devicePixelRatio || 1;
    canvas.width = Math.round(width * scale);canvas.height = Math.round(height * scale);
    const c = canvas.getContext('2d')!;c.scale(scale, scale);c.clearRect(0, 0, width, height);
    c.fillStyle = '#ffffff';c.fillRect(0, 0, width, height);c.font = '11px Segoe UI, sans-serif';
    const span = Math.max(view[1] - view[0], .000001), plotWidth = width - left - right;
    const px = (t: number) => left + (t - view[0]) / span * plotWidth;
    const start = Math.max(0, nearestSample(run, view[0]) - 1), end = Math.min(run.rows.length - 1, nearestSample(run, view[1]) + 1);
    for (let ch = 0; ch < 6; ch++) {
      const y = top + ch * lane;
      c.fillStyle = '#f4f7fb';c.fillRect(left, y, plotWidth, lane - 5);
      c.save();c.beginPath();c.rect(left, y, plotWidth, lane - 5);c.clip();
      for (const interval of intervals) {
        c.fillStyle = interval.label === 'REST' ? '#189c6522' : interval.label === 'ARTIFACT' ? '#db354a25' : '#1670df20';
        c.fillRect(px(interval.start), y, px(interval.end) - px(interval.start), lane - 5);
        if (ch === 0) { c.fillStyle = '#465b78';c.fillText(`${interval.repetition} · ${interval.label}`, px(interval.start) + 4, y + 12); }
      }
      if (envelope) {
        c.fillStyle = '#65748b18';
        c.fillRect(px(run.start), y, px(Math.min(run.end, run.start + 1)) - px(run.start), lane - 5);
        c.fillRect(px(Math.max(run.start, run.end - 1)), y, px(run.end) - px(Math.max(run.start, run.end - 1)), lane - 5);
      }
      if (selection[1] > selection[0]) { c.fillStyle = '#f4ae3138';c.fillRect(px(selection[0]), y, px(selection[1]) - px(selection[0]), lane - 5); }
      let min = envelope ? 0 : Infinity, max = -Infinity, valid = 0;
      for (let i = start; i <= end; i++) {
        const v = values[ch][i];
        if (v !== null) {
          valid++;
          if (!envelope || run.end - run.start <= 2 || (run.times[i] >= run.start + 1 && run.times[i] <= run.end - 1)) {
            min = Math.min(min, v);max = Math.max(max, v);
          }
        }
      }
      if (valid && !Number.isFinite(max)) for (let i = start; i <= end; i++) { const v = values[ch][i];if (v !== null) { min = Math.min(min, v);max = Math.max(max, v); } }
      if (valid) {
        const range = Math.max(max - min, 1), py = (v: number) => y + 18 + (1 - (v - min) / range) * (lane - 35);
        c.strokeStyle = '#096bd6';c.lineWidth = 1;c.beginPath();
        // Pixel buckets retain extrema instead of discarding spikes. Bucket
        // position is device time; never sample index or UART arrival order.
        let bucket = -1, low = Infinity, high = -Infinity;
        const points: { x: number; y: number }[][] = [[]];
        const flush = () => { if (bucket >= 0 && low !== Infinity) { c.moveTo(left + bucket, py(low));c.lineTo(left + bucket, py(high));points.at(-1)!.push({ x: left + bucket, y: py((low + high) / 2) }); } };
        for (let i = start; i <= end; i++) {
          const v = values[ch][i], b = Math.floor(px(run.times[i]) - left);
          if (b !== bucket || v === null) { flush();bucket = b;low = Infinity;high = -Infinity;if (v === null && points.at(-1)!.length) points.push([]); }
          if (v !== null) { low = Math.min(low, v);high = Math.max(high, v); }
        }
        flush();c.stroke();c.beginPath();
        for (const part of points) part.forEach((point, i) => { if (i) c.lineTo(point.x, point.y);else c.moveTo(point.x, point.y); });
        c.stroke();
        // Connect successive sample points only when sparse at this zoom.
        if (end - start < plotWidth * 2) {
          c.beginPath();let pen = false;
          for (let i = start; i <= end; i++) { const v = values[ch][i];if (v === null) { pen = false;continue; } if (pen) c.lineTo(px(run.times[i]), py(v));else c.moveTo(px(run.times[i]), py(v));pen = true; }c.stroke();
        }
        c.fillStyle = '#728097';c.fillText(max.toFixed(max >= 100 ? 0 : 1) + ' µV', left + 5, y + lane - 9);
      } else { c.fillStyle = '#7c8ba0';c.fillText('No channel data', left + 12, y + 45); }
      c.strokeStyle = '#bdcce0';c.lineWidth = 1;
      for (let k = 0; k <= 8; k++) { const x = left + k / 8 * plotWidth;c.beginPath();c.moveTo(x, y);c.lineTo(x, y + lane - 5);c.stroke(); }
      c.strokeStyle = '#b56f0b';
      for (const t of selection) { c.beginPath();c.moveTo(px(t), y);c.lineTo(px(t), y + lane - 5);c.stroke(); }
      c.setLineDash([3, 3]);c.strokeStyle = '#173d6c';c.beginPath();c.moveTo(px(cursor), y);c.lineTo(px(cursor), y + lane - 5);c.stroke();c.setLineDash([]);
      c.restore();
      c.fillStyle = '#172941';c.font = 'bold 12px Segoe UI, sans-serif';c.fillText('CH' + (ch + 1), 8, y + 24);
      c.font = '10px Segoe UI, sans-serif';c.fillStyle = '#64758e';
      const parts = muscles[ch].split(' ');parts.forEach((p, i) => c.fillText(p, 8, y + 42 + i * 12));
    }
    c.fillStyle = '#52637b';c.font = '11px Segoe UI, sans-serif';
    for (let k = 0; k <= 8; k++) { const t = view[0] + span * k / 8;c.textAlign = k === 8 ? 'right' : k === 0 ? 'left' : 'center';c.fillText(t.toFixed(span < 2 ? 3 : 2), left + k / 8 * plotWidth, height - 17); }
    c.textAlign = 'left';c.fillText('Device time (s)', left, 14);
  }, [run, values, view, selection, intervals, cursor, envelope, width]);
  function time(event: PointerEvent<HTMLCanvasElement>) {
    const rect = event.currentTarget.getBoundingClientRect();
    const fraction = Math.max(0, Math.min(1, (event.clientX - rect.left - left) / (rect.width - left - right)));
    return run.times[nearestSample(run, view[0] + fraction * (view[1] - view[0]))];
  }
  return <canvas ref={ref} className="annotation-canvas" style={{ height }} tabIndex={0}
    aria-label="Six EMG channels on a shared device time axis. Drag to select an interval."
    onPointerDown={event => { if (event.button !== 0) return;event.currentTarget.focus();event.currentTarget.setPointerCapture(event.pointerId);anchor.current = time(event);onCursor(anchor.current); }}
    onPointerMove={event => { if (anchor.current === null) return;const t = time(event);onCursor(t);onSelect(Math.min(anchor.current, t), Math.max(anchor.current, t)); }}
    onPointerUp={event => { if (anchor.current === null) return;const t = time(event);if (t !== anchor.current) onSelect(Math.min(anchor.current, t), Math.max(anchor.current, t));anchor.current = null;event.currentTarget.releasePointerCapture(event.pointerId); }}
    onPointerCancel={() => { anchor.current = null; }} />;
}
