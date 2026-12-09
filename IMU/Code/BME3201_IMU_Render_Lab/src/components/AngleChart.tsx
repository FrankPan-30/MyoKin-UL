import { memo, useMemo } from 'react';
import { angleKeys, angleStyle, type AnglePoint, type AngleKey } from '../imu/imuAssessment.ts';
import { rotationRuns, rotationStyle, type RotationPoint } from '../imu/forearmRotation.ts';

const layout = { w: 880, h: 160, x: 48, y: 11, plotW: 817, plotH: 117 };
const ticks = [-30, 0, 30, 60, 90, 120, 150, 180];
const y = (degrees: number) => layout.y + (180 - degrees) / 210 * layout.plotH;

function Trace({ points, start, end, highlight }: {
  points: readonly AnglePoint[]; start: number; end: number; highlight: AngleKey | null;
}) {
  const paths = useMemo(() => angleKeys.map((key) => {
    let drawing = false;
    let previous = -Infinity;
    let path = '';
    const spacing = Math.max(1, Math.floor(points.length / (layout.plotW * 2)));
    points.forEach(({ t, angles }, index) => {
      const value = angles[key];
      if (value === null || t - previous > .21) drawing = false;
      previous = t;
      if (value === null || (index % spacing && index !== points.length - 1 && drawing)) return;
      const px = layout.x + (t - start) / (end - start) * layout.plotW;
      path += (drawing ? 'L' : 'M') + px.toFixed(2) + ' ' + y(value).toFixed(2);
      drawing = true;
    });
    return path;
  }), [points, start, end]);
  return angleKeys.map((key, i) => <path key={key} d={paths[i]} stroke={angleStyle[key].color} fill="none"
    strokeWidth={highlight === key ? 3.2 : 2.1} opacity={!highlight || highlight === key ? 1 : .28}
    vectorEffect="non-scaling-stroke" />);
}

const MemoTrace = memo(Trace);
export default function AngleChart({ points, rotations = [], start, end, cursor, highlight, seek }: {
  points: readonly AnglePoint[]; rotations?: readonly RotationPoint[]; start: number; end: number; cursor?: number; highlight: AngleKey | null; seek?: (t: number) => void;
}) {
  const last = Math.max(start + .01, end);
  const x = (time: number) => layout.x + (time - start) / (last - start) * layout.plotW;
  const t = Array.from({ length: 9 }, (_, i) => start + (last - start) * i / 8);
  const ry = (value: number) => 180 + (180 - value) / 360 * 54;
  const rotationPath = useMemo(() => rotationRuns(rotations).map((run) => {
    const step = Math.max(1, Math.floor(run.length / (layout.plotW * 2)));
    return run.filter((_, i) => i % step === 0 || i === run.length - 1).map((p, i) =>
      (i ? 'L' : 'M') + (layout.x + (p.t - start) / (last - start) * layout.plotW).toFixed(2) + ' ' + ry(p.rotation!).toFixed(2)).join('');
  }).join(''), [rotations, start, last]);
  return <svg className="angle-chart with-rotation" viewBox={'0 0 ' + layout.w + ' 260'} role="img" aria-label="Joint angles and estimated forearm rotation in degrees over shared device time"
    onClick={seek && ((event) => {
      const bounds = event.currentTarget.getBoundingClientRect();
      const fraction = ((event.clientX - bounds.left) / bounds.width * layout.w - layout.x) / layout.plotW;
      seek(start + (last - start) * Math.max(0, Math.min(1, fraction)));
    })}>
    <defs><clipPath id="plot"><rect x={layout.x} y={layout.y} width={layout.plotW} height={layout.plotH} /></clipPath>
      <clipPath id="rotation-plot"><rect x={layout.x} y={180} width={layout.plotW} height={54} /></clipPath></defs>
    {ticks.map((value) => <g key={value}><line className={value === 0 ? 'zero' : ''} x1={layout.x} x2={layout.x + layout.plotW} y1={y(value)} y2={y(value)} />
      <text x={layout.x - 8} y={y(value) + 4} textAnchor="end">{value}°</text></g>)}
    {t.map((value, i) => <g key={i}><line x1={x(value)} x2={x(value)} y1={layout.y} y2={layout.y + layout.plotH} />
      <text x={x(value)} y="145" textAnchor="middle">{value.toFixed(1)}s</text></g>)}
    <g clipPath="url(#plot)">
      <MemoTrace points={points} start={start} end={last} highlight={highlight} />
      {cursor !== undefined && <line className="playhead" x1={x(cursor)} x2={x(cursor)} y1={layout.y} y2={layout.y + layout.plotH} />}
    </g>
    <text x={layout.x} y={168} style={{ fill: rotationStyle.color }}>Forearm rotation · estimated, relative to reference</text>
    {[-180, 0, 180].map((value) => <g key={value}>
      <line className={value === 0 ? 'zero' : ''} x1={layout.x} x2={layout.x + layout.plotW} y1={ry(value)} y2={ry(value)} />
      <text x={layout.x - 8} y={ry(value) + 4} textAnchor="end">{value}°</text>
    </g>)}
    {t.map((value, i) => <g key={i}><line x1={x(value)} x2={x(value)} y1={180} y2={234} />
      <text x={x(value)} y={252} textAnchor="middle">{value.toFixed(1)}s</text></g>)}
    <g clipPath="url(#rotation-plot)">
      <path d={rotationPath} stroke={rotationStyle.color} strokeWidth={2} vectorEffect="non-scaling-stroke" fill="none" />
      {cursor !== undefined && <line className="playhead" x1={x(cursor)} x2={x(cursor)} y1={180} y2={234} />}
    </g>
  </svg>;
}
