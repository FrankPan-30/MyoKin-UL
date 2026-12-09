import { Html, Line } from '@react-three/drei';
import { DoubleSide } from 'three';
import { add, scale, toThreeVector, type Vec3 } from '../pose/poseMath.ts';
import { angleStyle, type AngleKey } from '../imu/imuAssessment.ts';

export default function AngleArc({ angleKey, center, first, tangent, radius, degrees, highlight }: {
  angleKey: AngleKey; center: Vec3; first: Vec3; tangent: Vec3; radius: number; degrees: number; highlight: AngleKey | null;
}) {
  const color = angleStyle[angleKey].color;
  const selected = highlight === angleKey;
  const emphasis = highlight === null || selected;
  const count = 28;
  const radians = Math.abs(degrees) < .2 ? .2 * Math.PI / 180 : degrees * Math.PI / 180;
  const direction = (r: number) => add(scale(first, Math.cos(r)), scale(tangent, Math.sin(r)));
  const anchor = (r: number, rad = radius) => toThreeVector(add(center, scale(direction(r), rad)));
  const points = Array.from({ length: count + 1 }, (_, i) => anchor(radians * i / count));
  const vertices = new Float32Array(points.slice(1).flatMap((point, i) => [toThreeVector(center), points[i], point].flat()));
  const labelOffset = angleKey === 'abduction' ? .115 : angleKey === 'flexion' ? .046 : .033;
  const position = toThreeVector(add(center, add(
    scale(direction(radians / 2), radius + (angleKey === 'flexion' ? .05 : .10)),
    scale(tangent, labelOffset),
  )));
  return <group>
    <mesh>
      <bufferGeometry><bufferAttribute attach="attributes-position" args={[vertices, 3]} /></bufferGeometry>
      <meshBasicMaterial color={color} side={DoubleSide} transparent opacity={selected ? .25 : emphasis ? .13 : .045} depthWrite={false} />
    </mesh>
    <Line points={points} color={color} lineWidth={selected ? 3 : 1.8} transparent opacity={emphasis ? 1 : .32} />
    <Line points={[toThreeVector(center), points[0]]} color={color} lineWidth={1} transparent opacity={emphasis ? .62 : .22} />
    <Line points={[toThreeVector(center), points.at(-1)!]} color={color} lineWidth={1} transparent opacity={emphasis ? .62 : .22} />
    <Html position={position} center zIndexRange={[60, 20]} style={{ pointerEvents: 'none' }}>
      <span className="arc-label" style={{ borderColor: color, opacity: emphasis ? 1 : .43 }}>{degrees.toFixed(0)}°</span>
    </Html>
  </group>;
}
