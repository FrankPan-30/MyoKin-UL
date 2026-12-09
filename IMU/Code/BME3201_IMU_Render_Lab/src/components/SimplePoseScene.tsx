import { Html, Line, OrbitControls } from '@react-three/drei';
import { Canvas, useThree } from '@react-three/fiber';
import { Component, useLayoutEffect, useMemo, type ReactNode } from 'react';
import { DoubleSide, Quaternion, Vector3 } from 'three';
import type { Orientations, Side } from '../pose/PoseSource.ts';
import type { JointAngles } from '../pose/jointAngles.ts';
import { armDimensions as size } from '../pose/poseConfig.ts';
import {
  add, dot, identity, neutralPose, rotate, scale, sideSign, toThreeQuaternion, toThreeVector, type Vec3,
} from '../pose/poseMath.ts';
import { cross, unit } from '../imu/fusion.ts';
import { angleStyle, type AngleKey } from '../imu/imuAssessment.ts';

export type View = 'Front' | 'Side' | 'Top' | 'Orbit';
type Geometry = { trunk: Vec3; shoulder: Vec3; elbow: Vec3; wrist: Vec3 };
const startDown: Vec3 = [0, 0, -1];
const worldUp: Vec3 = [0, 0, 1];
const joint = '#b0c5e2';

function Camera({ view, side }: { view: View; side: Side }) {
  const camera = useThree((state) => state.camera);
  const invalidate = useThree((state) => state.invalidate);
  useLayoutEffect(() => {
    const s = sideSign(side);
    const positions: Record<View, Vec3> = {
      Front: [2.9, .62, 0], Side: [0, .63, -s * 2.9], Top: [0, 3, .002], Orbit: [-1.42, .80, -s * 2.22],
    };
    camera.position.set(...positions[view]);
    camera.lookAt(.08, -.06, 0);
    invalidate();
  }, [view, side, camera, invalidate]);
  return <OrbitControls makeDefault target={[.08, -.06, 0]} enableRotate={view === 'Orbit'} enablePan={view === 'Orbit'}
    enableDamping={false} minDistance={1.1} maxDistance={5} />;
}

function Link({ from, to, radius, color }: { from: Vec3; to: Vec3; radius: number; color: string }) {
  const a = new Vector3(...toThreeVector(from));
  const b = new Vector3(...toThreeVector(to));
  const difference = b.clone().sub(a);
  const mid = a.addScaledVector(difference, .5);
  const q = new Quaternion().setFromUnitVectors(new Vector3(0, 1, 0), difference.clone().normalize());
  return <mesh position={mid} quaternion={q}>
    <capsuleGeometry args={[radius, Math.max(.01, difference.length() - 1.4 * radius), 8, 16]} />
    <meshStandardMaterial color={color} roughness={.55} metalness={.14} />
  </mesh>;
}

function Joint({ at, radius = .065 }: { at: Vec3; radius?: number }) {
  return <mesh position={toThreeVector(at)}><sphereGeometry args={[radius, 24, 16]} />
    <meshStandardMaterial color={joint} roughness={.56} metalness={.18} /></mesh>;
}

function AngleArc({ angleKey, center, first, tangent, radius, degrees, highlight }: {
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

function Skeleton({ pose, side, angles, deskZ, highlight }: {
  pose: Orientations; side: Side; angles: JointAngles; deskZ: number; highlight: AngleKey | null;
}) {
  const q = pose.trunk ?? identity;
  const upper = pose.upperArm ?? identity;
  const fore = pose.forearm ?? neutralPose.forearm;
  const s = sideSign(side);
  const model: Geometry = {
    trunk: rotate(q, [0, 0, -.43]),
    shoulder: rotate(q, [0, s * size.shoulderLateral, size.shoulderHeight]),
    elbow: [0, 0, 0],
    wrist: [0, 0, 0],
  };
  const u = rotate(upper, startDown);
  const f = rotate(fore, startDown);
  model.elbow = add(model.shoulder, scale(u, size.upperArm));
  model.wrist = add(model.elbow, scale(f, size.upperArm * size.forearmRatio));
  const up = rotate(q, worldUp);
  const tiltTangent = unit([up[0], up[1], 0]) ?? [1, 0, 0];
  const elbowTangent = unit(add(f, scale(u, -dot(u, f)))) ?? unit(cross(u, [0, 1, 0])) ?? [1, 0, 0];
  const arc = (key: AngleKey, center: Vec3, first: Vec3, tangent: Vec3, radius: number) => angles[key] !== null
    ? <AngleArc angleKey={key} center={center} first={first} tangent={tangent} radius={radius} degrees={angles[key]} highlight={highlight} /> : null;
  return <>
    <ambientLight intensity={1.55} />
    <directionalLight position={[1.7, 4, 3]} color="#e0edff" intensity={3.1} />
    <directionalLight position={[-2, 1, -2]} color="#6288ed" intensity={1.2} />
    <gridHelper args={[8, 40, '#485774', '#233450']} position={[0, -.62, 0]} />
    <mesh position={toThreeVector([.6, s * .32, deskZ - .09])} rotation={[-Math.PI / 2, 0, 0]}>
      <planeGeometry args={[.87, .94]} />
      <meshBasicMaterial color="#3c679b" transparent opacity={.13} side={DoubleSide} depthWrite={false} />
    </mesh>
    {pose.trunk && <>
      <mesh quaternion={toThreeQuaternion(q)}><capsuleGeometry args={[.17, .65, 12, 24]} />
        <meshStandardMaterial color="#7892b9" roughness={.6} metalness={.07} /></mesh>
      <Link from={rotate(q, [0, 0, size.shoulderHeight])} to={model.shoulder} radius={.047} color="#8fa8cb" />
      {arc('trunkTilt', model.trunk, worldUp, tiltTangent, .23)}
    </>}
    {pose.upperArm && <>
      <Link from={model.shoulder} to={model.elbow} radius={size.upperRadius} color="#93afd5" />
      <Joint at={model.shoulder} radius={.082} />
      {arc('abduction', model.shoulder, rotate(q, startDown), rotate(q, [0, s, 0]), .3)}
      {arc('flexion', model.shoulder, rotate(q, startDown), rotate(q, [1, 0, 0]), .21)}
    </>}
    {pose.forearm && <>
      <Link from={model.elbow} to={model.wrist} radius={size.forearmRadius} color="#a4bee0" />
      <Joint at={model.elbow} />
      <Joint at={model.wrist} radius={.047} />
    </>}
    {pose.upperArm && pose.forearm && arc('elbow', model.elbow, u, elbowTangent, .215)}
    <group position={toThreeVector([-.28, 0, -.61])}><axesHelper args={[.18]} /></group>
  </>;
}

class SceneBoundary extends Component<{ children: ReactNode }, { failed: boolean }> {
  state = { failed: false };
  static getDerivedStateFromError() { return { failed: true }; }
  render() { return this.state.failed ? <div className="scene-fallback">3D rendering requires WebGL.</div> : this.props.children; }
}

export default function PoseScene({ pose, side, angles, deskZ, view, highlight }: {
  pose: Orientations; side: Side; angles: JointAngles; deskZ: number; view: View; highlight: AngleKey | null;
}) {
  const contents = useMemo(() => <Skeleton pose={pose} side={side} angles={angles} deskZ={deskZ} highlight={highlight} />,
    [pose, side, angles, deskZ, highlight]);
  return <SceneBoundary>
    <Canvas aria-label="Upper-limb pose with joint angle arcs" frameloop="demand" dpr={[1, 1.65]} camera={{ fov: 36, near: .05, far: 50 }}>
      <color attach="background" args={['#0d1b34']} />
      <fog attach="fog" args={['#0d1b34', 3.3, 8]} />
      <Camera view={view} side={side} />
      {contents}
    </Canvas>
  </SceneBoundary>;
}
