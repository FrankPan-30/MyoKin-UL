import { OrbitControls } from '@react-three/drei';
import { Canvas, useThree } from '@react-three/fiber';
import { Component, useEffect, useLayoutEffect, useMemo, useState, type ReactNode } from 'react';
import { ACESFilmicToneMapping, PMREMGenerator } from 'three';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { segmentIds, type Orientations, type Side, type Status } from '../pose/PoseSource.ts';
import type { JointAngles } from '../pose/jointAngles.ts';
import { add, dot, identity, rotate, scale, sideSign, type Vec3 } from '../pose/poseMath.ts';
import { cross, unit } from '../imu/fusion.ts';
import type { AngleKey } from '../imu/imuAssessment.ts';
import { sculptureJoints } from '../sculpture/rig.ts';
import { createGhostCache, mergeRetained } from '../sculpture/ghost.ts';
import { buildSculpture } from '../sculpture/mesh.ts';
import AngleArc from './AngleArc.tsx';
import SimplePoseScene from './SimplePoseScene.tsx';

export type View = 'Front' | 'Side' | 'Top' | 'Orbit';
const asset = new URL('../assets/upper-body-sculpture.bin', import.meta.url).href;
let assetPromise: Promise<ArrayBuffer> | undefined;
function sculptureAsset() {
  assetPromise ??= fetch(asset).then((response) => {
    if (!response.ok) throw new Error('Sculpture could not be loaded');
    return response.arrayBuffer();
  }).catch((error) => { assetPromise = undefined; throw error; });
  return assetPromise;
}

function Camera({ view, side }: { view: View; side: Side }) {
  const camera = useThree((state) => state.camera);
  const invalidate = useThree((state) => state.invalidate);
  const target: Vec3 = view === 'Top' ? [.45, -.10, 0] : [.15, -.10, 0];
  useLayoutEffect(() => {
    const s = sideSign(side);
    const positions: Record<View, Vec3> = {
      Front: [3.8, .65, 0], Side: [0, .65, -s * 3.8], Top: [.45, 5.6, .001], Orbit: [2.45, 1.1, -s * 2.8],
    };
    camera.position.set(...positions[view]); camera.lookAt(...target); invalidate();
  }, [view, side, camera, invalidate]);
  return <OrbitControls makeDefault target={target} enableRotate={view === 'Orbit'} enablePan={view === 'Orbit'}
    enableDamping={false} minDistance={1.4} maxDistance={6} />;
}

function Studio() {
  const { gl, scene, invalidate } = useThree();
  useLayoutEffect(() => {
    const oldMap = gl.toneMapping, oldExposure = gl.toneMappingExposure;
    gl.toneMapping = ACESFilmicToneMapping; gl.toneMappingExposure = .98;
    const room = new RoomEnvironment();
    const generator = new PMREMGenerator(gl);
    const target = generator.fromScene(room, .04);
    const old = scene.environment, oldIntensity = scene.environmentIntensity;
    scene.environment = target.texture; scene.environmentIntensity = .72;
    room.dispose(); generator.dispose(); invalidate();
    return () => { scene.environment = old; scene.environmentIntensity = oldIntensity; target.dispose(); gl.toneMapping = oldMap; gl.toneMappingExposure = oldExposure; };
  }, [gl, scene, invalidate]);
  return <>
    <hemisphereLight args={['#ffffff', '#768092', 1.3]} />
    <directionalLight castShadow position={[5.2, 7.6, 5.8]} intensity={2.55} color="#fffefd"
      shadow-mapSize={[1024, 1024]} shadow-bias={-.0003} shadow-normalBias={.02}
      shadow-radius={5} shadow-camera-left={-2} shadow-camera-right={2} shadow-camera-top={2} shadow-camera-bottom={-2} />
    <directionalLight position={[-5.5, 5.2, -6.5]} intensity={1.35} color="#e4eeff" />
    <directionalLight position={[-2, 2.5, 6.8]} intensity={.72} color="#f2f5fc" />
    <mesh rotation={[-Math.PI / 2, 0, 0]} position={[0, -1.31, 0]} receiveShadow>
      <planeGeometry args={[30, 30]} /><shadowMaterial transparent opacity={.11} />
    </mesh>
  </>;
}

function Sculpture({ buffer, side, pose, stale }: {
  buffer: ArrayBuffer; side: Side; pose: Orientations; stale: Record<typeof segmentIds[number], boolean>;
}) {
  const model = useMemo(() => buildSculpture(buffer, side), [buffer, side]);
  const invalidate = useThree((state) => state.invalidate);
  useEffect(() => () => model.dispose(), [model]);
  useLayoutEffect(() => {
    model.mesh.visible = segmentIds.every((id) => Boolean(pose[id]));
    model.update(pose, stale); invalidate();
  }, [model, pose, stale, invalidate]);
  return <primitive object={model.mesh} dispose={null} />;
}

function Arcs({ pose, side, angles, highlight }: {
  pose: Orientations; side: Side; angles: JointAngles; highlight: AngleKey | null;
}) {
  const q = pose.trunk ?? identity, upper = pose.upperArm ?? identity, fore = pose.forearm ?? identity;
  const model = sculptureJoints(pose, side), down: Vec3 = [0, 0, -1], up: Vec3 = [0, 0, 1];
  const u = rotate(upper, down), f = rotate(fore, down), trunkUp = rotate(q, up);
  const tilt = unit([trunkUp[0], trunkUp[1], 0]) ?? [1, 0, 0];
  const bend = unit(add(f, scale(u, -dot(u, f)))) ?? unit(cross(u, [0, 1, 0])) ?? [1, 0, 0];
  const arc = (key: AngleKey, center: Vec3, first: Vec3, tangent: Vec3, radius: number) => angles[key] !== null
    ? <AngleArc key={key} angleKey={key} center={center} first={first} tangent={tangent} radius={radius}
        degrees={angles[key]} highlight={highlight} /> : null;
  return <>
    {pose.trunk && arc('trunkTilt', model.trunk, up, tilt, .23)}
    {pose.trunk && pose.upperArm && <>
      {arc('abduction', model.shoulder, rotate(q, down), rotate(q, [0, sideSign(side), 0]), .30)}
      {arc('flexion', model.shoulder, rotate(q, down), rotate(q, [1, 0, 0]), .22)}
    </>}
    {pose.trunk && pose.upperArm && pose.forearm && arc('elbow', model.elbow, u, bend, .23)}
  </>;
}

type Props = { pose: Orientations; side: Side; angles: JointAngles; deskZ: number; view: View;
  highlight: AngleKey | null; status?: Status; time?: number; contextKey?: string; retainedPose?: Orientations };

class SceneBoundary extends Component<{ children: ReactNode; fallback: ReactNode }, { failed: boolean }> {
  state = { failed: false };
  static getDerivedStateFromError() { return { failed: true }; }
  render() { return this.state.failed ? this.props.fallback : this.props.children; }
}

export default function PoseScene(props: Props) {
  const { pose, side, angles, view, highlight, status, time = 0, contextKey = '' } = props;
  const [buffer, setBuffer] = useState<ArrayBuffer>();
  const [error, setError] = useState(false), [simple, setSimple] = useState(false);
  const cache = useMemo(() => createGhostCache(), [side, contextKey]);
  const display = cache.frame(pose, status ?? { trunk: pose.trunk ? 'ok' : 'missing',
    upperArm: pose.upperArm ? 'ok' : 'missing', forearm: pose.forearm ? 'ok' : 'missing' }, time);
  if (props.retainedPose) display.pose = mergeRetained(pose, props.retainedPose);
  const lost = segmentIds.filter((id) => display.stale[id] && display.pose[id]);
  useEffect(() => {
    let cancelled = false;
    sculptureAsset().then((data) => { if (!cancelled) setBuffer(data); }).catch(() => { if (!cancelled) setError(true); });
    return () => { cancelled = true; };
  }, []);
  if (simple) return <SimplePoseScene {...props} />;
  const failure = <div className="scene-fallback"><span>Sculpture unavailable.</span>
    <button onClick={() => setSimple(true)}>Use simple model</button></div>;
  if (error) return failure;
  return <SceneBoundary fallback={failure}>
    <Canvas aria-label="Sculpture upper-limb pose with joint angle arcs" frameloop="demand" dpr={[1, 1.65]} shadows="soft"
      camera={{ fov: 36, near: .05, far: 50 }}>
      <color attach="background" args={['#edf0f3']} />
      <Camera view={view} side={side} /><Studio />
      {buffer && <Sculpture buffer={buffer} side={side} pose={display.pose} stale={display.stale} />}
      <Arcs pose={pose} side={side} angles={angles} highlight={highlight} />
    </Canvas>
    {!buffer && <div className="sculpture-loading">Loading sculpture…</div>}
    {lost.length > 0 && <div className="pose-stale" role="status">Signal lost · last pose ({lost.map((id) =>
      id === 'upperArm' ? 'upper arm' : id).join(', ')})</div>}
  </SceneBoundary>;
}
