import { segmentIds, type Quat, type SegmentQuats, type Side } from '../pose/PoseSource.ts';
import { add, axisAngle, calibrate, clampUnit, conjugate, dot, meanQuat, multiply,
  normalizeQuat, scale, type Vec3 } from '../pose/poseMath.ts';
import type { PoseRow } from '../pose/poseRecord.ts';
import { correctReading, type Intrinsics } from './intrinsics.ts';
import { cross, unit } from './fusion.ts';
import type { ImuPacket } from './protocol.ts';

// Three quiet poses identify mounting directions without assuming sensor axes:
// A: upright, arm straight down; B: upright, arm raised forward 45–110 degrees;
// C: lean forward 10–35 degrees. Palm down is supported; do not twist during
// each quiet capture or move modules between poses. The actual raise is used.
// These known-pose constraints are calibration assumptions, not accuracy tests.
export type WearWindow = { gravity: [Vec3, Vec3, Vec3]; sensor: SegmentQuats };
const minimumRaise = 45;
const maximumRaise = 110;
const angle = (a: Vec3, b: Vec3) => Math.acos(clampUnit(dot(unit(a)!, unit(b)!))) * 180 / Math.PI;
const horizontal = (v: Vec3, z: Vec3) => unit(add(v, scale(z, -dot(v, z))));

function fromBasis(x: Vec3, y: Vec3, z: Vec3): Quat {
  const d = [1+x[0]+y[1]+z[2],1+x[0]-y[1]-z[2],1-x[0]+y[1]-z[2],1-x[0]-y[1]+z[2]];
  const i = d.indexOf(Math.max(...d));
  return normalizeQuat([
    [d[0],z[1]-y[2],x[2]-z[0],y[0]-x[1]],
    [z[1]-y[2],d[1],x[1]+y[0],x[2]+z[0]],
    [x[2]-z[0],x[1]+y[0],d[2],y[2]+z[1]],
    [y[0]-x[1],x[2]+z[0],y[2]+z[1],d[3]],
  ][i])!;
}

function mounting(up: Vec3, forwardObservation: Vec3, sign: number): Quat {
  const z = unit(up)!, x = horizontal(scale(unit(forwardObservation)!, sign), z);
  if (!x) throw new Error('Mounting observations are parallel. Repeat alignment.');
  const y = unit(cross(z, x))!;
  return fromBasis(cross(y, z), y, z);
}

export function solveWearAlignment(a: WearWindow, b: WearWindow, c: WearWindow, current: PoseRow, side: Side) {
  if (angle(a.gravity[0], b.gravity[0]) > 10) throw new Error('Keep the torso upright during the arm-forward pose.');
  for (const i of [1,2]) {
    const change = angle(a.gravity[i], b.gravity[i]);
    if (change < minimumRaise || change > maximumRaise) throw new Error('Both arm segments need a clear forward raise of 45–110 degrees.');
  }
  const lean = angle(a.gravity[0], c.gravity[0]);
  if (lean < 10 || lean > 35) throw new Error('Lean the torso forward by about 10–35 degrees, without twisting.');
  const neutral: SegmentQuats = {
    trunk: mounting(a.gravity[0], c.gravity[0], -1),
    upperArm: mounting(a.gravity[1], b.gravity[1], 1),
    forearm: mounting(a.gravity[2], b.gravity[2], 1),
  };
  const offsets = Object.fromEntries(segmentIds.map(id => [id, conjugate(neutral[id])])) as SegmentQuats;
  const trunkLean = axisAngle([0,1,0], lean*Math.PI/180);
  // Correct each estimator's independent world heading by LEFT multiplication.
  // Sensor-to-segment offsets still apply once on the RIGHT, per pose contract.
  const aligned = Object.fromEntries(segmentIds.map(id => {
    const i = segmentIds.indexOf(id);
    // Preserve the observed sagittal raise, rather than forcing a hand-held
    // approximate horizontal pose to exactly 90 degrees.
    const forward = axisAngle([0,1,0], -angle(a.gravity[i],b.gravity[i])*Math.PI/180);
    const target = multiply(id === 'trunk' ? trunkLean : forward, neutral[id]);
    const observed = id === 'trunk' ? c.sensor[id] : b.sensor[id];
    return [id, multiply(multiply(target, conjugate(observed)), current.q[id]!)];
  })) as SegmentQuats;
  return { kind: 'reference' as const, input: { neutral, offsets },
    calibration: calibrate(neutral, side, offsets), aligned };
}

export function createWearCapture(side: Side) {
  type Entry = { row: PoseRow; gravity: [Vec3,Vec3,Vec3]; gyro: [Vec3,Vec3,Vec3] };
  let step = 0, window: Entry[] = [], a: WearWindow | undefined, b: WearWindow | undefined;
  let remaining = 3, started: number | undefined, timedOut = false;
  const prompts = [
    'Step 1/3: Sit upright. Arm straight down; fingers toward the floor.',
    'Step 2/3: Stay upright. Raise the straight arm forward 45–110°. Palm down is OK; keep the wrist still.',
    'Step 3/3: Lower the arm. Lean the torso slightly forward (10–35°), without turning or side bending.',
  ];
  let message = prompts[0];
  const clearWindow = (reason = prompts[step]) => { window=[]; remaining=3; message=reason; };
  const mean = (vs: Vec3[]): Vec3 => scale(vs.reduce((sum,v)=>add(sum,v),[0,0,0] as Vec3),1/vs.length);
  const sd = (vs: Vec3[]) => { const m=mean(vs); return Math.sqrt(Math.max(...m.map((_,i)=>vs.reduce((s,v)=>s+(v[i]-m[i])**2,0)/vs.length))); };
  return {
    get progress() { return { message, remaining }; },
    reset(reason: string) { step=0; a=undefined; b=undefined; started=undefined; timedOut=false; clearWindow(reason+' '+prompts[0]); },
    push(packet: ImuPacket, row: PoseRow, intrinsics: Intrinsics) {
      if (timedOut) return;
      started ??= row.t;
      if (row.t-started > 180) {
        timedOut=true; window=[]; remaining=0;
        message='Alignment timed out. Cancel, return to arm down, then start again.';
        return;
      }
      if (segmentIds.some(id=>!packet.readings[id] || !row.q[id])) { clearWindow('Incomplete sensor data. '+prompts[step]); return; }
      const corrected = segmentIds.map((id,i)=>correctReading(packet.readings[id]!,intrinsics,i));
      const moving=corrected.findIndex(r=>Math.abs(Math.hypot(...r.accel)-1)>.15 || Math.hypot(...r.gyro)>8);
      const names=['Trunk','Upper arm','Forearm'];
      if (moving>=0) { clearWindow(`${names[moving]} moving. Hold still. ${prompts[step]}`); return; }
      const g = corrected.map(r=>r.accel) as Entry['gravity'];
      if (step===1) {
        const lean=angle(a!.gravity[0],g[0]);
        const raises=[1,2].map(i=>angle(a!.gravity[i],g[i]));
        const detail=`Upper arm ${raises[0].toFixed(0)}°, forearm ${raises[1].toFixed(0)}° from down; torso ${lean.toFixed(0)}°.`;
        if(lean>10) { clearWindow('Step 2/3: Keep the torso upright. '+detail); return; }
        if(raises.some(v=>v<minimumRaise||v>maximumRaise)) {
          clearWindow('Step 2/3: Raise the whole arm forward, elbow straight (45–110°). '+detail); return;
        }
      }
      if (step===2) {
        const lean=angle(a!.gravity[0],g[0]);
        if(lean<10||lean>35) { clearWindow(`Step 3/3: Lean straight forward 10–35°. Current torso change ${lean.toFixed(0)}°.`); return; }
      }
      if (window.length && row.t-window.at(-1)!.row.t>.05) clearWindow('Sample gap. Hold still. '+prompts[step]);
      window.push({ row, gravity:g, gyro:corrected.map(r=>r.gyro) as Entry['gyro'] });
      remaining = Math.max(0,3-(row.t-window[0].row.t));
      if (window.length%10===0 || remaining<1e-8) {
        for (let i=0;i<3;i++) {
          const gyro=window.map(v=>v.gyro[i]);
          if (sd(window.map(v=>v.gravity[i]))>.04 || sd(gyro)>(i===0?3:2) || Math.hypot(...mean(gyro))>(i===0?3:2)) { clearWindow(`${names[i]} not steady. ${prompts[step]}`); return; }
        }
      }
      if (remaining>1e-8 || window.length<240) return;
      const captured: WearWindow = {
        gravity:[0,1,2].map(i=>mean(window.map(v=>v.gravity[i]))) as WearWindow['gravity'],
        sensor:Object.fromEntries(segmentIds.map(id=>[id,meanQuat(window.map(v=>v.row.q[id]!))!])) as SegmentQuats,
      };
      if (step===0) { a=captured; step=1; clearWindow(); return; }
      if (step===1) { b=captured; step=2; clearWindow(); return; }
      return solveWearAlignment(a!,b!,captured,row,side);
    },
  };
}
