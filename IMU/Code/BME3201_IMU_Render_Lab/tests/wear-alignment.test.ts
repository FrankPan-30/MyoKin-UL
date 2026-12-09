import test from 'node:test';
import assert from 'node:assert/strict';
import { segmentIds, type Quat, type SegmentQuats } from '../src/pose/PoseSource.ts';
import { identity, axisAngle, multiply, rotate, slerp, applyCalibration } from '../src/pose/poseMath.ts';
import { jointAngles } from '../src/pose/jointAngles.ts';
import { createFusion } from '../src/imu/fusion.ts';
import { defaultIntrinsics } from '../src/imu/intrinsics.ts';
import { createCapture } from '../src/imu/reference.ts';
import { solveWearAlignment, type WearWindow } from '../src/imu/wearAlignment.ts';
import { syntheticPacket } from '../src/imu/transport.ts';
import { parseSerialLine } from '../src/imu/protocol.ts';

const pitch = (deg: number) => axisAngle([0,1,0],deg*Math.PI/180);
const n: [Quat,Quat,Quat] = [identity,identity,identity];
const f: [Quat,Quat,Quat] = [identity,pitch(-90),pitch(-90)];
const c: [Quat,Quat,Quat] = [pitch(20),identity,identity];
const close = (a: number|null, b: number, tolerance=1) => assert.ok(a!==null && Math.abs(a-b)<tolerance, `${a} versus ${b}`);

for (const [label, mounts] of [
  ['reversed forearm module', [axisAngle([1,0,0],Math.PI/2),identity,axisAngle([0,0,1],Math.PI)]],
  ['three arbitrary mounts', [multiply(pitch(71),axisAngle([0,0,1],.8)),
    multiply(axisAngle([1,0,0],1.2),pitch(-37)),multiply(axisAngle([0,0,1],2.6),axisAngle([1,0,0],-.6))]],
] as [string,[Quat,Quat,Quat]][]) {
  test('wear alignment handles '+label+' through gravity initialization and gyro fusion', () => {
    const filter=createFusion(), capture=createCapture('reference','left','wear',['+X','+X','+X']);
    const globalYaw=axisAngle([0,0,1],.63);
    const calibrationForward: [Quat,Quat,Quat] = label==='three arbitrary mounts'
      ? [identity,pitch(-55),multiply(pitch(-58),axisAngle([0,0,1],Math.PI/2))] : f;
    let i=0, last=n.map((q,j)=>multiply(multiply(globalYaw,q),mounts[j])) as [Quat,Quat,Quat];
    let body=n, result: ReturnType<typeof solveWearAlignment>|undefined;
    const feed=(next:[Quat,Quat,Quat])=>{
      const sensors=next.map((q,j)=>multiply(multiply(globalYaw,q),mounts[j])) as [Quat,Quat,Quat];
      const parsed=parseSerialLine(syntheticPacket(i,i*10000,sensors,last,defaultIntrinsics));
      if(parsed.kind!=='imu')throw new Error('synthetic IMU parse failed');
      const row=filter.push(parsed.packet,i/100,defaultIntrinsics);
      if(!result){const r=capture.push(parsed.packet,row,defaultIntrinsics);if(r?.kind==='reference'){result=r;filter.align(r.aligned!,row.t);}}
      last=sensors;body=next;i++;
      return row;
    };
    const hold=(pose:[Quat,Quat,Quat],count=350)=>{let row;for(let k=0;k<count;k++)row=feed(pose);return row!;};
    const move=(target:[Quat,Quat,Quat])=>{const start=body;for(let k=1;k<=200;k++)feed(start.map((q,j)=>slerp(q,target[j],k/200)) as [Quat,Quat,Quat]);};
    hold(n); assert.match(capture.progress.message,/Step 2\/3/);
    // Remaining down cannot be mistaken for a second independent calibration pose.
    hold(n,100);assert.equal(result,undefined);
    move(calibrationForward);hold(calibrationForward);assert.match(capture.progress.message,/Step 3\/3/);
    move(c);hold(c);assert.ok(result);
    const atCapture=applyCalibration(result!.aligned,result!.calibration.offsets);
    for(const id of ['upperArm','forearm'] as const)
      rotate(atCapture[id]!,[0,0,-1]).forEach((v,k)=>close(v,[0,0,-1][k],.025));
    for(const [name,target,elbow] of [
      ['down',n,0],['L',[identity,identity,pitch(-90)],90],['forward',f,0],
      ['lateral',[identity,axisAngle([1,0,0],Math.PI/2),axisAngle([1,0,0],Math.PI/2)],0],
    ] as [string,[Quat,Quat,Quat],number][]){
      move(target);const row=hold(target,150),display=applyCalibration(row.q,result!.calibration.offsets);
      segmentIds.forEach((id,j)=>rotate(display[id]!,[0,0,-1]).forEach((v,k)=>
        close(v,rotate(target[j],[0,0,-1])[k],.025)));
      close(jointAngles(display,'left',result!.calibration.heading).elbow,elbow);
      if(name==='forward')close(jointAngles(display,'left',result!.calibration.heading).flexion,90);
    }
  });
}

test('wear solve refuses elbow-only second pose and missing trunk lean',()=>{
  const sample=(gravity:WearWindow['gravity']):WearWindow=>({gravity,sensor:{trunk:identity,upperArm:identity,forearm:identity}});
  const down=sample([[0,0,1],[0,0,1],[0,0,1]]);
  const forward=sample([[0,0,1],[1,0,0],[1,0,0]]);
  const leaning=sample([[-Math.sin(.3),0,Math.cos(.3)],[0,0,1],[0,0,1]]);
  const row={t:0,q:down.sensor};
  assert.throws(()=>solveWearAlignment(down,sample([[0,0,1],[0,0,1],[1,0,0]]),leaning,row,'left'),/Both arm segments/);
  assert.throws(()=>solveWearAlignment(down,forward,down,row,'left'),/Lean/);
  const capture=createCapture('reference','left','wear',['+X','+X','+X']);
  capture.reset('Device reconnected.');assert.match(capture.progress.message,/Step 1\/3/);
});

test('blocked second pose identifies the unmoved upper arm; timeout cannot silently capture a new baseline',()=>{
  const filter=createFusion(), capture=createCapture('reference','left','wear',['+X','+X','+X']);
  let previous=n, seq=0;
  const feed=(pose:[Quat,Quat,Quat],time=seq/100)=>{
    const p=parseSerialLine(syntheticPacket(seq,Math.round(time*1e6),pose,previous,defaultIntrinsics));
    previous=pose;seq++;
    if(p.kind!=='imu')throw new Error('Bad synthetic packet');
    return capture.push(p.packet,filter.push(p.packet,time,defaultIntrinsics),defaultIntrinsics);
  };
  for(let k=0;k<310;k++)feed(n);
  const elbowOnly:[Quat,Quat,Quat]=[identity,identity,pitch(-90)];
  for(let k=0;k<410;k++)assert.equal(feed(elbowOnly),undefined);
  assert.match(capture.progress.message,/Upper arm 0°.*forearm 90°/);
  assert.equal(capture.progress.remaining,3);
  assert.equal(feed(elbowOnly,181),undefined);
  const timeout=capture.progress.message;
  assert.match(timeout,/timed out.*Cancel/);
  for(let k=0;k<400;k++)assert.equal(feed(f,182+k/100),undefined);
  assert.equal(capture.progress.message,timeout);
  assert.equal(capture.progress.remaining,0);
  capture.reset('Restarted.');
  assert.match(capture.progress.message,/Step 1\/3/);
});
