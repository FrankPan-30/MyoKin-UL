import {
  Activity, Archive, Box, Cable, ChevronDown, Circle, CircleDot, Download, FileUp, Flag,
  Pause, Play, Plus, Search, Trash2, X,
} from 'lucide-react';
import { lazy, memo, Suspense, useEffect, useMemo, useRef, useState, type ChangeEvent, type ReactNode } from 'react';
import { baPhases, type BaPhase } from './ba.ts';
import { segmentIds, type Orientations, type Side } from './pose/PoseSource.ts';
import { emptyAngles, jointAngles } from './pose/jointAngles.ts';
import { applyCalibration, identity } from './pose/poseMath.ts';
import { deleteTrial, listTrials, saveTrial } from './imu/archive.ts';
import {
  angleKeys, angleStyle, assessImu, exportCommon9Csv, exportFrameCsv, recordedAngles, type AngleKey,
} from './imu/imuAssessment.ts';
import { defaultIntrinsics, parseIntrinsics } from './imu/intrinsics.ts';
import { makeReference, mountAxes, neutralQuats, referenceModes, resolveReference, type MountAxis, type ReferenceMode } from './imu/reference.ts';
import { createReplaySource } from './pose/segmentTimeline.ts';
import { VirtualHardwareTransport, virtualPose, WebSerialTransport, type VirtualMotion } from './imu/transport.ts';
import { convertPoseCsv, decodeTrial, encodeTrial, phaseAt, phaseIntervals, readVirtualCsv, type ImuTrial, type TrialMetadata } from './imu/trial.ts';
import { Workstation } from './imu/workstation.ts';
import AngleChart from './components/AngleChart.tsx';
import type { View } from './components/PoseScene.tsx';
import EmgChart from './components/EmgChart.tsx';
import AnnotationWorkspace from './components/AnnotationWorkspace.tsx';
import { emgSamples, exportAlignedCsv, exportEmgCsv } from './imu/acquisition.ts';
import type { EmgMode } from './imu/protocol.ts';
import { liveDisplayPose } from './imu/displayPose.ts';
import { forearmRotation, recordedRotations, rotationReference, rotationStyle } from './imu/forearmRotation.ts';
import { createReplayRetention } from './sculpture/replayRetention.ts';
import { WebBluetoothTransport } from './imu/bluetoothTransport.ts';

const PoseScene = lazy(() => import('./components/PoseScene.tsx'));
const names = ['Trunk', 'Upper arm', 'Forearm'];
const phases: Record<BaPhase, string> = { REST: 'Rest', REACH: 'Reach', LIFT_TRANSFER: 'Lift / transfer', RETURN: 'Return' };
const modes: Record<ReferenceMode, { label: string; directions: string }> = {
  'seated-L': { label: 'Seated L', directions: 'Sit upright, upper arm down, elbow at 90° with forearm pointing forward.' },
  'seated-N': { label: 'Seated N', directions: 'Sit upright with both arm segments hanging down.' },
  'forward-reach': { label: 'Forward reach', directions: 'Extend both arm segments straight forward. Match each sensor’s forward axis below.' },
  wear: { label: 'Wear alignment', directions: 'Three poses: arm down, arm straight forward, then a small forward torso lean. Follow the capture prompts.' },
};
const virtualMotions: Record<VirtualMotion, string> = {
  demo: 'Reach cycle', 'still-L': 'Still · seated L', 'still-N': 'Still · seated N', 'still-forward': 'Still · forward reach',
  flexion: '90° shoulder flexion', abduction: '90° shoulder abduction', elbow: '90° elbow flexion', trunk: '30° trunk lean',
};
const demo: ImuTrial = (() => {
  const side: Side = 'right';
  const calibration = makeReference(neutralQuats, side, 'seated-L').input;
  const samples = Array.from({ length: 601 }, (_, index) => {
    const t = index / 50;
    const [trunk, upperArm, forearm] = virtualPose(t, 'demo', side);
    return { t, q: { trunk, upperArm, forearm } };
  });
  return { id: 'example', subject: 'Synthetic reach', created: '', notes: '', mode: 'seated-L', origin: 'virtual',
    events: [{ t: 0, phase: 'REST' }, { t: 1.2, phase: 'REACH' }, { t: 4, phase: 'LIFT_TRANSFER' }, { t: 8, phase: 'RETURN' }],
    record: { trialId: 'example', side, samples, calibration } };
})();
const demoAngles = recordedAngles(demo.record);
const demoRotations = recordedRotations(demo.record);
const displayNumber = (value: number | null | undefined, suffix = '°') =>
  value == null ? '—' : value.toFixed(1) + suffix;
const fileName = (name: string) => name.replace(/[<>:"/\\|?*\u0000-\u001F]/g, '_').slice(0, 90) || 'imu-trial';

function download(name: string, text: string, type: string) {
  const url = URL.createObjectURL(new Blob([text], { type }));
  const link = document.createElement('a');
  link.href = url;
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function Choice<T extends string>({ items, value, onChange, label, disabled }: {
  items: readonly T[]; value: T; onChange: (value: T) => void; label: string; disabled?: boolean;
}) {
  return <div className="choices" role="group" aria-label={label}>{items.map((item) =>
    <button key={item} type="button" disabled={disabled} onClick={() => onChange(item)} aria-pressed={value === item}>{item}</button>)}</div>;
}

function Panel({ title, children, extra, className = '' }: {
  title: string; children: ReactNode; extra?: ReactNode; className?: string;
}) {
  return <section className={'panel ' + className}><header className="panel-header"><h2>{title}</h2>{extra}</header>{children}</section>;
}

function FileChoice({ children, accept, onFile, disabled }: {
  children: ReactNode; accept: string; onFile: (file: File) => void; disabled?: boolean;
}) {
  const input = useRef<HTMLInputElement>(null);
  function choose(event: ChangeEvent<HTMLInputElement>) {
    const [file] = event.target.files ?? [];
    event.target.value = '';
    if (file) onFile(file);
  }
  return <>
    <input ref={input} type="file" accept={accept} onChange={choose} hidden />
    <button disabled={disabled} type="button" onClick={() => input.current?.click()}>{children}</button>
  </>;
}

const Graph = memo(AngleChart);

export default function App() {
  const [lab] = useState(() => new Workstation());
  const [tab, setTab] = useState<'Live' | 'Replay' | 'Annotate'>('Live');
  const [signal, setSignal] = useState<'EMG' | 'Angles'>('EMG');
  const [side, setSide] = useState<Side>('right');
  const [view, setView] = useState<View>('Orbit');
  const [selected, setSelected] = useState<AngleKey | null>(null);
  const [hovered, setHovered] = useState<AngleKey | null>(null);
  const [archive, setArchive] = useState<ImuTrial[]>([]);
  const [search, setSearch] = useState('');
  const [trial, setTrial] = useState<ImuTrial>(demo);
  const [cursor, setCursor] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(1);
  const [subject, setSubject] = useState('');
  const [notes, setNotes] = useState('');
  const [targetId, setTargetId] = useState('');
  const [motion, setMotion] = useState<VirtualMotion>('demo');
  const [source, setSource] = useState<'usb' | 'ble' | 'virtual'>('usb');
  const [notice, setNotice] = useState('');
  const [busy, setBusy] = useState(false);
  const [paint, setPaint] = useState(0);
  const [dragOver, setDragOver] = useState(false);
  const [deleting, setDeleting] = useState<string | null>(null);
  const sourceDialog = useRef<HTMLDialogElement>(null);
  const archiveDialog = useRef<HTMLDialogElement>(null);
  const replayStart = trial.record.samples[0].t;
  const replayEnd = trial.record.samples.at(-1)!.t;
  const live = tab === 'Live';
  const highlight = hovered ?? selected;
  const locked = Boolean(lab.recording || lab.capture);
  const replaySource = useMemo(() => createReplaySource(trial.record.samples, trial.record.side), [trial.record]);
  const replayAngles = useMemo(() => recordedAngles(trial.record), [trial.record]);
  const replayCalibration = useMemo(() => resolveReference(trial.record.calibration, trial.record.side), [trial.record]);
  const replayRotations = useMemo(() => recordedRotations(trial.record, trial.acquisition, trial.origin), [trial.record, trial.acquisition, trial.origin]);
  const retainedReplay = useMemo(() => createReplayRetention(trial.record, trial.acquisition), [trial.record, trial.acquisition]);
  const replayScope = retainedReplay(cursor);
  const intervals = useMemo(() => phaseIntervals(trial.events, replayEnd), [trial.events, replayEnd]);
  const replayEmg = useMemo(() => emgSamples(trial.acquisition?.emg ?? []), [trial.acquisition]);
  const liveEmg = useMemo(() => lab.getEmg(), [lab, Math.floor(paint / 8)]);
  const signalEnd = live ? Math.max(5, lab.time) : Math.max(5, Math.min(replayEnd, cursor + 2.5));
  const fallback = live && !lab.hasData && !lab.paired && !lab.recording;
  const currentSide = live ? side : trial.record.side;
  const liveFrame = live ? lab.view() : null;
  const frame = live ? liveFrame! : replaySource.getFrameAt(cursor);
  const reference = live ? lab.effectiveCalibration : replayScope.referenceValid ? replayCalibration : null;
  const needsReference = live && !fallback && lab.connected && lab.hasData && !reference;
  const pose: Orientations = fallback ? neutralQuats : live ? liveDisplayPose(frame.q, reference)
    : !replayScope.referenceValid ? {} : reference ? applyCalibration(frame.q, reference.offsets) : frame.q;
  const angles = live && !fallback && !reference ? emptyAngles : jointAngles(pose, currentSide, reference?.heading ?? identity);
  const rotationZero = rotationReference(fallback ? demo.record.calibration : live ? lab.reference : trial.record.calibration,
    fallback ? resolveReference(demo.record.calibration, demo.record.side) : reference, live ? undefined : trial.origin);
  const rotation = forearmRotation(pose, rotationZero, currentSide);
  const sampleCount = lab.recording?.samples.length ?? 0;
  const livePoints = useMemo(() => lab.getGraph(), [lab, Math.floor(paint / 8)]);
  const liveRotations = useMemo(() => lab.getRotationGraph(), [lab, Math.floor(paint / 8)]);
  const liveEnd = fallback ? 12 : Math.max(10, livePoints.at(-1)?.t ?? 0);
  const plotPoints = live ? fallback ? demoAngles : livePoints : replayAngles;
  const plotRotations = live ? fallback ? demoRotations : liveRotations : replayRotations;
  const plotStart = live ? (fallback ? 0 : Math.max(0, liveEnd - 20)) : replayStart;
  const plotEnd = live ? liveEnd : replayEnd;
  const capture = lab.capture?.progress;
  const age = lab.age;
  const referenceDrift = age !== undefined && age >= 60;
  const status = fallback ? { trunk: 'missing', upperArm: 'missing', forearm: 'missing' } : frame.status;
  const archiveMatches = archive.filter((item) => (item.subject + ' ' + item.record.trialId + ' ' + item.notes)
    .toLowerCase().includes(search.trim().toLowerCase()));

  function fail(error: unknown) {
    setNotice(error instanceof Error ? error.message : String(error));
  }
  function refresh() { return listTrials().then(setArchive); }

  useEffect(() => {
    void listTrials().then(setArchive).catch((error: unknown) => setNotice((error as Error).message));
  }, []);

  useEffect(() => {
    if (!live) return;
    let handle = 0;
    let last = 0;
    function animate(now: number) {
      if ((lab.paired || lab.hasData || lab.recording) && now - last > 15.5) {
        last = now;
        setPaint((value) => value + 1);
      }
      handle = requestAnimationFrame(animate);
    }
    handle = requestAnimationFrame(animate);
    return () => cancelAnimationFrame(handle);
  }, [live, lab]);

  useEffect(() => {
    if (live || !playing) return;
    let handle = 0;
    let previous = performance.now();
    let ended = false;
    function step(now: number) {
      const dt = Math.max(0, now - previous) / 1000;
      previous = now;
      setCursor((at) => Math.min(replayEnd, at + dt * speed));
      if (!ended) handle = requestAnimationFrame(step);
    }
    handle = requestAnimationFrame(step);
    return () => { ended = true; cancelAnimationFrame(handle); };
  }, [live, playing, replayEnd, speed]);

  useEffect(() => {
    if (cursor >= replayEnd && playing) setPlaying(false);
  }, [cursor, replayEnd, playing]);

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (!lab.recording || !live || event.repeat || event.altKey || event.ctrlKey || event.metaKey ||
          (event.target instanceof HTMLElement && event.target.closest('input, textarea, select, [contenteditable]'))) return;
      const phase = baPhases[Number(event.key) - 1];
      if (phase || event.key.toLowerCase() === 'm') {
        lab.mark(phase ?? 'MARK');
        event.preventDefault();
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [lab, live]);

  function openTrial(item: ImuTrial) {
    setTrial(item);
    setCursor(item.record.samples[0].t);
    setTargetId(item.record.trialId);
    setPlaying(false);
    setTab('Replay');
    setNotice('');
    archiveDialog.current?.close();
  }

  function selectTab(value: 'Live' | 'Replay' | 'Annotate') {
    setPlaying(false);
    setTab(value);
  }

  function selectSide(value: 'L' | 'R') {
    const newSide: Side = value === 'L' ? 'left' : 'right';
    if (live) {
      lab.changeSide(newSide);
      setSide(newSide);
    } else {
      const record = { ...trial.record, side: newSide };
      setTrial({ ...trial, record, assessment: trial.assessment && assessImu(record, trial.events) });
    }
  }

  async function importPose(file: File) {
    setNotice('');
    try {
      const content = (await file.text()).replace(/^\uFEFF/, '');
      const result = /\.csv$/i.test(file.name)
        ? convertPoseCsv(content, file.name.replace(/\.csv$/i, ''), currentSide)
        : decodeTrial(JSON.parse(content));
      const entry: ImuTrial = { ...result.metadata, id: crypto.randomUUID(), record: result.record, created: new Date().toISOString() };
      if (entry.origin !== 'matlab-fixture' && entry.origin !== 'matlab-unverified') entry.assessment = assessImu(entry.record, entry.events);
      openTrial(entry);
    } catch (error) { fail(error); }
  }

  async function connect(sourceType = source, file?: File) {
    setBusy(true);
    setNotice('');
    try {
      const serialLines = file ? readVirtualCsv(await file.text()) : undefined;
      const transport = sourceType === 'usb' ? new WebSerialTransport()
        : sourceType === 'ble' ? new WebBluetoothTransport()
        : new VirtualHardwareTransport({ side: () => lab.side, intrinsics: defaultIntrinsics, serialLines });
      if (transport instanceof VirtualHardwareTransport) transport.setMotion(motion);
      await lab.connect(transport);
      setTab('Live');
      sourceDialog.current?.close();
    } catch (error) { fail(error); }
    finally { setBusy(false); }
  }

  async function disconnect() {
    await lab.disconnect().catch(fail);
    setPaint((value) => value + 1);
  }

  function calibrate(kind: 'gyro' | 'reference') {
    setNotice('');
    try {
      lab.beginCapture(kind);
      setPaint((value) => value + 1);
    } catch (error) { fail(error); }
  }

  async function importCalibration(file: File) {
    try {
      lab.setIntrinsics(parseIntrinsics(JSON.parse(await file.text())));
      setPaint((value) => value + 1);
      setNotice('');
    } catch (error) { fail(error); }
  }

  function record() {
    setNotice('');
    try {
      lab.startRecording();
      setPaint((value) => value + 1);
    } catch (error) { fail(error); }
  }

  async function stop() {
    setBusy(true);
    setNotice('');
    try {
      const entry = lab.makeTrial(subject.trim(), notes.trim());
      const pending = lab.recording;
      lab.recording = undefined;
      try { await saveTrial(entry); }
      catch (error) { lab.recording = pending; throw error; }
      openTrial(entry);
      await refresh();
    } catch (error) { fail(error); }
    finally { setBusy(false); }
  }

  async function archiveCurrent() {
    try {
      await saveTrial(trial);
      await refresh();
      setNotice('Trial saved to the local archive.');
    } catch (error) { fail(error); }
  }

  async function remove(id: string) {
    try {
      await deleteTrial(id);
      setDeleting(null);
      await refresh();
    } catch (error) { fail(error); }
  }

  function exportTrial(format: 'json' | 'csv' | 'common9' | 'emg' | 'aligned') {
    const record = trial.record;
    try {
      if (format === 'json') {
        const id = targetId.trim() || record.trialId;
        const { subject, notes, mode, events, origin } = trial;
        const metadata: TrialMetadata = { subject, notes, mode, events, origin, acquisition: trial.acquisition };
        download(fileName(id) + '.json', encodeTrial(record, metadata, id), 'application/json;charset=utf-8');
      } else if (format === 'csv') {
        download(fileName(record.trialId) + '.csv', exportFrameCsv(record, trial.events), 'text/csv;charset=utf-8');
      } else if (format === 'common9') {
        download(fileName(record.trialId) + '.common9.csv', exportCommon9Csv(record), 'text/csv;charset=utf-8');
      } else {
        if (!trial.acquisition?.emg.length) throw new Error('This trial contains no EMG data.');
        download(fileName(record.trialId) + '.' + format + '.csv', format === 'emg' ? exportEmgCsv(trial.acquisition) : exportAlignedCsv(trial.acquisition), 'text/csv;charset=utf-8');
      }
    } catch (error) { fail(error); }
  }

  const pairingState = lab.connected ? 'Connected' : lab.paired ? 'Waiting' : 'Disconnected';
  const recordingPhase = lab.recording && phaseAt(lab.recording.events, lab.recording.samples.at(-1)?.t ?? 0);
  const seek = (time: number) => { setPlaying(false); setCursor(time); };
  const replayStatus = trial.origin === 'virtual' ? trial.id === demo.id ? 'Synthetic example' : 'Virtual recording' : trial.origin === 'matlab-fixture' ? 'MATLAB fixture' :
    trial.origin === 'matlab-body' ? 'MATLAB body reference' : trial.origin === 'matlab-unverified' ? 'Reference unverified' :
      trial.origin === 'serial' ? 'USB serial recording' : trial.origin === 'ble' ? 'Bluetooth LE recording' : 'Imported trial';

  return <div className="application" onDragOver={(event) => {
    if (tab === 'Annotate') return;
    if ([...event.dataTransfer.types].includes('Files')) { event.preventDefault(); if (!lab.recording) setDragOver(true); }
  }} onDragLeave={(event) => { if (!(event.relatedTarget instanceof Node) || !event.currentTarget.contains(event.relatedTarget)) setDragOver(false); }}
  onDrop={(event) => {
    if (tab === 'Annotate') return;
    event.preventDefault(); setDragOver(false);
    const [file] = event.dataTransfer.files;
    if (file && !lab.recording) void importPose(file);
  }}>
    <header className="toolbar">
      <div className="brand"><span className="brand-mark"><Box size={24} strokeWidth={2.3} /></span>
        <h1>IMU Render Lab</h1><span className="course">BME3201</span>
      </div>
      <Choice items={['Live', 'Replay', 'Annotate'] as const} value={tab} onChange={selectTab} label="Workspace" disabled={Boolean(lab.recording)} />
      <div className="spacer" />
      {tab !== 'Annotate' && <div className="header-actions">
        <FileChoice accept=".json,.csv" disabled={Boolean(lab.recording)} onFile={importPose}><FileUp size={16} /> Import data</FileChoice>
        <button disabled={Boolean(lab.recording)} onClick={() => archiveDialog.current?.showModal()}><Archive size={16} /> Archive</button>
      </div>}
      {tab !== 'Annotate' && <div className="source-toolbar">
        <button type="button" disabled={busy || Boolean(lab.recording)} onClick={() => lab.paired ? void disconnect() : sourceDialog.current?.showModal()}>
          <Cable size={16} /> {lab.paired ? 'Disconnect' : 'Connect'} {!lab.paired && <ChevronDown size={13} />}
        </button>
        <span className="connection" title={lab.detail}><i className={lab.connected ? 'dot ok' : lab.paired ? 'dot lost' : 'dot'} /> {pairingState}</span>
      </div>}
    </header>

    {notice && <div className="notice" role="status"><span>{notice}</span><button className="icon-button" aria-label="Dismiss message" onClick={() => setNotice('')}><X size={16} /></button></div>}
    {dragOver && <div className="drop-target">Drop a pose JSON or CSV to replay</div>}

    <AnnotationWorkspace active={tab === 'Annotate'} />
    <main className="workbench" hidden={tab === 'Annotate'}>
      <div className="workspace">
        <Panel title="3D Pose" className="pose-panel" extra={<div className="pose-controls">
          <Choice items={['Front', 'Side', 'Top', 'Orbit'] as const} value={view} onChange={setView} label="Camera view" />
          <Choice items={['L', 'R'] as const} value={currentSide === 'left' ? 'L' : 'R'} onChange={selectSide} label="Arm side" disabled={live && locked} />
        </div>}>
          <div className="scene">
            <Suspense fallback={<div className="scene-fallback">Loading 3D view…</div>}>
              <PoseScene pose={pose} side={currentSide} angles={angles} deskZ={reference?.deskZ ?? -.15} view={view} highlight={highlight}
                time={fallback ? 0 : frame.t} status={fallback ? undefined : frame.status}
                retainedPose={!live && replayScope.referenceValid ? reference ? applyCalibration(replayScope.q, reference.offsets) : replayScope.q : undefined}
                contextKey={live ? `live-${fallback}-${lab.paired}-${lab.counters.resets}-${lab.referenceSince ?? 'none'}` : `replay-${trial.id}-${replayScope.segment}`} />
            </Suspense>
            <div className="scene-caption"><i className={fallback || !live ? 'dot example' : lab.connected ? 'dot ok' : 'dot lost'} />
              {fallback ? 'Synthetic preview' : needsReference ? 'Reference required' : live ? lab.detail : !replayScope.referenceValid ? 'Clock changed · reference unavailable' : replayStatus}
            </div>
            {needsReference && <div className="reference-prompt" role="status">
              <strong>Set body reference</strong>
              <span>{modes[lab.mode].directions}</span>
              {capture ? <span>{capture.message} {capture.remaining.toFixed(1)} s</span>
                : <button className="secondary" disabled={locked} onClick={() => calibrate('reference')}>Set reference</button>}
            </div>}
            <div className="axis-key"><span>X</span> forward <span>Y</span> left <span>Z</span> up</div>
          </div>
        </Panel>

        <Panel title="Signals" className="chart-panel" extra={<Choice items={['EMG', 'Angles'] as const} value={signal} onChange={setSignal} label="Signal display" />}>
          {signal === 'EMG' ? <EmgChart samples={live ? liveEmg : replayEmg} end={signalEnd} cursor={!live ? cursor : undefined} /> :
            <Graph points={plotPoints} rotations={plotRotations} start={plotStart} end={plotEnd} highlight={highlight}
              cursor={!live ? cursor : undefined} seek={!live ? seek : undefined} />}
          {!live ? <>
            <div className="playback">
              <button className="primary icon-button play" aria-label={playing ? 'Pause' : 'Play'} disabled={replayEnd === replayStart} onClick={() => {
                if (!playing && cursor >= replayEnd) setCursor(replayStart);
                setPlaying(!playing);
              }}>{playing ? <Pause size={17} fill="currentColor" /> : <Play size={17} fill="currentColor" />}</button>
              <output>{cursor.toFixed(2)} / {replayEnd.toFixed(2)} s</output>
              <input aria-label="Playback time" type="range" min={replayStart} max={replayEnd} value={cursor} step=".001"
                onChange={(event) => seek(+event.target.value)} />
              <select aria-label="Playback speed" value={speed} onChange={(event) => setSpeed(+event.target.value)}>
                <option value=".25">0.25×</option><option value=".5">0.5×</option><option value="1">1×</option>
              </select>
            </div>
            <div className="phase-track">
              {baPhases.map((phase) => {
                const start = intervals.find((interval) => interval.phase === phase)?.start;
                return <button key={phase} disabled={start === undefined} className={phaseAt(trial.events, cursor) === phase ? 'phase active' : 'phase'}
                  onClick={() => start !== undefined && seek(start)}>{phases[phase]}</button>;
              })}
            </div>
            {trial.events.some((event) => event.phase === 'MARK') && <div className="markers">{trial.events.filter((event) => event.phase === 'MARK')
              .map((event, i) => <button key={i} onClick={() => seek(event.t)}><Flag size={13} /> {event.t.toFixed(2)} s</button>)}</div>}
          </> : lab.recording ? <div className="phase-track">
            {baPhases.map((phase, index) => <button key={phase} className={recordingPhase === phase ? 'phase active' : 'phase'}
              onClick={() => lab.mark(phase)} title={String(index + 1)}>{phases[phase]} <kbd>{index + 1}</kbd></button>)}
            <button onClick={() => lab.mark('MARK')}><Flag size={14} /> <kbd>M</kbd></button>
          </div> : fallback ? <div className="phase-track">{baPhases.map((phase) =>
            <button key={phase} onClick={() => {
              openTrial(demo);
              setCursor(demo.events.find((event) => event.phase === phase)!.t);
            }}>{phases[phase]}</button>)}
            <button onClick={() => openTrial(demo)}><Play size={14} /> Replay example</button>
          </div> : null}
        </Panel>
      </div>

      <aside className="inspector">
        <Panel title="Joint angles" className="angle-panel">
          {angleKeys.map((key) => <button key={key} className="angle-row" aria-pressed={selected === key}
            onClick={() => setSelected(selected === key ? null : key)}
            onPointerEnter={() => setHovered(key)} onPointerLeave={() => setHovered(null)}>
            <span className="angle-dot" style={{ background: angleStyle[key].color }} />
            <span>{angleStyle[key].label}</span><strong>{displayNumber(angles[key])}</strong>
          </button>)}
          <div className="angle-row rotation-row" title="Estimated axial rotation relative to this recording’s explicit body reference. Pronation positive; no independent wrist or finger tracking.">
            <span className="angle-dot" style={{ background: rotationStyle.color }} />
            <span>{rotationStyle.label}<small>Estimated · relative to reference</small></span><strong>{displayNumber(rotation)}</strong>
          </div>
          {!rotationZero && <p className="hint">Rotation requires a saved neutral reference.</p>}
          {!fallback && live && !reference && lab.hasData && <p className="hint">Set a reference posture to measure joint angles.</p>}
        </Panel>
        <Panel title="Sensors" extra={live && <span className="rate"><Activity size={15} /> {lab.rate} Hz</span>} className="sensor-panel">
          {segmentIds.map((id, index) => <div key={id} className="sensor-row">
            <span>{names[index]}</span><span className={'sensor-status ' + status[id]}
              title={live && status[id] === 'missing' && lab.diagnostics?.configured[index] === false
                ? 'Startup initialization failed; this sensor is not being polled. Use Recover IMUs under USB Serial diagnostics.' : undefined}>
              <i className={'dot ' + status[id]} /> {live && status[id] === 'missing' && lab.diagnostics?.configured[index] === false ? 'init failed' : status[id]}</span>
            {live && <span className="sensor-errors" title="I²C failures / retries">{lab.diagnostics?.failures[index] ?? '—'} / {lab.diagnostics?.retries[index] ?? '—'}</span>}
          </div>)}
          {live && <div className="sensor-footer">
            <span>I²C failures / retries</span><span>Skipped {lab.counters.skipped} · Invalid {lab.counters.invalid}</span>
          </div>}
          {live && lab.paired && <details className="diagnostics"><summary>Serial diagnostics</summary>
            <p>{lab.connectionKind === 'ble' ? 'Bluetooth LE · binary v1' : lab.connectionKind === 'virtual' ? 'Virtual hardware' : '921600 baud'} · {lab.counters.resets} acquisition resets · shared ESP32 timestamps</p>
            <p>EMG {lab.emgRate} SPS · missing {lab.emgMissing} · invalid {lab.emgInvalid}</p>
            <p>Clipped readings {lab.counters.clipping.join(' / ')}</p>{lab.comment && <p>{lab.comment}</p>}
            {lab.connectionKind === 'usb' && <button disabled={busy || locked || !lab.connected || !['T','N'].includes(lab.emgMode ?? '')}
              title="Bench only. Reinitializes the IMUs; a new body reference is required."
              onClick={() => { void lab.recoverImus().catch(fail); }}>Recover IMUs</button>}
          </details>}
        </Panel>
        {live && <Panel title="EMG input" className="emg-input-panel" extra={<span className="quiet">{lab.emgRate} SPS</span>}>
          <label className="form-line"><span>ADS mode</span><select aria-label="ADS input mode" disabled={!lab.connected || locked} value={lab.emgMode ?? 'T'}
            onChange={(event) => { void lab.setEmgMode(event.target.value as EmgMode).catch(fail); }}>
            <option value="T">Internal test</option><option value="N">Input short</option><option value="E">External / bench only</option>
          </select></label>
          <p className="hint">{lab.emgMask === 63 ? 'CH1–6 active' : lab.emgMask === 1 ? 'CH1 active · CH2–6 reserved' : 'Waiting for channel status'} · Shared device time. Bench only.</p>
        </Panel>}
        {live ? <>
          <Panel title="Calibration" className="calibration-panel" extra={<span className="quiet">
            Gyro {lab.intrinsics.gyro_valid.filter(Boolean).length}/3 · Accel {lab.intrinsics.accel_valid.filter(Boolean).length}/3
          </span>}>
            <label className="form-line"><span>Posture</span><select disabled={locked} value={lab.mode} onChange={(event) => {
              lab.mode = event.target.value as ReferenceMode;
              setPaint((value) => value + 1);
            }}>{referenceModes.map((mode) => <option key={mode} value={mode}>{modes[mode].label}</option>)}</select></label>
            <p className="hint">{modes[lab.mode].directions}</p>
            {lab.mode === 'forward-reach' && <div className="mounts">{names.map((name, i) =>
              <label key={name}>{name}<select aria-label={name + ' forward axis'} disabled={locked} value={lab.axes[i]} onChange={(event) => {
                lab.axes[i] = event.target.value as MountAxis;
                setPaint((value) => value + 1);
              }}>{mountAxes.map((axis) => <option key={axis}>{axis}</option>)}</select></label>)}</div>}
            <div className="calibration-actions">
              <button className="secondary" disabled={locked || !lab.connected || !lab.hasData} onClick={() => calibrate('reference')}>Set reference</button>
              <button disabled={locked || !lab.connected || !lab.hasData} onClick={() => calibrate('gyro')}>Gyro zero</button>
            </div>
            {capture && <div className="capture" role="status"><p>{capture.message} <strong>{capture.remaining.toFixed(1)} s</strong></p>
              <button onClick={() => { lab.capture = undefined; setPaint((value) => value + 1); }}>Cancel</button></div>}
            {!capture && lab.message && <p className="hint" role="status">{lab.message}</p>}
            {age !== undefined && <div className={referenceDrift ? 'drift reference-age' : 'reference-age'}>
              <span>{referenceDrift ? 'Heading drift may accumulate' : 'Reference age'} · {Math.floor(age)} s</span>
              {referenceDrift && <button disabled={locked || !lab.connected} onClick={() => calibrate('reference')}>Recalibrate</button>}
            </div>}
            <div className="calibration-files">
              <FileChoice accept=".json" disabled={locked} onFile={importCalibration}>Import calibration</FileChoice>
              <button onClick={() => download('sensor_calibration.json', JSON.stringify(lab.intrinsics, null, 2), 'application/json')}>Save JSON</button>
            </div>
          </Panel>
          {lab.virtual && <Panel title="Virtual controls" className="virtual-panel">
            <label className="form-line"><span>Motion</span><select value={motion} onChange={(event) => {
              const value = event.target.value as VirtualMotion;
              lab.virtual?.setMotion(value);
              setMotion(value);
            }}>{Object.entries(virtualMotions).map(([value, label]) => <option key={value} value={value}>{label}</option>)}</select></label>
            <div className="virtual-actions">{names.map((name, index) =>
              <button key={name} onClick={() => lab.virtual?.dropout(index)} title={'Drop ' + name + ' for 900 ms'}>Drop {name.toLowerCase()}</button>)}
              <button onClick={() => lab.virtual?.reconnect()}>Reconnect</button>
            </div>
          </Panel>}
          <Panel title="Trial recording" className="record-panel" extra={lab.recording && <span className="recording-label">● {sampleCount} frames</span>}>
            {lab.recording?.interrupted && <p className="hint" role="alert">{lab.recording.interrupted}</p>}
            <label className="form-line"><span>Subject</span><input value={subject} onChange={(event) => setSubject(event.target.value)} placeholder="Participant ID" /></label>
            <label className="form-line notes"><span>Notes</span><textarea value={notes} onChange={(event) => setNotes(event.target.value)} rows={2} /></label>
            {lab.recording ? <button className="primary record-button" disabled={busy || !sampleCount} onClick={stop}><CircleDot size={19} /> Stop and save</button>
              : <button className="primary record-button" disabled={busy || locked || !lab.connected || !lab.reference} onClick={record}><Circle size={19} /> Record trial</button>}
          </Panel>
        </> : <>
          <Panel title="Trial" className="replay-inspector" extra={trial.mode && <span className="quiet">{modes[trial.mode].label}</span>}>
            <p className="trial-name">{trial.subject || trial.record.trialId}</p>
            {trial.notes && <p className="hint">{trial.notes}</p>}
            <p className="hint">{trial.record.samples.length.toLocaleString()} frames · {replayStatus}</p>
            {trial.id !== demo.id && !archive.some((item) => item.id === trial.id) && <button onClick={archiveCurrent}><Plus size={15} /> Save to archive</button>}
          </Panel>
          {trial.assessment && <Panel title="Kinematics" className="assessment-panel" extra={<strong>{trial.assessment.score ?? '—'} / 100</strong>}>
            <dl>
              <dt>Peak abduction</dt><dd>{displayNumber(trial.assessment.abductionPeak)} {trial.assessment.abductionAlert && <span className="alert">Alert</span>}</dd>
              <dt>Elbow ROM</dt><dd>{displayNumber(trial.assessment.elbowRom)}</dd>
              <dt>Hold SD / transfer variation</dt><dd>{displayNumber(trial.assessment.holdSd)} / {displayNumber(trial.assessment.transportVariation)}</dd>
              <dt>Trunk forward / lateral peak</dt><dd>{displayNumber(trial.assessment.trunkForwardPeak)} / {displayNumber(trial.assessment.trunkLateralPeak)}</dd>
              <dt>Shoulder–elbow IC</dt><dd>{trial.assessment.shoulderElbowIC?.toFixed(3) ?? '—'}</dd>
              <dt>Complete pose coverage</dt><dd>{Math.round(trial.assessment.validFraction * 100)}%</dd>
            </dl>
            <div className="phase-durations">{baPhases.map((phase) => <span key={phase}>{phases[phase]} {trial.assessment!.durations[phase].toFixed(1)} s</span>)}</div>
            <p className="hint">Exploratory score. Requires a reference and transfer phase.</p>
          </Panel>}
          <Panel title="Export" className="export-panel">
            <label className="form-line"><span>JSON trial ID</span><input value={targetId} onChange={(event) => setTargetId(event.target.value)} placeholder={trial.record.trialId} /></label>
            <p className="hint">For Motion Lab import, use the selected trial’s ID.</p>
            <div className="export-actions">
              <button className="secondary" onClick={() => exportTrial('json')}><Download size={15} /> IMU JSON</button>
              <button onClick={() => exportTrial('csv')}>Frame CSV</button>
              <button onClick={() => exportTrial('common9')}>common9 CSV</button>
              <button disabled={!trial.acquisition?.emg.length} onClick={() => exportTrial('emg')}>EMG CSV</button>
              <button disabled={!trial.acquisition?.emg.length} onClick={() => exportTrial('aligned')}>Aligned CSV</button>
            </div>
          </Panel>
        </>}
      </aside>
    </main>

    <dialog ref={sourceDialog} className="dialog">
      <header><h2>Connect source</h2><button className="icon-button" aria-label="Close" onClick={() => sourceDialog.current?.close()}><X size={18} /></button></header>
      <label className="form-line"><span>Source</span><select value={source} onChange={(event) => setSource(event.target.value as 'usb' | 'ble' | 'virtual')}>
        <option value="usb">ESP32 · USB serial</option><option value="ble">ESP32 · Bluetooth LE</option><option value="virtual">Virtual hardware</option>
      </select></label>
      {source === 'usb' ? <p className="hint">Select the ESP32 COM port. The stream runs at 921600 baud.</p> : source === 'ble' ?
        <p className="hint">Select BME3201-xxxxxx. Six EMG channels + three IMUs use device timestamps. USB remains available.</p> :
        <label className="form-line"><span>Motion</span><select value={motion} onChange={(event) => setMotion(event.target.value as VirtualMotion)}>
          {Object.entries(virtualMotions).map(([value, label]) => <option key={value} value={value}>{label}</option>)}
        </select></label>}
      {notice && <p className="hint" role="alert">{notice}</p>}
      <div className="dialog-actions">{source === 'virtual' && <FileChoice accept=".csv,.txt,.log" disabled={busy} onFile={(file) => void connect('virtual', file)}>Play serial file</FileChoice>}
        <button className="primary" disabled={busy} onClick={() => void connect()}>{busy ? 'Connecting…' : 'Connect'}</button>
      </div>
    </dialog>

    <dialog ref={archiveDialog} className="dialog archive-dialog">
      <header><h2>Trial archive</h2><button className="icon-button" aria-label="Close" onClick={() => { setDeleting(null); archiveDialog.current?.close(); }}><X size={18} /></button></header>
      <label className="search"><Search size={16} /><input aria-label="Search trials" placeholder="Search subject, trial ID or notes" value={search} onChange={(event) => setSearch(event.target.value)} /></label>
      {archiveMatches.length ? <ul>{archiveMatches.map((item) => <li key={item.id}>
        <div><strong>{item.subject || item.record.trialId}</strong><span>{new Date(item.created).toLocaleString()} · {item.record.side} · {item.record.samples.length} frames</span></div>
        {deleting === item.id ? <>
          <button className="danger" onClick={() => void remove(item.id)}>Delete</button><button onClick={() => setDeleting(null)}>Cancel</button>
        </> : <>
          <button onClick={() => openTrial(item)}>Open</button><button className="icon-button" aria-label={'Delete ' + (item.subject || item.record.trialId)} onClick={() => setDeleting(item.id)}><Trash2 size={16} /></button>
        </>}
      </li>)}</ul> : <p className="hint">{archive.length ? 'No trials match the search.' : 'Saved trials will appear here.'}</p>}
    </dialog>
  </div>;
}
