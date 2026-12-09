import { useEffect, useMemo, useRef, useState, type ChangeEvent } from 'react';
import { Download, FileUp, MousePointer2, Plus, RotateCcw, Trash2, Undo2, ZoomIn } from 'lucide-react';
import { annotationDocument, annotationLabels, annotationsCsv, makeInterval, nearestSample, parseSignalRows,
  readAnnotations, splitSignalRuns, type AnnotationLabel, type Interval, type SignalFile } from '../annotation/data.ts';
import { envelopeChannels } from '../annotation/processing.ts';
import AnnotationChart from './AnnotationChart.tsx';

const titles: Record<AnnotationLabel, string> = { TRIAL: 'Trial', REST: 'Rest', GRIP: 'Grip', REACH: 'Reach',
  LIFT_TRANSFER: 'Lift / transfer', RETURN: 'Return', ARTIFACT: 'Artifact', OTHER: 'Other' };
const errorText = (error: unknown) => error instanceof Error ? error.message : String(error);
const draftKey = (hash: string) => 'emg-annotations-draft-v1:' + hash;
const boundText = (time: number) => String(Number(time.toFixed(6)));
function download(name: string, text: string, type: string) {
  const url = URL.createObjectURL(new Blob([text], { type }));
  const a = document.createElement('a');a.href = url;a.download = name;a.click();setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export default function AnnotationWorkspace({ active }: { active: boolean }) {
  const [file, setFile] = useState<SignalFile | null>(null);
  const [runIndex, setRunIndex] = useState(0);
  const [view, setView] = useState<[number, number]>([0, 1]);
  const [cursor, setCursor] = useState(0);
  const [bounds, setBounds] = useState<[string, string]>(['', '']);
  const [label, setLabel] = useState<AnnotationLabel>('TRIAL');
  const [repetition, setRepetition] = useState(1);
  const [note, setNote] = useState('');
  const [intervals, setIntervals] = useState<Interval[]>([]);
  const [history, setHistory] = useState<Interval[][]>([]);
  const [editing, setEditing] = useState<string | null>(null);
  const [display, setDisplay] = useState<'Envelope' | 'Raw'>('Envelope');
  const [hp, setHp] = useState(30);
  const [message, setMessage] = useState('');
  const [loading, setLoading] = useState(false);
  const [draftState, setDraftState] = useState('');
  const input = useRef<HTMLInputElement>(null), annotationsInput = useRef<HTMLInputElement>(null);
  const run = file?.runs[runIndex];
  const envelope = display === 'Envelope' && Boolean(run && run.fs > 900);
  const values = useMemo(() => !run ? [] : envelope ? envelopeChannels(run, hp)
    : Array.from({ length: 6 }, (_, ch) => run.rows.map(row => row.uv[ch])), [run, envelope, hp]);
  const visibleIntervals = useMemo(() => intervals.filter(i => i.runId === run?.id), [intervals, run]);
  const selection: [number, number] = [Number(bounds[0]), Number(bounds[1])];

  useEffect(() => {
    if (!file) return;
    try {
      localStorage.setItem(draftKey(file.sha256), JSON.stringify(annotationDocument(file, intervals)));
      setDraftState('Draft saved locally');
    } catch { setDraftState('Draft storage unavailable — export JSON to keep labels'); }
  }, [file, intervals]);

  function select(a: number, b: number) { setBounds([boundText(a), boundText(b)]); }
  function chooseRun(index: number) {
    if (!file) return;const r = file.runs[index];setRunIndex(index);setView([r.start, r.end]);
    setCursor(r.start);setBounds(['', '']);setEditing(null);setMessage('');
  }
  function change(next: Interval[]) { setHistory(h => [...h.slice(-49), intervals]);setIntervals(next); }
  function undo() {
    if (!history.length) return;setIntervals(history.at(-1)!);setHistory(history.slice(0, -1));setEditing(null);setMessage('Last label change undone.');
  }
  async function openSource(source: File) {
    setLoading(true);setMessage('');
    try {
      const bytes = await source.arrayBuffer();
      const hash = [...new Uint8Array(await crypto.subtle.digest('SHA-256', bytes))].map(b => b.toString(16).padStart(2, '0')).join('');
      const parsed = parseSignalRows(new TextDecoder().decode(bytes));
      const runs = splitSignalRuns(parsed.rows);
      if (!runs.some(r => r.rows.length >= 2)) throw new Error('At least two continuous samples are required.');
      const loaded: SignalFile = { name: source.name, sha256: hash, bytes: bytes.byteLength, runs,
        samples: parsed.rows.length, kind: parsed.kind, synthetic: parsed.synthetic };
      let restored: Interval[] = [];let restoredMessage = '';
      try {
        const saved = localStorage.getItem(draftKey(hash));
        if (saved) { restored = readAnnotations(JSON.parse(saved), loaded);restoredMessage = 'Previous local draft restored.'; }
      } catch { restoredMessage = 'Local draft could not be restored. Import an exported annotation JSON if needed.'; }
      setFile(loaded);setRunIndex(0);setView([runs[0].start, runs[0].end]);setCursor(runs[0].start);
      setBounds(['', '']);setIntervals(restored);setHistory([]);setEditing(null);setRepetition(1);setNote('');
      setMessage(restoredMessage);
    } catch (error) { setMessage(errorText(error)); }
    finally { setLoading(false); }
  }
  async function loadLabels(source: File) {
    if (!file) return;
    try { const next = readAnnotations(JSON.parse(await source.text()), file);change(next);setEditing(null);setMessage('Annotations imported for this exact source file.'); }
    catch (error) { setMessage(errorText(error)); }
  }
  function chosen(event: ChangeEvent<HTMLInputElement>, load: (f: File) => void) {
    const file = event.target.files?.[0];event.target.value = '';if (file) load(file);
  }
  function save() {
    if (!run || !bounds[0].trim() || !bounds[1].trim()) { setMessage('Set a start and an end first.');return; }
    try {
      const interval = makeInterval(run, Number(bounds[0]), Number(bounds[1]), label, repetition, note, editing ?? crypto.randomUUID());
      const next = editing ? intervals.map(i => i.id === editing ? interval : i) : [...intervals, interval];
      next.sort((a, b) => file!.runs.findIndex(r => r.id === a.runId) - file!.runs.findIndex(r => r.id === b.runId) || a.start - b.start || a.end - b.end);
      change(next);setEditing(null);setBounds(['', '']);
      if (!editing && label === 'TRIAL') setRepetition(repetition + 1);
      setMessage('Saved for all six channels.');
    } catch (error) { setMessage(errorText(error)); }
  }
  function edit(interval: Interval) {
    const index = file!.runs.findIndex(r => r.id === interval.runId);if (index !== runIndex) chooseRun(index);
    setEditing(interval.id);select(interval.start, interval.end);setLabel(interval.label);setRepetition(interval.repetition);setNote(interval.note);
    setCursor(interval.start);
    if (interval.start < view[0] || interval.end > view[1] || index !== runIndex) {
      const r = file!.runs[index], margin = Math.max((interval.end - interval.start) * .25, .2);
      setView([Math.max(r.start, interval.start - margin), Math.min(r.end, interval.end + margin)]);
    }
    setMessage('Editing interval — adjust bounds, then Update interval.');
  }
  function zoom(a: number, b: number) {
    if (!run || b - a < 2 / (run.fs || 1000)) return;setView([Math.max(run.start, a), Math.min(run.end, b)]);
  }
  function zoomAround(factor: number) {
    if (!run) return;const span = Math.min(run.end - run.start, (view[1] - view[0]) * factor);
    const center = Math.max(view[0], Math.min(view[1], cursor));
    const a = Math.max(run.start, Math.min(run.end - span, center - span / 2));zoom(a, a + span);
  }
  useEffect(() => {
    if (!active || !run) return;
    const key = (event: KeyboardEvent) => {
      if (event.repeat || event.ctrlKey || event.metaKey || event.altKey ||
        (event.target instanceof HTMLElement && event.target.closest('input,select,textarea,[contenteditable]'))) return;
      if (event.key === '[') { setBounds(b => [boundText(cursor), b[1]]);event.preventDefault(); }
      if (event.key === ']') { setBounds(b => [b[0], boundText(cursor)]);event.preventDefault(); }
      if (event.key === 'Enter') { save();event.preventDefault(); }
      if (event.key === 'Escape') { setEditing(null);setBounds(['', '']);setMessage(''); }
      if (event.key === 'ArrowRight' || event.key === 'ArrowLeft') {
        const i = nearestSample(run, cursor), step = event.shiftKey ? Math.max(1, Math.round(run.fs * .1)) : 1;
        setCursor(run.times[Math.max(0, Math.min(run.times.length - 1, i + (event.key === 'ArrowRight' ? step : -step)))]);event.preventDefault();
      }
    };
    window.addEventListener('keydown', key);return () => window.removeEventListener('keydown', key);
  });

  function exportLabels(format: 'json' | 'csv') {
    if (!file) return;
    const stem = file.name.replace(/\.csv$|\.json$/i, '');
    download(stem + '.annotations.' + format, format === 'json' ? JSON.stringify(annotationDocument(file, intervals), null, 2)
      : annotationsCsv(file, intervals), format === 'json' ? 'application/json' : 'text/csv;charset=utf-8');
    setMessage('Choose a destination in the save dialog. The source recording is unchanged.');
  }

  return <main className="annotation-workspace" hidden={!active} onDragOver={event => { event.preventDefault();event.stopPropagation(); }}
    onDrop={event => { event.preventDefault();event.stopPropagation();const source = event.dataTransfer.files[0];if (source) void openSource(source); }}>
    <input type="file" hidden ref={input} onChange={event => chosen(event, f => void openSource(f))} />
    <input type="file" accept=".json" hidden ref={annotationsInput} onChange={event => chosen(event, f => void loadLabels(f))} />
    <header className="annotation-header">
      <div><h2>Label recording</h2><p className="hint">One interval · all six channels · shared device time</p></div>
      <div className="annotation-actions">
        <button className="primary" disabled={loading} onClick={() => input.current?.click()}><FileUp size={16} /> {loading ? 'Loading…' : 'Open recording'}</button>
        <button disabled={!file} onClick={() => annotationsInput.current?.click()}>Import labels</button>
        <button disabled={!file} onClick={() => exportLabels('json')}><Download size={15} /> Save labels</button>
        <button disabled={!file || !intervals.length} onClick={() => exportLabels('csv')}>Labels CSV</button>
      </div>
    </header>
    {message && <p className="annotation-message" role="status">{message}</p>}
    {!file || !run ? <section className="annotation-empty">
      <MousePointer2 size={34} /><h2>Open a saved EMG recording</h2>
      <p>EMG CSV, aligned CSV or combined IMU JSON. Files without an extension are accepted.</p>
      <p>Drag across any channel to select a range. Add a label and repeat number.</p>
      <p>Offline only. No device connection or body reference is needed.</p>
    </section> : <>
      <div className="annotation-info"><strong title={file.name}>{file.name}</strong>
        <span>{file.samples.toLocaleString()} samples / channel</span><span>{run.fs.toFixed(1)} SPS</span>
        <span>{file.synthetic ? 'Synthetic recording' : run.mode === 'T' ? 'Internal test — bench only' : run.mode === 'N' ? 'Shorted input — bench only' : 'External input · physiological origin unverified'}</span>
        <span className="annotation-draft">{draftState}</span>
      </div>
      <div className="annotation-layout">
        <section className="panel annotation-signals">
          <div className="annotation-chart-tools">
            <select aria-label="Continuous clock run" value={runIndex} onChange={e => chooseRun(Number(e.target.value))}>
              {file.runs.map((r, i) => <option key={r.id} value={i}>Segment {r.segment} · part {i + 1} · {r.start.toFixed(2)}–{r.end.toFixed(2)} s</option>)}
            </select>
            <select aria-label="Signal display" value={display} onChange={e => setDisplay(e.target.value as typeof display)}>
              <option>Envelope</option><option>Raw</option>
            </select>
            {envelope && <select aria-label="High pass cutoff" value={hp} onChange={e => setHp(Number(e.target.value))}><option value={30}>30–450 Hz</option><option value={20}>20–450 Hz</option></select>}
            <button disabled={!(selection[1] > selection[0])} onClick={() => zoom(...selection)}><ZoomIn size={14} /> Selection</button>
            <button aria-label="Zoom in" onClick={() => zoomAround(.5)}>+</button><button aria-label="Zoom out" onClick={() => zoomAround(2)}>−</button>
            <button onClick={() => zoom(run.start, run.end)}><RotateCcw size={13} /> Full</button>
          </div>
          <AnnotationChart run={run} values={values} view={view} selection={selection} intervals={visibleIntervals}
            cursor={cursor} envelope={envelope} onCursor={setCursor} onSelect={select} />
          <div className="annotation-pan"><span>{view[0].toFixed(3)} s</span>
            <input type="range" aria-label="Pan shared timeline" min={run.start} max={Math.max(run.start, run.end - (view[1] - view[0]))}
              step={1 / (run.fs || 1000)} value={view[0]} disabled={view[1] - view[0] >= run.end - run.start - .000001}
              onChange={e => { const a = Number(e.target.value);setView([a, a + view[1] - view[0]]); }} />
            <span>{view[1].toFixed(3)} s</span></div>
          <p className="hint">{envelope ? 'Offline RMS 250 ms · 50 Hz family notches · shaded edges: filter transients. ' : display === 'Envelope' ? 'Envelope unavailable below 900 SPS; showing raw samples. ' : 'Raw recorded voltage. '}
            Each channel scales separately{envelope ? ', excluding shaded edges' : ''}. Muscle names follow the previous mapping.</p>
          <p className="hint">Click: cursor · drag: select · <kbd>[</kbd> start · <kbd>]</kbd> end · <kbd>Enter</kbd> save · arrows: one sample</p>
          {file.runs.length > 1 && <p className="hint">{file.runs.length} separate runs. Current boundary: {run.reason}. Labels cannot cross gaps or clock restarts.</p>}
        </section>
        <aside className="annotation-sidebar">
          <section className="panel"><header className="panel-header"><h2>{editing ? 'Edit interval' : 'New interval'}</h2><span className="quiet">All CH1–6</span></header>
            <div className="annotation-cursor">Cursor <strong>{cursor.toFixed(3)} s</strong></div>
            <label className="form-line"><span>Repeat</span><input aria-label="Repeat number" type="number" min={1} value={repetition} onChange={e => setRepetition(Number(e.target.value))} /></label>
            <label className="form-line"><span>Label</span><select aria-label="Interval label" value={label} onChange={e => setLabel(e.target.value as AnnotationLabel)}>{annotationLabels.map(l => <option key={l} value={l}>{titles[l]}</option>)}</select></label>
            <label className="form-line"><span>Start (s)</span><input aria-label="Interval start" type="number" step=".001" value={bounds[0]} onChange={e => setBounds([e.target.value, bounds[1]])} /><button onClick={() => setBounds([boundText(cursor), bounds[1]])}>Set</button></label>
            <label className="form-line"><span>End (s)</span><input aria-label="Interval end" type="number" step=".001" value={bounds[1]} onChange={e => setBounds([bounds[0], e.target.value])} /><button onClick={() => setBounds([bounds[0], boundText(cursor)])}>Set</button></label>
            <label className="form-line"><span>Note</span><input aria-label="Interval note" value={note} onChange={e => setNote(e.target.value)} placeholder="Optional" /></label>
            <button className="primary record-button" onClick={save}><Plus size={16} />{editing ? 'Update interval' : 'Add interval'}</button>
            <div className="annotation-actions"><button onClick={() => { setEditing(null);setBounds(['', '']);setNote(''); }}>Clear selection</button>
              <button disabled={!history.length} onClick={undo}><Undo2 size={14} /> Undo</button></div>
            <p className="hint">Trial labels mark a whole repetition. Use Rest / Grip or movement phases for smaller intervals. Unlabelled time stays unlabelled.</p>
          </section>
          <section className="panel annotation-list"><header className="panel-header"><h2>Intervals</h2><span className="quiet">{intervals.length} saved</span></header>
            {!intervals.length && <p className="hint">Select a start and end, then Add interval.</p>}
            {intervals.map(i => <div key={i.id} className={'annotation-item ' + (editing === i.id ? 'selected' : '')}>
              <button className="annotation-item-main" onClick={() => edit(i)}><strong>{i.repetition} · {titles[i.label]}</strong><span>{i.start.toFixed(3)}–{i.end.toFixed(3)} s · {(i.end - i.start).toFixed(3)} s</span>
                <small>Segment {i.segment} · {i.runId}{i.note ? ' · ' + i.note : ''}</small></button>
              <button className="icon-button danger" aria-label={'Delete ' + titles[i.label] + ' ' + i.repetition} onClick={() => { change(intervals.filter(a => a.id !== i.id));if (editing === i.id) setEditing(null); }}><Trash2 size={15} /></button>
            </div>)}
          </section>
        </aside>
      </div>
    </>}
  </main>;
}
