"""Analyze saved out-of-fold wrist speed. No model loading or training."""
import ast
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'model_results/v3_2_BA_HM_HH_emg6_split3201_student3201_r01'
OUT = SOURCE / 'results/sparc_phase_analysis'
METHODS = {'Student_Direct': ('baseline', 'Student_Direct'), 'v3.2 A': ('baseline', 'Student_KD'), 'v3.2 B': ('amplitude', 'Student_KD')}
COLORS = {'Student_Direct': '#287A9B', 'v3.2 A': '#C17C36', 'v3.2 B': '#765799'}
PHASES = ['Outward', 'Apex', 'Return']
TASKS = ['BA', 'HM', 'HH']
HZ = 50
_tf_path = ROOT / 'Code/task_features.py'
if not _tf_path.exists():
    _tf_path = ROOT / 'Code/v1/task_features.py'
source_code = _tf_path.read_text()
function = next(n for n in ast.parse(source_code).body if isinstance(n, ast.FunctionDef) and n.name == 'sparc')
namespace = {'np': np, 'HZ': HZ}
exec(compile(ast.Module(body=[function], type_ignores=[]), '<existing SPARC>', 'exec'), namespace)
sparc = namespace['sparc']


def runs(labels, phase):
    edges = np.diff(np.r_[False, labels == phase, False].astype(int))
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))


def select_span(labels, phase):
    segments = runs(labels, phase)
    return max(segments, key=lambda x: x[1] - x[0]) if segments else None


def score(speed, span):
    if span is None:
        return np.nan
    return sparc(speed[span[0]:span[1]], fs=HZ, cutoff=10., amplitude=.05)


def rho(x, y):
    return float(spearmanr(x, y).statistic) if len(x) >= 3 and np.std(x) > 1e-10 and np.std(y) > 1e-10 else np.nan


def interval(values):
    values = np.asarray(values, float)
    rng = np.random.default_rng(3201)
    samples = rng.choice(values, (4000, len(values)), replace=True).mean(1)
    return np.quantile(samples, [.025, .975])


def save(frame, name):
    frame.to_csv(OUT / name, index=False, encoding='utf-8-sig')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    records, provenance, trajectories, reference, jitter = [], [], {}, {}, []
    for method, (arm, model) in METHODS.items():
        files = sorted((SOURCE / arm / 'frame_predictions').glob(f'*_{model}.npz'))
        assert len(files) == 5
        seen = set()
        for path in files:
            provenance.append(dict(method=method, path=str(path.relative_to(SOURCE)), sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
            with np.load(path, allow_pickle=False) as z:
                assert int(z['sample_rate_hz']) == HZ
                assert list(z['dense_columns']) == ['td_displacement_m', 'wrist_speed_m_s']
                assert list(z['phase_names']) == PHASES
                for j, tid in enumerate(z['trial_id']):
                    assert tid not in seen
                    seen.add(str(tid))
                    a, b = z['offsets'][j:j + 2]
                    y = z['truth_dense'][a:b, 1].astype(float)
                    v = z['pred_dense'][a:b, 1].astype(float)
                    truth = z['phase_truth'][a:b]
                    pred = z['phase_pred'][a:b]
                    assert np.isfinite(y).all() and np.isfinite(v).all() and (y >= 0).all() and (v >= 0).all()
                    assert len(v) == int(z['lengths'][j])
                    meta = {k: z[k][j].item() for k in ['subject', 'task', 'group', 'side', 'fold']}
                    if str(tid) in reference:
                        old = reference[str(tid)]
                        assert old[0] == meta and np.array_equal(y, old[1]) and np.array_equal(truth, old[2])
                    else:
                        reference[str(tid)] = (meta, y.copy(), truth.copy())
                    trajectories[(method, str(tid))] = (y.copy(), v.copy(), truth.copy(), pred.copy())
                    for phase, name in enumerate(PHASES):
                        ts = select_span(truth, phase)
                        assert len(runs(truth, phase)) == 1
                        ps = select_span(pred, phase)
                        gold = score(y, ts)
                        common = dict(method=method, trial_id=str(tid), phase=name, **meta,
                            reference_start_frame=int(ts[0]), reference_end_frame_exclusive=int(ts[1]),
                            reference_duration_s=(ts[1] - ts[0]) / HZ,
                            reference_sparc=gold, reference_peak_speed=float(y[ts[0]:ts[1]].max()),
                            reference_mean_speed=float(y[ts[0]:ts[1]].mean()),
                            predicted_mean_speed=float(v[ts[0]:ts[1]].mean()),
                            reference_p10_speed=float(np.percentile(y[ts[0]:ts[1]], 10)),
                            predicted_p10_speed=float(np.percentile(v[ts[0]:ts[1]], 10)),
                            predicted_phase_runs=len(runs(pred, phase)),
                            speed_mae=float(abs(y[ts[0]:ts[1]] - v[ts[0]:ts[1]]).mean()))
                        for boundary, span in [('optical', ts), ('predicted', ps)]:
                            value = score(v, span)
                            optical_same_window = score(y, span)
                            reason = 'missing_phase' if span is None else 'too_short' if span[1] - span[0] < 8 else 'nonfinite_sparc' if not np.isfinite(value + gold + optical_same_window) else 'ok'
                            row = dict(common, boundary=boundary, status=reason, predicted_sparc=value,
                                start_frame=span[0] if span else np.nan, end_frame_exclusive=span[1] if span else np.nan,
                                duration_s=(span[1] - span[0]) / HZ if span else np.nan,
                                optical_same_window_sparc=optical_same_window,
                                error=value - gold, absolute_error=abs(value - gold),
                                window_shape_error=value - optical_same_window,
                                reference_boundary_shift=optical_same_window - gold,
                                start_error_ms=(span[0] - ts[0]) * 1000 / HZ if span else np.nan,
                                end_error_ms=(span[1] - ts[1]) * 1000 / HZ if span else np.nan)
                            records.append(row)
                        if method == 'Student_Direct':
                            for frames in [2, 5]:
                                values = []
                                for ds in [-frames, 0, frames]:
                                    for de in [-frames, 0, frames]:
                                        span = (max(0, ts[0] + ds), min(len(y), ts[1] + de))
                                        if span[1] - span[0] >= 8:
                                            values.append(score(y, span))
                                values = np.array(values); values = values[np.isfinite(values)]
                                jitter.append(dict(trial_id=str(tid), phase=name, **meta, perturbation_ms=frames * 1000 / HZ,
                                    max_abs_sparc_change=float(np.max(abs(values - gold))) if len(values) else np.nan))
        assert len(seen) == 438
    df = pd.DataFrame(records)
    save(df, 'trial_phase_sparc.csv')
    save(pd.DataFrame(jitter), 'reference_boundary_sensitivity.csv')
    summaries, participants = [], []
    for (task, phase, boundary), block in df.groupby(['task', 'phase', 'boundary'], sort=False):
        for group in ['all', 'healthy', 'affected', 'nonaffected']:
            base = block if group == 'all' else block[block.group == group]
            # Same valid parent trials across all three methods, per phase and boundary.
            good = base[base.status == 'ok'].groupby('trial_id').method.nunique()
            matched = set(good[good == 3].index)
            for method in METHODS:
                original = base[base.method == method]
                valid = original[original.trial_id.isin(matched)]
                if valid.empty:
                    continue
                per = valid.groupby('subject').agg(mae=('absolute_error', 'mean'), bias=('error', 'mean'),
                    reference=('reference_sparc', 'mean'), predicted=('predicted_sparc', 'mean'))
                lo, hi = interval(per.mae); blo, bhi = interval(per.bias)
                within = [rho(g.reference_sparc, g.predicted_sparc) for _, g in valid.groupby('subject')]
                finite = [x for x in within if np.isfinite(x)]
                summaries.append(dict(task=task, phase=phase, boundary=boundary, group=group, method=method,
                    total_trials=len(original), individually_valid_trials=int(original.status.eq('ok').sum()),
                    matched_trials=len(valid), subjects=len(per), mae=per.mae.mean(), mae_ci_low=lo, mae_ci_high=hi,
                    bias=per.bias.mean(), bias_ci_low=blo, bias_ci_high=bhi,
                    reference_mean=per.reference.mean(), predicted_mean=per.predicted.mean(),
                    subject_mean_spearman=rho(per.reference, per.predicted),
                    within_subject_spearman_mean=np.mean(finite) if finite else np.nan,
                    within_subject_rank_evaluable=len(finite), fragmented_trials=int(original.predicted_phase_runs.gt(1).sum())))
                for subject, r in per.iterrows():
                    participants.append(dict(task=task, phase=phase, boundary=boundary, group=group, method=method, subject=subject, **r.to_dict()))
    summary = pd.DataFrame(summaries)
    save(summary, 'summary_by_task_phase.csv'); save(pd.DataFrame(participants), 'subject_phase_metrics.csv')
    controls = []
    for (task, phase, method), block in df.groupby(['task', 'phase', 'method']):
        a = block[block.boundary == 'optical'].set_index('trial_id')
        b = block[block.boundary == 'predicted'].set_index('trial_id')
        ids = a.index[(a.status == 'ok') & (b.loc[a.index, 'status'] == 'ok')]
        for group in ['all', 'affected']:
            selected = ids if group == 'all' else ids[a.loc[ids, 'group'] == group]
            if len(selected) == 0:
                continue
            c = a.loc[selected]; d = b.loc[selected]
            temporary = pd.DataFrame(dict(subject=c.subject, optical_error=c.absolute_error,
                predicted_error=d.absolute_error, boundary_increment=d.absolute_error - c.absolute_error,
                reference_boundary_abs=d.reference_boundary_shift.abs(), shape_same_window=d.window_shape_error.abs(),
                start_abs_ms=d.start_error_ms.abs(), end_abs_ms=d.end_error_ms.abs()))
            means = temporary.groupby('subject').mean(numeric_only=True).mean()
            controls.append(dict(task=task, phase=phase, method=method, group=group, matched_trials=len(selected), **means.to_dict()))
    save(pd.DataFrame(controls), 'boundary_error_decomposition.csv')
    sensitivity = []
    for boundary in ['optical', 'predicted']:
        base = df[(df.boundary == boundary) & (df.status == 'ok')]
        for seconds in [0, .5, 1.]:
            for strict in [False, True]:
                selected = base[(base.duration_s >= seconds) & ((base.predicted_phase_runs == 1) if strict and boundary == 'predicted' else True)]
                for (task, phase), block in selected.groupby(['task', 'phase']):
                    ids = block.groupby('trial_id').method.nunique(); ids = ids[ids == 3].index
                    for method, g in block[block.trial_id.isin(ids)].groupby('method'):
                        means = g.groupby('subject')[['absolute_error', 'error']].mean().mean()
                        sensitivity.append(dict(boundary=boundary, minimum_duration_s=seconds, strict_single_run=strict,
                            task=task, phase=phase, method=method, trials=len(g), subjects=g.subject.nunique(),
                            mae=means.absolute_error, bias=means.error))
    save(pd.DataFrame(sensitivity), 'duration_and_fragment_sensitivity.csv')
    differences = []
    for (task, phase, boundary, group), block in pd.DataFrame(participants).groupby(['task', 'phase', 'boundary', 'group']):
        for first, second in [('Student_Direct', 'v3.2 A'), ('v3.2 A', 'v3.2 B'), ('Student_Direct', 'v3.2 B')]:
            a = block[block.method == first].set_index('subject').mae.sort_index()
            b = block[block.method == second].set_index('subject').mae.sort_index()
            assert a.index.equals(b.index)
            delta = b - a; low, high = interval(delta)
            differences.append(dict(task=task, phase=phase, boundary=boundary, group=group,
                comparison=second + ' minus ' + first, subjects=len(delta), mae_difference=delta.mean(),
                conditional_ci_low=low, conditional_ci_high=high, improved_subjects=int((delta < 0).sum())))
    save(pd.DataFrame(differences), 'paired_model_differences.csv')
    # Reference implementation checks use analytic signals only; plotted data are saved observations.
    check_speed = np.exp(-np.linspace(-3, 3, 100) ** 2)
    assert np.isclose(sparc(check_speed), sparc(1.7 * check_speed), atol=1e-12)
    assert np.isnan(sparc(np.zeros(100))) and np.isnan(sparc(np.ones(7)))
    assert len(df) == 3 * 438 * 3 * 2
    plot_results(summary, df, trajectories)
    checks = dict(methods=list(METHODS), trials_per_method=438, subjects=20, folds=5, sampling_hz=HZ,
        sparc=dict(cutoff_hz=10, amplitude_threshold=.05, padlevel=4, minimum_samples=8),
        predicted_boundary='Longest contiguous argmax run for each phase; ties choose earliest. Other runs counted, never concatenated.',
        truth_comparison='Every estimate compared to optical speed SPARC on the original optical interval.',
        aggregates='Trials averaged within subject, then subjects equally weighted. Paired valid records across methods.',
        intervals='4000 participant bootstrap resamples, seed 3201, conditional on saved five-fold models.',
        source_files=provenance, sparc_source_sha256=hashlib.sha256(source_code.encode()).hexdigest())
    (OUT / 'analysis_manifest.json').write_text(json.dumps(checks, indent=2) + '\n')
    print(summary[(summary.group == 'all')].to_string(index=False))
    print('Saved', OUT)


def plot_results(summary, df, trajectories):
    # Quantitative grid. Claim: path-loss improvements need independent phase-SPARC verification.
    # Each dot is a subject-macro mean; intervals are conditional participant bootstrap CIs.
    plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['DejaVu Sans'], 'font.size': 9, 'axes.spines.top': False,
        'axes.spines.right': False, 'svg.fonttype': 'none', 'pdf.fonttype': 42, 'legend.frameon': False})
    fig, axes = plt.subplots(2, 3, figsize=(10.2, 6.2), sharex=True, layout='constrained')
    for col, task in enumerate(TASKS):
        for row, boundary in enumerate(['optical', 'predicted']):
            ax = axes[row, col]
            for k, method in enumerate(METHODS):
                g = summary[(summary.task == task) & (summary.group == 'all') & (summary.boundary == boundary) & (summary.method == method)].set_index('phase').loc[PHASES]
                x = np.arange(3) + (k - 1) * .18
                ax.errorbar(x, g.mae, yerr=[g.mae - g.mae_ci_low, g.mae_ci_high - g.mae], fmt='o',
                    markersize=4, capsize=2, color=COLORS[method], label=method)
            ax.set_title(f'{chr(97 + row * 3 + col)}  {task} · {boundary} boundaries', loc='left', fontsize=10)
            ax.set_xticks(range(3), PHASES); ax.set_ylabel('SPARC MAE'); ax.set_ylim(bottom=0)
            ax.grid(axis='y', color='.91', linewidth=.6)
    for col, task in enumerate(TASKS):
        limit = summary[(summary.task == task) & (summary.group == 'all')].mae_ci_high.max() * 1.1
        for row in range(2):
            axes[row, col].set_ylim(0, limit)
    fig.supxlabel('Subject-macro MAE; 20 participants; conditional 95% participant-bootstrap intervals', fontsize=8)
    axes[0, 0].legend(fontsize=8)
    export(fig, 'sparc_model_comparison')
    selection, curve_source = [], []
    for kind in ['typical', 'large_apex_bias']:
        fig, axes = plt.subplots(3, 2, figsize=(11, 8), layout='constrained')
        for row, task in enumerate(TASKS):
            candidates = df[(df.method == 'v3.2 B') & (df.task == task) & (df.phase == 'Apex') & (df.boundary == 'optical') & (df.group == 'affected') & (df.status == 'ok')].sort_values('trial_id')
            if kind == 'typical':
                chosen = candidates.iloc[np.argmin(abs(candidates.error - candidates.error.median()))]
            else:
                chosen = candidates.loc[candidates.error.idxmax()]
            tid = chosen.trial_id
            selection.append(dict(figure=kind, task=task, trial_id=tid, subject=chosen.subject,
                group=chosen.group, selection_rule='Affected trial nearest median B signed Apex error within task' if kind == 'typical' else 'Affected trial with maximum positive B Apex error within task'))
            y, _, truth, _ = trajectories[('v3.2 B', tid)]
            span = select_span(truth, 1); t = np.arange(len(y)) / HZ
            for col in [0, 1]:
                ax = axes[row, col]; ax.plot(t, y, color='#23272B', linewidth=1.6, label='Optical reference')
                for method in METHODS:
                    v = trajectories[(method, tid)][1]
                    ax.plot(t, v, color=COLORS[method], linewidth=1.1, label=method)
                ax.axvspan(span[0] / HZ, span[1] / HZ, color='#D8E4EB', alpha=.55)
                if col == 0:
                    ax.set_title(f'{task} · {tid}', fontsize=9, loc='left')
                    ax.set_xlim(t[0], t[-1])
                else:
                    ax.set_xlim(max(0, span[0] / HZ - .18), min(t[-1], span[1] / HZ + .18))
                    for k, method in enumerate(METHODS):
                        pred = trajectories[(method, tid)][3]; ps = select_span(pred, 1)
                        if ps:
                            ax.axvline(ps[0] / HZ, color=COLORS[method], linestyle=':', linewidth=.8)
                            ax.axvline(ps[1] / HZ, color=COLORS[method], linestyle=':', linewidth=.8)
                    ax.set_title('Apex detail · shaded reference / dotted predicted bounds', fontsize=8, loc='left')
                ax.set_xlabel('Time from trial start (s)'); ax.set_ylabel('Wrist speed (m/s)')
                ax.set_ylim(bottom=0)
            if row == 0:
                axes[row, 0].legend(fontsize=8)
            for i in range(len(t)):
                curve_source.append(dict(figure=kind, trial_id=tid, task=task, time_s=t[i], optical_speed=y[i],
                    direct_speed=trajectories[('Student_Direct', tid)][1][i], A_speed=trajectories[('v3.2 A', tid)][1][i],
                    B_speed=trajectories[('v3.2 B', tid)][1][i], reference_phase=int(truth[i])))
        export(fig, f'wrist_speed_{kind}')
    save(pd.DataFrame(selection), 'selected_curve_examples.csv')
    save(pd.DataFrame(curve_source), 'curve_figure_source_data.csv')


def export(fig, name):
    fig.savefig(OUT / f'{name}.png', dpi=300)
    fig.savefig(OUT / f'{name}.pdf')
    fig.savefig(OUT / f'{name}.svg')
    plt.close(fig)


if __name__ == '__main__':
    main()
