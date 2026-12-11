"""Participant-paired SPARC ordering from saved out-of-fold measurements."""
from itertools import combinations
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2] / 'model_results/v3_2_BA_HM_HH_emg6_split3201_student3201_r01'
OUT = ROOT / 'results/sparc_phase_analysis'
METHODS = ['Student_Direct', 'v3.2 A', 'v3.2 B']
KEY = ['subject', 'side', 'task', 'phase', 'fold']
PAIR = KEY + ['trial_i', 'trial_j']
TOL = 1e-10


def direction(x):
    return np.where(abs(x) <= TOL, 0., np.sign(x))


def concordance(ref, pred):
    a, b = direction(ref), direction(pred)
    return np.where((a == 0) | ~np.isfinite(a + b), np.nan,
                    np.where(b == 0, .5, (a == b).astype(float)))


def stats(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if not len(x):
        return np.nan, np.nan, np.nan
    sample = np.random.default_rng(3201).choice(x, (4000, len(x)), replace=True)
    return x.mean(), *np.quantile(sample.mean(axis=1), [.025, .975])


def save(data, name):
    pd.DataFrame(data).to_csv(OUT / name, index=False, encoding='utf-8-sig')


def read_trials():
    t = pd.read_csv(OUT / 'trial_phase_sparc.csv').query('group == "affected"').copy()
    assert not t.duplicated(KEY + ['method', 'boundary', 'trial_id']).any()
    assert t.groupby('subject').fold.nunique().eq(1).all()
    assert t.groupby(KEY + ['trial_id']).size().eq(6).all()
    reference = t.query('method == "Student_Direct" and boundary == "optical"')
    t['median_pred'] = np.nan
    for spec in json.loads((ROOT / 'baseline/fold_splits.json').read_text()):
        fit = reference[reference.subject.isin(spec['fit_subjects'])]
        held = t.fold == spec['fold']
        assert set(t.loc[held,'subject']) <= set(spec['test_subjects'])
        assert set(fit.subject).isdisjoint(t.loc[held,'subject'])
        med = fit.groupby(['task','phase']).reference_sparc.median()
        t.loc[held,'median_pred'] = [med[k] for k in zip(t.loc[held,'task'],t.loc[held,'phase'])]
    assert t.median_pred.notna().all()
    return t


def join_pairs(t):
    source = pd.read_csv(OUT / 'optical_pair_stability.csv')
    p = source.query('perturbation_ms == 40').rename(columns={'status':'status40'}).copy()
    p = p[PAIR + ['reference_i','reference_j','delta_j_minus_i','status40']].merge(
        source.query('perturbation_ms == 100')[PAIR + ['status']].rename(columns={'status':'status100'}),
        on=PAIR, validate='one_to_one')
    assert len(p) == 870 and p.groupby(KEY).size().eq(10).all()
    p = p.merge(t[['method','boundary']].drop_duplicates(), how='cross')
    for suffix in ['i','j']:
        fields = ['trial_id','reference_sparc','predicted_sparc','status','duration_s','predicted_phase_runs']
        g = t[KEY + ['method','boundary'] + fields].rename(columns={c:f'{c}_{suffix}' for c in fields})
        p = p.merge(g, left_on=KEY+['method','boundary',f'trial_{suffix}'],
                    right_on=KEY+['method','boundary',f'trial_id_{suffix}'], validate='many_to_one')
        assert np.allclose(p[f'reference_sparc_{suffix}'], p[f'reference_{suffix}'])
    assert len(p) == 870*6
    p['delta_prediction'] = p.predicted_sparc_j - p.predicted_sparc_i
    p['agreement'] = concordance(p.delta_j_minus_i,p.delta_prediction)
    assert np.allclose(p.agreement,concordance(-p.delta_j_minus_i,-p.delta_prediction),equal_nan=True)
    p['available'] = p.status_i.eq('ok') & p.status_j.eq('ok') & p.agreement.notna()
    p['common_boundary'] = p.groupby(PAIR+['boundary']).available.transform('all')
    p['common_both'] = p.groupby(PAIR).available.transform('all')
    # An independently inspected pair at the median optical difference of the BA stable set.
    example = p[(p.trial_i=='ST03_BA_affected_LX_01') & (p.trial_j=='ST03_BA_affected_LX_03') & (p.phase=='Outward')]
    for boundary, expected in [('predicted',[0,0,0]), ('optical',[0,1,0])]:
        got = example[example.boundary==boundary].set_index('method').loc[METHODS]
        assert got.agreement.tolist()==expected and got.status40.eq('stable').all()
    assert list(concordance(np.array([0.,1.,1.,-1.]),np.array([1.,0.,-1.,-2.]))[[1,2,3]]) == [.5,0,1]
    return p


def ranking(p):
    per, summary, contrasts = [], [], []
    for (task, phase), block in p.groupby(['task','phase']):
        for subset, eligible in [('all',block.delta_j_minus_i.abs()>TOL),('stable40',block.status40=='stable'),('stable100',block.status100=='stable')]:
            for filter_name in ['primary','single_run','min_0.5s','min_1s']:
                use = block.available & eligible
                if filter_name=='single_run':
                    use &= (block.boundary=='optical') | (block.predicted_phase_runs_i.eq(1)&block.predicted_phase_runs_j.eq(1))
                if filter_name.startswith('min_'):
                    minimum=float(filter_name[4:-1])
                    use &= (block.duration_s_i>=minimum) & (block.duration_s_j>=minimum)
                group = block.assign(use=use)
                for scope, keys in [('within_boundary',PAIR+['boundary']),('both_boundaries',PAIR)]:
                    common = group.groupby(keys).use.transform('all')
                    means = {}
                    for (boundary,method), g in group.groupby(['boundary','method']):
                        ids = sorted(g.subject.unique())
                        valid = g[common.loc[g.index]]
                        by = valid.groupby('subject').agreement.agg(['mean','count']).reindex(ids)
                        spec = dict(task=task,phase=phase,subset=subset,filter=filter_name,scope=scope,boundary=boundary,method=method)
                        means[boundary,method]=by['mean']
                        for subject,row in by.iterrows():
                            per.append(dict(**spec,subject=subject,pairs=int(row['count']) if pd.notna(row['count']) else 0,agreement=row['mean']))
                        m,lo,hi=stats(by['mean'])
                        summary.append(dict(**spec,eligible_pairs=int(eligible.loc[g.index].sum()),individually_valid=int(g.use.sum()),
                            common_pairs=len(valid),subjects=by['mean'].count(),candidate_subjects=len(ids),
                            agreement=m,ci_low=lo,ci_high=hi,delta_vs_half=m-.5,delta_low=lo-.5,delta_high=hi-.5,
                            excluded_subjects=','.join(by.index[by['mean'].isna()])))
                    comparisons=[((b,m),(b,n)) for b in ('optical','predicted') for m,n in combinations(METHODS,2)]
                    if scope=='both_boundaries':
                        comparisons += [(('optical',m),('predicted',m)) for m in METHODS]
                    for first,second in comparisons:
                        diff=means[second]-means[first]
                        m,lo,hi=stats(diff)
                        contrasts.append(dict(task=task,phase=phase,subset=subset,filter=filter_name,scope=scope,
                            first='/'.join(first),second='/'.join(second),subjects=diff.count(),delta=m,ci_low=lo,ci_high=hi))
    save(per,'participant_ranking.csv'); save(summary,'ranking_summary.csv'); save(contrasts,'ranking_contrasts.csv')


def score_accuracy(t):
    old = pd.read_csv(OUT/'summary_by_task_phase.csv').query('group == "affected"').set_index(['task','phase','boundary','method'])
    rows = []
    for (task, phase), block in t.groupby(['task','phase']):
        for scope,keys in [('within_boundary',['trial_id','boundary']),('both_boundaries',['trial_id'])]:
            common = block.status.eq('ok').groupby([block[k] for k in keys]).transform('all')
            for (boundary,method),g in block[common].groupby(['boundary','method']):
                g=g.assign(median_bias=g.median_pred-g.reference_sparc)
                g['median_mae']=g.median_bias.abs()
                v=g.groupby('subject')[['error','absolute_error','median_bias','median_mae']].mean()
                d,lo,hi=stats(v.absolute_error-v.median_mae)
                if scope=='within_boundary':
                    original=old.loc[task,phase,boundary,method]
                    assert np.isclose(v.absolute_error.mean(),original.mae) and np.isclose(v.error.mean(),original.bias)
                rows.append(dict(task=task,phase=phase,boundary=boundary,method=method,scope=scope,
                    trials=len(g),subjects=len(v),mae=v.absolute_error.mean(),bias=v.error.mean(),
                    fit_median_mae=v.median_mae.mean(),fit_median_bias=v.median_bias.mean(),
                    delta_mae=d,delta_ci_low=lo,delta_ci_high=hi))
    save(rows,'score_vs_fit_median.csv')


if __name__=='__main__':
    trials=read_trials()
    pairs=join_pairs(trials)
    save(pairs,'pair_predictions.csv')
    score_accuracy(trials)
    ranking(pairs)
