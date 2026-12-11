"""Step 01: optical smoothness ordering under independently perturbed phase windows."""
from itertools import combinations, product

import numpy as np
import pandas as pd

from analyze_phase_sparc import HZ, METHODS, OUT, PHASES, SOURCE, runs, save, score

TOL = 1e-10


def bounds(speed, start, end, shift):
    windows = {(max(0, start + a), min(len(speed), end + b))
               for a, b in product((-shift, 0, shift), repeat=2)}
    scores = np.array([score(speed, window) for window in sorted(windows)])
    finite = scores[np.isfinite(scores)]
    return dict(low=finite.min() if finite.size else np.nan,
                high=finite.max() if finite.size else np.nan,
                windows=len(windows), invalid=len(windows) - len(finite))


def classify(first, second):
    delta = second.reference - first.reference
    if not np.isfinite(delta):
        return 'invalid_reference'
    if abs(delta) <= TOL:
        return 'reference_tie'
    if first.invalid or second.invalid:
        return 'incomplete'
    gap = second.low - first.high if delta > 0 else first.low - second.high
    return 'stable' if gap > TOL else 'sensitive'


def main():
    manifest = pd.read_csv(SOURCE / 'baseline/trial_manifest.csv').set_index('trial_id', verify_integrity=True)
    exported = pd.read_csv(OUT / 'trial_phase_sparc.csv')
    ref = exported[exported.boundary == 'optical']
    assert set(ref.method) == set(METHODS)
    assert ref.groupby(['trial_id','phase']).size().eq(3).all()
    for field in ['subject','group','side','fold','reference_start_frame','reference_end_frame_exclusive','reference_sparc']:
        assert ref.groupby(['trial_id','phase'])[field].nunique(dropna=False).eq(1).all()
    assert ref.groupby('subject').fold.nunique().eq(1).all()
    ref = ref[ref.method == 'Student_Direct'].set_index(['trial_id','phase'], verify_integrity=True)
    previous = pd.read_csv(OUT / 'reference_boundary_sensitivity.csv').set_index(['trial_id','phase','perturbation_ms'], verify_integrity=True)
    rows = []
    seen = set()
    for fold in range(1, 6):
        with np.load(SOURCE / f'baseline/frame_predictions/fold_{fold:02d}_Student_Direct.npz', allow_pickle=False) as z:
            assert int(z['sample_rate_hz']) == HZ and list(z['phase_names']) == PHASES
            col = list(z['dense_columns']).index('wrist_speed_m_s')
            for j, tid in enumerate(z['trial_id']):
                assert tid not in seen
                seen.add(tid)
                meta = manifest.loc[tid]
                for field in ('subject','group','side','task','repetition'):
                    assert z[field][j] == meta[field]
                if meta.group != 'affected':
                    continue
                a,b = z['offsets'][j:j+2]
                speed = z['truth_dense'][a:b,col].astype(float)
                labels = z['phase_truth'][a:b]
                for code, phase in enumerate(PHASES):
                    (span,) = runs(labels, code)
                    prior = ref.loc[(tid,phase)]
                    assert prior.fold == fold and span == (prior.reference_start_frame, prior.reference_end_frame_exclusive)
                    reference = score(speed, span)
                    np.testing.assert_allclose(reference, prior.reference_sparc, atol=TOL, rtol=0)
                    for shift in (2,5):
                        ms = int(1000*shift/HZ)
                        result = bounds(speed, *span, shift)
                        change = max(abs(reference-result['low']), abs(result['high']-reference))
                        np.testing.assert_allclose(change, previous.loc[(tid,phase,ms),'max_abs_sparc_change'], atol=TOL, rtol=0)
                        rows.append(dict(trial_id=tid, subject=meta.subject, side=meta.side, task=meta.task, group=meta.group,
                            repetition=meta.repetition, fold=fold, phase=phase, perturbation_ms=ms, reference=reference, **result))
    assert seen == set(manifest.index) and len(seen) == 438
    pairs = []
    keys = ['subject','side','task','group','fold','phase','perturbation_ms']
    for key,g in pd.DataFrame(rows).groupby(keys):
        assert len(g) == g.repetition.nunique() == 5
        for i,j in combinations(g.sort_values('repetition').itertuples(), 2):
            status = classify(i,j)
            assert classify(j,i) == status
            delta = j.reference-i.reference
            pairs.append(dict(zip(keys,key), trial_i=i.trial_id, trial_j=j.trial_id, repetition_i=i.repetition,
                repetition_j=j.repetition, reference_i=i.reference, reference_j=j.reference, delta_j_minus_i=delta,
                direction=('unavailable' if not np.isfinite(delta) else 'tie' if abs(delta)<=TOL else 'j_smoother' if delta>0 else 'i_smoother'),
                low_i=i.low, high_i=i.high, low_j=j.low, high_j=j.high, windows_i=i.windows, windows_j=j.windows,
                invalid_windows_i=i.invalid, invalid_windows_j=j.invalid, status=status))
    pairs = pd.DataFrame(pairs)
    assert not pairs.duplicated(['trial_i','trial_j','phase','perturbation_ms']).any()
    coverage = []
    for key,g in pairs.groupby(['task','phase','perturbation_ms']):
        assert len(g) == {'BA':100,'HM':100,'HH':90}[key[0]]
        direction = g[g.direction.isin(['i_smoother','j_smoother'])]
        stable = g[g.status == 'stable']
        coverage.append(dict(task=key[0],phase=key[1],perturbation_ms=key[2],candidate_pairs=len(g),
            candidate_people=g.subject.nunique(),directional_pairs=len(direction),directional_people=direction.subject.nunique(),
            stable_pairs=len(stable),stable_people=stable.subject.nunique(),stable_pct_candidates=100*len(stable)/len(g),
            sensitive_pairs=g.status.eq('sensitive').sum(),incomplete_pairs=g.status.eq('incomplete').sum(),
            reference_ties=g.status.eq('reference_tie').sum(),invalid_reference=g.status.eq('invalid_reference').sum(),
            people_without_stable_pairs=','.join(sorted(set(g.subject)-set(stable.subject)))))
    coverage=pd.DataFrame(coverage)
    assert len(pairs)==1740 and len(coverage)==18
    save(pairs,'optical_pair_stability.csv')
    save(coverage,'optical_pair_coverage.csv')
    print(coverage.to_string(index=False))


if __name__=='__main__':
    main()
