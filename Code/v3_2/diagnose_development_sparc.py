"""Development-fold diagnostic on frozen B predictions, affected side only."""
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from analyze_phase_sparc import SOURCE, PHASES, score, select_span

OUT = SOURCE/'results/sparc_phase_analysis/step04'
TARGETS = [('BA','Outward'),('HM','Apex')]
EPS = 1e-10


def agreement(ref, pred):
    if not np.isfinite(ref + pred) or abs(ref) <= EPS:
        return np.nan
    return .5 if abs(pred)<=EPS else float(np.sign(ref)==np.sign(pred))


def main():
    trial_rows=[]
    for role in ['fit','validation']:
        for fold in range(1,6):
            with np.load(OUT/f'fold_{fold:02d}_{role}.npz') as z:
                for k,tid in enumerate(z['trial_id']):
                    if z['group'][k]!='affected':
                        continue
                    task=str(z['task'][k])
                    for task_name,phase in TARGETS:
                        if task!=task_name:
                            continue
                        phase_id=PHASES.index(phase)
                        a,b=z['offsets'][k:k+2]; sl=slice(a,b)
                        window=select_span(z['reference_phase'][sl],phase_id)
                        auto=select_span(z['predicted_phase'][sl],phase_id)
                        y=z['reference_speed'][sl].astype(float); v=z['predicted_speed'][sl].astype(float)
                        seg=slice(*window)
                        low_ref=np.percentile(y[seg],10)
                        low_pred=np.percentile(v[seg],10)
                        # Reference-informed sensitivity probe only, never used for inference.
                        oracle_speed=np.maximum(0.,v[seg]-(low_pred-low_ref))
                        oracle=score(oracle_speed,(0,len(oracle_speed)))
                        trial_rows.append(dict(role=role,fold=fold,subject=z['subject'][k],side=z['side'][k],task=task,
                            phase=phase,trial_id=tid,repetition=z['repetition'][k],
                            reference_p10=low_ref,prediction_p10=low_pred,oracle_sparc=oracle,
                            optical_sparc=score(y,window),fixed_sparc=score(v,window),auto_sparc=score(v,auto),
                            reference_duration_s=len(y[seg])/50))
    t=pd.DataFrame(trial_rows)
    t['p10_bias']=t.prediction_p10-t.reference_p10
    t.to_csv(OUT/'trial_diagnostics.csv',index=False)
    stable=pd.read_csv(OUT.parent/'optical_pair_stability.csv').query('perturbation_ms==40').set_index(['phase','trial_i','trial_j'],verify_integrity=True)
    pairs=[]
    keys=['role','fold','subject','side','task','phase']
    for key,g in t.groupby(keys):
        for i,j in combinations(g.sort_values('repetition').itertuples(),2):
            s=stable.loc[(i.phase,i.trial_id,j.trial_id)]
            # Optical stability is solely a property of the two reference recordings.
            assert np.allclose([i.optical_sparc,j.optical_sparc],[s.reference_i,s.reference_j],atol=1e-5)
            dy=j.reference_p10-i.reference_p10; dv=j.prediction_p10-i.prediction_p10
            gold=j.optical_sparc-i.optical_sparc
            fixed=j.fixed_sparc-i.fixed_sparc; auto=j.auto_sparc-i.auto_sparc
            pairs.append(dict(zip(keys,key),trial_i=i.trial_id,trial_j=j.trial_id,stable40=s.status=='stable',
                p10_ref_delta=dy,p10_pred_delta=dv,low_contrast_compressed=abs(dv)<abs(dy)-EPS,
                low_delta_error=abs(dy-dv),sparc_ref_delta=gold,sparc_fixed_delta=fixed,sparc_auto_delta=auto,
                sparc_contrast_compressed=abs(fixed)<abs(gold)-EPS,oracle_score=agreement(gold,j.oracle_sparc-i.oracle_sparc),fixed_score=agreement(gold,fixed),auto_score=agreement(gold,auto)))
    p=pd.DataFrame(pairs);p.to_csv(OUT/'pair_diagnostics.csv',index=False)
    rows=[]
    for key,g in t.groupby(keys):
        q=p[(p[keys]==pd.Series(dict(zip(keys,key)))).all(axis=1)]
        for subset,w in [('all',q),('stable40',q[q.stable40])]:
            w=w.dropna(subset=['fixed_score','auto_score'])
            right=w.fixed_score==1; wrong=w.fixed_score==0
            error=w.low_delta_error
            sparc_difference_error=(w.sparc_fixed_delta-w.sparc_ref_delta).abs()
            association=(spearmanr(error,sparc_difference_error).statistic
                         if len(w)>=3 and error.nunique()>1 and sparc_difference_error.nunique()>1 else np.nan)
            rows.append(dict(zip(keys,key),subset=subset,trials=len(g),mean_p10_bias=g.p10_bias.mean(),mean_reference_p10=g.reference_p10.mean(),
                mean_prediction_p10=g.prediction_p10.mean(),low_error_sparc_error_rho=association,oracle_agree=w.oracle_score.mean(),oracle_valid=w.oracle_score.count(),candidate_pairs=len(q),
                valid_pairs=len(w),fixed_correct=int(right.sum()),fixed_wrong=int(wrong.sum()),auto_correct=int(w.auto_score.eq(1).sum()),
                both_wrong=int((wrong & w.auto_score.eq(0)).sum()),switch_to_wrong=int((right & w.auto_score.eq(0)).sum()),
                fixed_agree=w.fixed_score.mean(),auto_agree=w.auto_score.mean(),compressed=w.low_contrast_compressed.mean(),
                compressed_right=w.loc[right,'low_contrast_compressed'].mean(),compressed_wrong=w.loc[wrong,'low_contrast_compressed'].mean(),
                low_error_right=w.loc[right,'low_delta_error'].mean(),low_error_wrong=w.loc[wrong,'low_delta_error'].mean(),
                sparc_compressed=w.sparc_contrast_compressed.mean()))
    person=pd.DataFrame(rows);
    # A participant reappearing under different fold models receives one vote in a role.
    fields=['mean_p10_bias','mean_reference_p10','mean_prediction_p10','low_error_sparc_error_rho','oracle_agree','fixed_agree','auto_agree','compressed','sparc_compressed']
    person['wrong_minus_right_compression']=person.compressed_wrong-person.compressed_right
    person['wrong_minus_right_low_error']=person.low_error_wrong-person.low_error_right
    fields+=['wrong_minus_right_compression','wrong_minus_right_low_error']
    ids=['role','task','phase','subset','subject']
    person.to_csv(OUT/'patient_fold_diagnostics.csv',index=False)
    per=person.groupby(ids)[fields].mean()
    per.join(person.groupby(ids)[['valid_pairs','fixed_correct','fixed_wrong','auto_correct']].sum()).reset_index().to_csv(OUT/'patient_diagnostics.csv',index=False)
    groups=per.groupby(level=ids[:-1]);summary=groups.mean()
    summary['patients']=groups.mean_p10_bias.count();summary['rank_patients']=groups.fixed_agree.count()
    summary['matched_error_strata_patients']=groups.wrong_minus_right_compression.count()
    summary=summary.reset_index();summary.to_csv(OUT/'development_summary.csv',index=False)
    assert len(trial_rows) == 400  # 5 repetitions per target, 35 fit + 5 validation patient-folds
    assert len(pairs) == 800
    print(summary.round(3).to_string(index=False))


if __name__=='__main__':
    main()
