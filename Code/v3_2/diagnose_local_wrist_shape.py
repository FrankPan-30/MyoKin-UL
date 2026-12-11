"""Frozen B, development only. BA Outward local events and HM Apex window audit."""
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.signal import find_peaks
from analyze_phase_sparc import OUT, HZ, select_span, score

INPUT = OUT / 'step04'
DEST = OUT / 'step05'
FEATURES = ('rebound', 'peak_count', 'pause_s')


def features(v, scale, prominence):
    peaks = find_peaks(v, prominence=prominence*scale, distance=5)[0]
    valleys = [i+np.argmin(v[i:j+1]) for i,j in zip(peaks, peaks[1:])]
    gains = [v[j]-v[k] for j,k in zip(peaks[1:], valleys)]
    best = int(np.argmax(gains)) if gains else None
    low = v <= .1*scale
    edges = np.diff(np.r_[False, low, False].astype(int))
    pauses = [(a,b) for a,b in zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1))
              if a>0 and b<len(v) and b-a>=5]
    return dict(rebound=max(gains, default=0.), peak_count=len(peaks),
                valley_speed=v[valleys[best]] if gains else np.nan,
                second_peak_time_s=peaks[best+1]/HZ if gains else np.nan,
                pause_s=sum(b-a for a,b in pauses)/HZ), peaks, pauses


def match(cost, allowed):
    if not cost.size:
        return [], []
    # Penalize invalid assignments enough to maximize the number of valid matches first.
    i,j = linear_sum_assignment(np.where(allowed,cost,1000*(1+min(cost.shape))))
    take = allowed[i,j]
    return i[take], j[take]


def compare(y,v,fraction):
    ref,rp,rs = features(y, y.max(), fraction)
    pred,pp,ps = features(v, y.max(), fraction)
    dt = np.abs(rp[:,None]-pp[None,:])
    i,j=match(dt,dt<=5)
    overlap=np.array([[max(0,min(b,d)-max(a,c))/(max(b,d)-min(a,c)) for c,d in ps] for a,b in rs]).reshape(len(rs),len(ps))
    u,_=match(1-overlap,overlap>=.5)
    return {**{'ref_'+k:x for k,x in ref.items()},**{'pred_'+k:x for k,x in pred.items()},
            'matched_peaks':len(i),'missed_peaks':len(rp)-len(i),'extra_peaks':len(pp)-len(i),
            'timing_abs_sum_ms':int(dt[i,j].sum()*1000/HZ) if len(i) else 0,
            'reference_pauses':len(rs),'predicted_pauses':len(ps),'matched_pauses':len(u)}


def main():
    DEST.mkdir(exist_ok=True)
    trials=[]; hm=[]
    splits=pd.read_json(INPUT.parents[2]/'amplitude/fold_splits.json')
    for fold in range(1,6):
        split=splits[splits.fold==fold].iloc[0]
        for role in ['fit','validation']:
            with np.load(INPUT/f'fold_{fold:02d}_{role}.npz',allow_pickle=False) as z:
                assert int(z['sample_rate_hz'])==HZ and set(z['trial_id'])==set(split[role+'_trial_ids'])
                for n,trial in enumerate(z['trial_id']):
                    task=str(z['task'][n])
                    if z['group'][n]!='affected' or task not in ('BA','HM'):continue
                    a,b=z['offsets'][n:n+2];sl=slice(a,b)
                    y=z['reference_speed'][sl].astype(float);v=z['predicted_speed'][sl].astype(float)
                    phase=0 if task=='BA' else 1
                    ref=select_span(z['reference_phase'][sl],phase); auto=select_span(z['predicted_phase'][sl],phase)
                    meta=dict(role=role,fold=fold,subject=str(z['subject'][n]),trial_id=str(trial))
                    if task=='BA':
                        for f in [.1,.05,.15]:
                            trials.append(dict(**meta,prominence=f,**compare(y[slice(*ref)],v[slice(*ref)],f)))
                    else:
                        hm.append(dict(**meta,ref_start=ref[0],ref_end=ref[1],auto_start=auto[0] if auto else np.nan,
                            auto_end=auto[1] if auto else np.nan,start_ms=(auto[0]-ref[0])*20 if auto else np.nan,
                            end_ms=(auto[1]-ref[1])*20 if auto else np.nan,
                            iou=max(0,min(ref[1],auto[1])-max(ref[0],auto[0]))/(max(ref[1],auto[1])-min(ref[0],auto[0])) if auto else np.nan,
                            optical_fixed=score(y,ref),optical_auto=score(y,auto),
                            model_fixed=score(v,ref),model_auto=score(v,auto)))
    t=pd.DataFrame(trials);h=pd.DataFrame(hm)
    t.to_csv(DEST/'ba_events.csv',index=False);h.to_csv(DEST/'hm_windows.csv',index=False)
    pairs=pd.read_csv(INPUT/'pair_diagnostics.csv')
    out=[];hp=[]
    hi=h.set_index(['role','fold','trial_id'],verify_integrity=True)
    ti=t.set_index(['role','fold','trial_id','prominence'],verify_integrity=True)
    for row in pairs.itertuples():
        keys=[(row.role,row.fold,tid) for tid in (row.trial_i,row.trial_j)]
        if row.task=='HM':
            diff={k:hi.loc[keys[1],k]-hi.loc[keys[0],k] for k in ['optical_fixed','optical_auto','model_fixed','model_auto']}
            assert np.allclose([diff['optical_fixed'],diff['model_fixed'],diff['model_auto']],
                [row.sparc_ref_delta,row.sparc_fixed_delta,row.sparc_auto_delta],equal_nan=True)
            hp.append(dict(**row._asdict(),optical_shift_agreement=float(np.sign(diff['optical_auto'])==np.sign(diff['optical_fixed'])) if np.isfinite(diff['optical_auto']) else np.nan,
                optical_window_delta_change=diff['optical_auto']-diff['optical_fixed']))
            continue
        for f in [.1,.05,.15]:
            first,second=[ti.loc[k+(f,)] for k in keys]
            errors={}
            for feature in FEATURES:
                dy=second['ref_'+feature]-first['ref_'+feature]
                dv=second['pred_'+feature]-first['pred_'+feature]
                errors[feature+'_contrast_err']=abs(dv-dy)
                errors[feature+'_contrast_shrink']=float(abs(dv)<abs(dy)-1e-10)
            peaks=first.matched_peaks+second.matched_peaks
            out.append(dict(role=row.role,fold=row.fold,subject=row.subject,trial_i=row.trial_i,trial_j=row.trial_j,
                stable40=row.stable40,fixed_score=row.fixed_score,prominence=f,**errors,
                missed_peak=float(first.missed_peaks+second.missed_peaks>0),
                missed_pause=float(first.reference_pauses+second.reference_pauses>first.matched_pauses+second.matched_pauses),
                matched_peak_timing_ms=(first.timing_abs_sum_ms+second.timing_abs_sum_ms)/peaks if peaks else np.nan))
    pp=pd.DataFrame(out);pd.DataFrame(hp).drop(columns='Index').to_csv(DEST/'hm_pair_window_checks.csv',index=False)
    pp.to_csv(DEST/'ba_pair_shape.csv',index=False)
    measures=[c for c in pp if c.endswith('_err') or c.endswith('_shrink')]+['missed_peak','missed_pause','matched_peak_timing_ms']
    strata=[]
    for subset,g in [('all',pp),('stable40',pp[pp.stable40])]:
        for key,block in g.groupby(['role','fold','subject','prominence']):
            correct=block[block.fixed_score==1];wrong=block[block.fixed_score==0]
            for metric in measures:
                x=correct[metric].mean();y=wrong[metric].mean()
                strata.append(dict(zip(['role','fold','subject','prominence'],key),subset=subset,metric=metric,
                    right_valid=correct[metric].count(),wrong_valid=wrong[metric].count(),right_mean=x,wrong_mean=y,wrong_minus_right=y-x))
    strata=pd.DataFrame(strata);strata.to_csv(DEST/'ba_patient_contrasts.csv',index=False)
    agg=strata.groupby(['role','subset','metric','prominence','subject']).wrong_minus_right.mean().reset_index()
    summary=agg.groupby(['role','subset','metric','prominence']).wrong_minus_right.agg(['mean','median','count',lambda x:(x>0).sum()]).rename(columns={'<lambda_0>':'positive_patients'}).reset_index()
    summary.to_csv(DEST/'ba_summary.csv',index=False)
    assert len(t)==600 and len(h)==200 and len(pp)==1200 and len(hp)==400
    assert all(len(b)==len(set(zip(b.trial_i,b.trial_j))) for _,b in pp.groupby(['role','fold','prominence']))
    for v in [np.array([0,.3,.5,.2,.01,.01,.01,.01,.01,.2,.4,.3,0.]),np.zeros(15)]:
        result=compare(v,v,.1)
        assert result['extra_peaks']==result['missed_peaks']==result['timing_abs_sum_ms']==0
        assert result['matched_pauses']==result['reference_pauses']
    print(summary.query("prominence==.1 and subset=='stable40'").round(3).to_string(index=False))


if __name__=='__main__':main()
