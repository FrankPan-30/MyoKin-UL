"""Compare replayed and archived OOF diagnostic endpoints on both target phases."""
import json
from itertools import combinations
import numpy as np
import pandas as pd
from analyze_phase_sparc import SOURCE, PHASES, select_span, score

OUT=SOURCE/'results/sparc_phase_analysis/step04'


def verify():
    rows=[]
    for fold in range(1,6):
        with np.load(OUT/f'fold_{fold:02d}_replay_check.npz') as new, np.load(SOURCE/'amplitude/frame_predictions'/f'fold_{fold:02d}_Student_KD.npz') as old:
            assert np.array_equal(new['trial_id'],old['trial_id']) and np.array_equal(new['offsets'],old['offsets'])
            for j,tid in enumerate(old['trial_id']):
                if old['group'][j]!='affected' or old['task'][j] not in ('BA','HM'):continue
                phase='Outward' if old['task'][j]=='BA' else 'Apex'
                k=PHASES.index(phase)
                a,b=old['offsets'][j:j+2];sl=slice(a,b)
                y=old['pred_dense'][sl,1].astype(float);v=new['predicted_speed'][sl].astype(float)
                ref=select_span(old['phase_truth'][sl],k)
                auto_old=select_span(old['phase_pred'][sl],k);auto_new=select_span(new['predicted_phase'][sl],k)
                rows.append(dict(subject=old['subject'][j],trial_id=tid,phase=phase,
                    ref_p10=np.percentile(y[slice(*ref)],10),new_p10=np.percentile(v[slice(*ref)],10),
                    old_fixed=score(y,ref),new_fixed=score(v,ref),old_auto=score(y,auto_old),new_auto=score(v,auto_new),
                    same_bounds=auto_new==auto_old))
    t=pd.DataFrame(rows);changes={}
    for mode in ['fixed','auto']:
        diffs=[]
        for _,g in t.groupby(['phase','subject']):
            for i,j in combinations(g.itertuples(),2):
                original=getattr(i,'old_'+mode)-getattr(j,'old_'+mode)
                replay=getattr(i,'new_'+mode)-getattr(j,'new_'+mode)
                diffs.append(np.sign(original)!=np.sign(replay))
        changes[mode]=dict(pair_directions_changed=sum(map(int,diffs)),pairs=len(diffs),
            max_sparc_difference=float(abs(t['old_'+mode]-t['new_'+mode]).max()))
    assert len(t)==100
    result=dict(target_trials=len(t),same_predicted_bounds=int(t.same_bounds.sum()),
        max_p10_difference=float(abs(t.new_p10-t.ref_p10).max()),**changes)
    print(result)
    t.to_csv(OUT/'replay_target_checks.csv',index=False)
    (OUT/'replay_target_checks.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':verify()
