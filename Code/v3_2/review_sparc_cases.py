"""Step 03: inspect paired optical and predicted speed on both phase windows."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from analyze_phase_sparc import HZ, SOURCE, OUT, METHODS, PHASES, select_span, score, interval, save

PAIR = ['subject','fold','task','phase','trial_i','trial_j','method']


def pick_nearest_median(frame):
    magnitude = frame.delta_j_minus_i.abs()
    return frame.assign(distance=(magnitude-magnitude.median()).abs()).sort_values(
        ['distance','trial_i','trial_j']).iloc[0]


def transitions(pairs):
    paired = pairs.pivot(index=PAIR, columns='boundary',values='agreement').reset_index()
    assert paired[['optical','predicted']].isin([0,1]).all().all(), 'Handle tied or absent predictions explicitly'
    paired['transition'] = np.select(
        [(paired.optical==1)&(paired.predicted==1), (paired.optical==1)&(paired.predicted==0),
         (paired.optical==0)&(paired.predicted==1)], ['correct_both','lost','rescued'], default='wrong_both')
    key = ['task','phase','method']
    counts = paired.groupby(key+['transition']).size().unstack(fill_value=0)
    macro = paired.groupby(key+['subject'])[['optical','predicted']].mean()
    rows = []
    for labels, g in macro.groupby(level=key):
        delta = g.predicted-g.optical
        lo,hi = interval(delta)
        rows.append(dict(zip(key,labels), subjects=len(g), **counts.loc[labels].to_dict(),
            optical_macro=g.optical.mean(), predicted_macro=g.predicted.mean(),
            delta_macro=delta.mean(), conditional_low=lo, conditional_high=hi))
    save(pd.DataFrame(rows),'step03_transitions.csv')
    return pd.DataFrame(rows)


def load_case(tid, fold, name):
    content = {}
    for method,(arm,filename) in METHODS.items():
        path=SOURCE/arm/'frame_predictions'/f'fold_{fold:02d}_{filename}.npz'
        with np.load(path,allow_pickle=False) as z:
            j,=np.flatnonzero(z['trial_id']==tid)
            start,end=z['offsets'][j:j+2]
            sl=slice(start,end)
            y=z['truth_dense'][sl,1].astype(float)
            v=z['pred_dense'][sl,1].astype(float)
            assert int(z['sample_rate_hz'])==HZ and z['dense_columns'][1]=='wrist_speed_m_s'
            assert list(z['phase_names'])==PHASES
            phase=PHASES.index(name)
            optical=select_span(z['phase_truth'][sl],phase)
            predicted=select_span(z['phase_pred'][sl],phase)
            content[method]=(y,v,optical,predicted,z['phase_truth'][sl].copy())
    return content


def draw(case, records):
    fig,axs=plt.subplots(2,2,figsize=(10.4,5.7),layout='constrained',sharey=True)
    for row,(tid,c) in enumerate(records.items()):
        y,v,ref,pred,labels=c['v3.2 B']
        t=np.arange(len(y))/HZ
        for col,ax in enumerate(axs[row]):
            ax.axvspan(ref[0]/HZ,ref[1]/HZ,color='#e3eced',label='Optical window')
            ax.plot(t,y,color='#202c34',lw=1.65,label='Optical wrist speed')
            ax.plot(t,v,color='#176ba5',lw=1.35,label='B wrist speed')
            for i,edge in enumerate(pred):
                ax.axvline(edge/HZ,ls='--',color='#a05422',lw=1,label='B window edges' if i==0 else None)
            ax.set_title(f'{tid}   ·   '+('Full trial' if col==0 else f'{case.phase} detail'),loc='left',fontsize=10)
            if col:
                ax.set_xlim(max(0,min(ref[0],pred[0])/HZ-.12),min(t[-1],max(ref[1],pred[1])/HZ+.12))
            else:
                ax.set_xlim(0,t[-1])
                for k,label in enumerate(PHASES):
                    start,end = select_span(labels,k)
                    if k:
                        ax.axvline(start/HZ,color='#829195',lw=.6,ls=':')
                    ax.text((start+end-1)/(2*HZ),.96,label,transform=ax.get_xaxis_transform(),
                            ha='center',va='top',fontsize=8,color='#385354')
            ax.set_ylim(bottom=0)
            if not col:ax.set_ylabel('Wrist speed (m/s)')
        note=f'Optical {score(y,ref):.2f}    B / optical window {score(v,ref):.2f}    B / own window {score(v,pred):.2f}'
        axs[row,1].set_xlabel(note,fontsize=9)
    fig.legend(*axs[0,0].get_legend_handles_labels(),loc='outside upper center',ncol=4,frameon=False,fontsize=9)
    fig.supxlabel('Time from trial start (s)',fontsize=10)
    for extension in ('png','pdf'):
        fig.savefig(OUT/f'step03_{case.task}_{case.phase}.{extension}',dpi=220)
    plt.close(fig)


def main():
    pairs=pd.read_csv(OUT/'pair_predictions.csv').query("status40=='stable' and common_both")
    transitions(pairs)
    b=pairs.query("method=='v3.2 B' and boundary=='predicted'")
    # BA selection is independent of correctness; HM is a deliberately selected failure example.
    ba=pick_nearest_median(b.query("task=='BA' and phase=='Outward'"))
    hm=pick_nearest_median(b.query("task=='HM' and phase=='Apex' and agreement==0"))
    assert (ba.trial_i,ba.trial_j)==('ST03_BA_affected_LX_01','ST03_BA_affected_LX_03')
    plt.rcParams.update({'pdf.fonttype':42,'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False})
    rows=[]; effects=[]
    for case in (ba,hm):
        records={tid:load_case(tid,case.fold,case.phase) for tid in (case.trial_i,case.trial_j)}
        selected=pairs[(pairs.trial_i==case.trial_i)&(pairs.trial_j==case.trial_j)&(pairs.phase==case.phase)]
        for method in METHODS:
            scores=[]
            for tid,c in records.items():
                y,v,ref,pred,_=c[method]
                values=np.array([score(y,ref),score(v,ref),score(y,pred),score(v,pred)])
                scores.append(values)
                rows.append(dict(task=case.task,phase=case.phase,trial_id=tid,method=method,
                    optical_start_s=ref[0]/HZ,optical_end_s=ref[1]/HZ,pred_start_s=pred[0]/HZ,pred_end_s=pred[1]/HZ,
                    ref_ref=values[0],pred_ref=values[1],ref_pred=values[2],pred_pred=values[3],
                    optical_speed_p10=np.percentile(y[slice(*ref)],10),pred_speed_p10=np.percentile(v[slice(*ref)],10)))
            gold,fixed,opt_shift,auto=scores[1]-scores[0]
            check=selected[selected.method==method].set_index('boundary')
            np.testing.assert_allclose([gold,fixed,auto],[case.delta_j_minus_i,check.at['optical','delta_prediction'],check.at['predicted','delta_prediction']],atol=1e-10)
            effects.append(dict(task=case.task,phase=case.phase,trial_i=case.trial_i,trial_j=case.trial_j,method=method,
                optical_delta=gold,fixed_delta=fixed,auto_delta=auto,optical_speed_pred_window_delta=opt_shift,
                fixed_waveform_error=fixed-gold,window_change_on_predicted_speed=auto-fixed,
                window_change_on_optical_speed=opt_shift-gold,waveform_error_in_predicted_window=auto-opt_shift))
        draw(case,records)
    save(pd.DataFrame(rows),'step03_case_scores.csv');save(pd.DataFrame(effects),'step03_case_deltas.csv')


if __name__=='__main__':
    main()
