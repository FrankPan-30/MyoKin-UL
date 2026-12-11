"""Independently audit saved v3.4 results and compute participant-paired effects. No training."""

import argparse
import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from experiment_io import audit_file_hash, audit_hash, audit_validate_comparison

ARMS = ("B_ref", "EMG_gain")
CONTRASTS = (("EMG_gain_minus_B_ref", "B_ref", "EMG_gain"),)
DENSE_METRICS = ("td_curve_mae_m", "td_curve_r", "wspeed_curve_mae_m_s", "wspeed_curve_r", "phase_acc", "phase_macro_f1")
PHYS_METRICS = ("head_error", "curve_error", "consistency_error", "signed_curve_error", "reference_discretization_error")


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def phase_f1(truth, pred):
    matrix = np.bincount(3 * truth + pred, minlength=9).reshape(3, 3)
    denominator = matrix.sum(0) + matrix.sum(1)
    return float(np.divide(2 * matrix.diagonal(), denominator,
                           out=np.zeros(3, dtype=float), where=denominator > 0).mean())


def corr(x, y):
    return np.corrcoef(x, y)[0, 1] if min(np.std(x), np.std(y)) > 1e-6 else np.nan


def subset(data, task, group):
    result = data if task == "ALL_TASKS" else data[data.task == task]
    return result if group == "all" else result[result.group == group]


def paired_stats(a, b):
    a, b = a.sort_index(), b.sort_index()
    assert a.index.equals(b.index) and len(a)
    delta = (b-a).to_numpy()
    rng = np.random.default_rng(3201)
    draws = rng.choice(delta, size=(20000, len(delta)), replace=True).mean(1)
    low, high = np.quantile(draws, [.025, .975])
    return dict(n_subjects=len(a), reference=float(a.mean()), modified=float(b.mean()),
                delta=float(delta.mean()), conditional_ci_low=float(low), conditional_ci_high=float(high),
                improved_subjects=int((delta < 0).sum()), worsened_subjects=int((delta > 0).sum()),
                median_delta=float(np.median(delta)), min_delta=float(delta.min()), max_delta=float(delta.max()))



def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,default=Path(__file__).resolve().parents[2]/
        "model_results/v3_4_BA_HM_HH_emg6_split3201_student3201_r01")
    args=parser.parse_args();root=args.source;out=root/"results";out.mkdir(exist_ok=True)
    provenance=load_json(out/"github_source_manifest.json")
    import hashlib
    for item in provenance["files"]:
        path=root/item["path"];blob=path.read_bytes()
        assert len(blob)==item["size"] and hashlib.sha1(b"blob "+str(len(blob)).encode()+b"\0"+blob).hexdigest()==item["sha"],path
    source_nb=out/"published_notebook_61563a5.ipynb"
    assert audit_file_hash(source_nb)=="bb8fa17388da3381879f239af53140d3d945c3e3451ebf15287fd694cf4cd390"
    notebook=load_json(source_nb)
    manifests={arm:load_json(root/arm/"experiment_manifest.json") for arm in ARMS}
    payloads={arm:manifests[arm]["payload"] for arm in ARMS}
    complete=load_json(root/"TWO_VARIANTS_COMPLETED.json")
    for arm,digest in complete["arms"].items():assert audit_file_hash(root/arm/"COMPLETED.json")==digest
    for name,digest in complete["comparison"].items():assert audit_file_hash(root/"comparison"/name)==digest
    artifact_checks=0;summary_checks=0
    protocol=load_json(root/"comparison_protocol.json")
    assert audit_hash(protocol["payload"])==protocol["sha256"]
    for arm in ARMS:
        directory=root/arm;manifest=manifests[arm];payload=payloads[arm]
        assert audit_hash(payload)==manifest["sha256"]
        assert payload["protocol_sha256"]==protocol["sha256"]
        assert load_json(directory/"comparison_protocol.json")==protocol
        done=load_json(directory/"COMPLETED.json")
        assert done["experiment_sha256"]==manifest["sha256"]
        assert done["artifact_manifest_sha256"]==audit_file_hash(directory/"artifact_manifest.json")
        for item in load_json(directory/"artifact_manifest.json"):
            file=directory/item["file"]
            assert file.stat().st_size==item["bytes"] and audit_file_hash(file)==item["sha256"],file
            artifact_checks+=1
        audit_validate_comparison(payloads["B_ref"]["config"],payload["config"])
        for name in ("data_sha256","cache_sha256","environment","reference_source"):
            assert payload[name]==payloads["B_ref"][name],name
        for name in ("trial_manifest.csv","fold_splits.json","fold_assignments.csv","calibration_parameters.npz"):
            assert audit_file_hash(directory/name)==audit_file_hash(root/"B_ref"/name)
        executed=load_json(directory/"executed_sources.json")
        for label,source in executed["cells"].items():
            expected=next("".join(c["source"]) for c in notebook["cells"] if "".join(c["source"]).startswith(f"# === {label}："))
            assert ast.dump(ast.parse(source),include_attributes=False)==ast.dump(ast.parse(expected),include_attributes=False),label
        assert executed==load_json(root/"B_ref/executed_sources.json")
        cfg=payload["config"]
        assert cfg["SELECTED_TASKS"]==["BA","HM","HH"] and cfg["AMP_WEIGHT"]==.1 and cfg["CONS_WEIGHT"]==0 and cfg["KD_TRIAL_WEIGHT"]==.15
        assert cfg["AUGMENTATION"]["probability"]==(0 if arm=="B_ref" else .5)
        assert (cfg["AUGMENTATION"]["low"],cfg["AUGMENTATION"]["high"])==(.9,1.1)
    trial_manifest=pd.read_csv(root/"B_ref/trial_manifest.csv")
    assert len(trial_manifest)==trial_manifest.trial_id.nunique()==438 and trial_manifest.subject.nunique()==20
    folds=load_json(root/"B_ref/fold_splits.json")
    for spec in folds:
        sets=[set(spec[role+"_subjects"]) for role in ("fit","validation","test")]
        assert [len(s) for s in sets]==[14,2,4] and not any(sets[i]&sets[j] for i in range(3) for j in range(i))
    oldref=root.parent/"v3_2_BA_HM_HH_emg6_split3201_student3201_r01/amplitude"
    for name,digest in payloads["B_ref"]["reference_source"]["checkpoint_sha256"].items():assert audit_file_hash(oldref/name)==digest
    activity={arm:pd.read_csv(root/arm/"training_activity.csv") for arm in ARMS}
    assert not activity["B_ref"].new_student_fit_this_execution.any()
    assert len(activity["EMG_gain"])==5 and activity["EMG_gain"].new_student_fit_this_execution.all()

    trials={};physical={};dense={};lca={};arrays={};histories=[]
    for arm in ARMS:
        directory=root/arm
        t=trials[arm]=pd.read_csv(directory/"v3_trial_predictions.csv");t["error"]=abs(t.truth-t.pred)
        p=physical[arm]=pd.read_csv(directory/"physical_readout_predictions.csv")
        d=dense[arm]=pd.read_csv(directory/"v3_dense_trial_metrics.csv")
        lca[arm]=pd.read_csv(directory/"v3_lca_predictions.csv")
        assert not t.duplicated(["trial_id","model","target"]).any() and t.trial_id.nunique()==438
        assert t.groupby("subject").fold.nunique().eq(1).all()
        for _,row in pd.read_csv(directory/"v3_trial_summary.csv").iterrows():
            s=subset(t,row.task,"all");s=s[(s.model==row.model)&(s.target==row.target)]
            assert np.isclose(s.groupby("subject").error.mean().mean(),row.macro_mae,atol=1e-12);summary_checks+=1
        for _,row in pd.read_csv(directory/"physical_readout_summary.csv").iterrows():
            s=subset(p,row.task,row.group);s=s[(s.model==row.model)&(s.target==row.target)]
            assert np.allclose(s.groupby("subject")[list(PHYS_METRICS)].mean().mean(),row[list(PHYS_METRICS)].astype(float),atol=1e-12);summary_checks+=1
        for _,row in pd.read_csv(directory/"v3_dense_summary.csv").iterrows():
            s=subset(d,row.task,"all");s=s[s.model==row.model]
            assert np.allclose(s.groupby("subject")[list(DENSE_METRICS)].mean().mean(),row[list(DENSE_METRICS)].astype(float),atol=1e-12);summary_checks+=1
        for _,row in pd.read_csv(directory/"v3_hybrid_readout_summary.csv").iterrows():
            s=lca[arm][lca[arm].model==row.model];assert len(s)==s.subject.nunique()==10
            assert np.isclose(abs(s.truth-s.pred).mean(),row.lca_mae,atol=1e-12)
            assert np.isclose(spearmanr(s.truth,s.pred).statistic,row.lca_spearman,atol=1e-12);summary_checks+=1
        for _,row in pd.read_csv(directory/"best_epochs.csv").iterrows():
            h=load_json(directory/"training_history"/f"fold_{row.fold:02d}_{row.model}.json")
            assert h["epochs_ran"]==len(h["history"])==row.epochs_ran and h["best_epoch"]==row.best_epoch
            assert np.isclose(h["history"][row.best_epoch-1]["val_loss"],row.best_val)
            if row.model=="Student_KD":
                for record in h["history"]:
                    assert np.isclose(record["amp_weight_effective"],.1*np.clip((record["epoch"]-5)/5,0,1))
                    assert record["cons_weight_effective"]==0
            histories.append(dict(arm=arm,**row.to_dict()))
        indexp=p.set_index(["trial_id","model","target"]);indexd=d.set_index(["trial_id","model"])
        for file in sorted((directory/"frame_predictions").glob("*.npz")):
            with np.load(file,allow_pickle=False) as z:
                assert int(z["sample_rate_hz"])==50
                for i,tid in enumerate(z["trial_id"]):
                    lo,hi=z["offsets"][i:i+2];model=str(z["model"][i]);pred=z["pred_dense"][lo:hi];truth=z["truth_dense"][lo:hi]
                    prob=z["phase_prob"][lo:hi];yp=z["phase_pred"][lo:hi];yt=z["phase_truth"][lo:hi]
                    assert hi-lo==z["lengths"][i] and np.allclose(prob.sum(1),1,atol=1e-5) and np.array_equal(yp,prob.argmax(1))
                    if arm=="EMG_gain":
                        base=arrays[(str(tid),model)]
                        assert np.array_equal(truth,base[1]) and np.array_equal(yt,base[2])
                        if model!="Student_KD":
                            assert np.array_equal(pred,base[0]) and np.array_equal(prob,base[3]) and np.array_equal(z["trial_embeddings"][i],base[4])
                    else:arrays[(str(tid),model)]=(pred.copy(),truth.copy(),yt.copy(),prob.copy(),z["trial_embeddings"][i].copy())
                    metrics=dict(td_curve_mae_m=float(abs(pred[:,0]-truth[:,0]).mean()),td_curve_r=corr(pred[:,0],truth[:,0]),
                        wspeed_curve_mae_m_s=float(abs(pred[:,1]-truth[:,1]).mean()),wspeed_curve_r=corr(pred[:,1],truth[:,1]),
                        phase_acc=float((yp==yt).mean()),phase_macro_f1=phase_f1(yt,yp))
                    row=indexd.loc[(tid,model)]
                    assert all(np.isclose(metrics[k],row[k],atol=1e-6,equal_nan=True) for k in DENSE_METRICS)
                    x,y=np.asarray(pred,float),np.asarray(truth,float)
                    integral=lambda a:float(np.sum((a[:-1,1]+a[1:,1])*.5)/50)
                    for target,value,reference in (("wrist_path_m",integral(x),integral(y)),("sternum_displacement_m",float(x[:,0].max()),float(y[:,0].max()))):
                        row=indexp.loc[(tid,model,target)]
                        assert np.isclose(value,row.curve_pred,atol=1e-10) and np.isclose(abs(value-row.truth),row.curve_error,atol=1e-10)
                        assert np.isclose(abs(value-row.head_pred),row.consistency_error,atol=1e-10)
                        assert np.isclose(abs(reference-row.truth),row.reference_discretization_error,atol=1e-10)
        assert d.shape[0]==438*3 and p.shape[0]==438*6
    reference=trials["B_ref"].set_index(["trial_id","model","target"]).sort_index()
    original=pd.read_csv(oldref/"v3_trial_predictions.csv").set_index(["trial_id","model","target"]).sort_index()
    assert reference.index.equals(original.index) and np.array_equal(reference.pred,original.pred)
    candidate=trials["EMG_gain"].set_index(["trial_id","model","target"]).sort_index()
    assert reference.index.equals(candidate.index) and np.array_equal(reference.truth,candidate.truth)
    mask=reference.index.get_level_values("model")!="Student_KD"
    assert np.array_equal(reference.loc[mask,"pred"],candidate.loc[mask,"pred"])

    from augmentation import gain_parameters,gain_protocol,GAIN_CHANNELS
    gain_rows=[];metadata=trial_manifest.set_index("trial_id")
    for spec in folds:
        fold=spec["fold"];history=load_json(root/"EMG_gain/training_history"/f"fold_{fold:02d}_Student_KD.json")
        logdir=root/"EMG_gain/augmentation"/f"fold_{fold:02d}";logmanifest=load_json(logdir/"manifest.json")
        assert list(logmanifest)==[f"epoch_{ep:03d}.csv" for ep in range(1,history["epochs_ran"]+1)]
        for ep,record in enumerate(history["history"],1):
            file=logdir/f"epoch_{ep:03d}.csv";assert audit_file_hash(file)==logmanifest[file.name]
            log=pd.read_csv(file,dtype={"rng_seed":str,"parent_trial_id":str})
            assert len(log)==len(spec["fit_trial_ids"]) and not log.parent_trial_id.duplicated().any()
            assert set(log.parent_trial_id)==set(spec["fit_trial_ids"])
            assert log.fold.eq(fold).all() and log.epoch.eq(ep).all() and log.seed.eq(3201).all() and log.role.eq("fit_student_primary_only").all()
            assert log.probability.eq(.5).all() and log.gain_low.eq(.9).all() and log.gain_high.eq(1.1).all()
            gains=log[["gain_"+name for name in GAIN_CHANNELS]].to_numpy()
            assert ((gains>=.9)&(gains<=1.1)).all()
            assert np.allclose(log[["peak_after_"+name for name in GAIN_CHANNELS]],np.clip(log[["peak_before_"+name for name in GAIN_CHANNELS]].to_numpy()*gains.astype(np.float32),0,2.5),atol=3e-7)
            assert np.array_equal(log.clip_count,log[["clip_"+name for name in GAIN_CHANNELS]].sum(1))
            assert np.allclose(log.clip_fraction,log.clip_count/(6*log.valid_frames))
            for row in log.itertuples(index=False):
                applied,g,seed=gain_parameters("r01",fold,3201,ep,row.parent_trial_id,gain_protocol())
                assert row.applied==applied and str(row.rng_seed)==str(seed)
                assert np.allclose([getattr(row,"gain_"+name) for name in GAIN_CHANNELS],g,atol=1e-14,rtol=0)
                meta=metadata.loc[row.parent_trial_id]
                assert (row.subject,row.task,row.group,row.side,row.valid_frames)==(meta.subject,meta.task,meta.group,meta.side,meta.n_frames)
            assert int(log.applied.sum())==record["augmentation_applied_trials"] and int(log.clip_count.sum())==record["augmentation_clip_count"]
            gain_rows.append(dict(fold=fold,epoch=ep,parents=len(log),applied=int(log.applied.sum()),
                clip_count=int(log.clip_count.sum()),valid_values=int(6*log.valid_frames.sum())))
    aug_summary=pd.DataFrame(gain_rows);aug_summary.to_csv(out/"augmentation_audit.csv",index=False,encoding="utf-8-sig")

    # Independent effects: average repeated trials within participant before paired comparisons.
    effects=[];people=[]
    for task in ("ALL_TASKS","BA","HM","HH"):
        for group in ("all","healthy","affected","nonaffected"):
            for kind,targets,metric in (("curve",("wrist_path_m","sternum_displacement_m"),"curve_error"),
                ("agreement",("wrist_path_m","sternum_displacement_m"),"consistency_error"),
                ("scalar",("wrist_path_m","sternum_displacement_m","trunk_comp_ratio"),"error")):
                for target in targets:
                    values=[]
                    for arm in ARMS:
                        frame=subset(trials[arm] if kind=="scalar" else physical[arm],task,group)
                        values.append(frame[(frame.model=="Student_KD")&(frame.target==target)].groupby("subject")[metric].mean())
                    effects.append(dict(kind=kind,task=task,group=group,target=target,**paired_stats(*values)))
                    for subject in sorted(values[0].index):
                        a,b=values[0][subject],values[1][subject]
                        people.append(dict(kind=kind,task=task,group=group,target=target,subject=subject,reference=a,modified=b,delta=b-a))
    for kind,file,metric in (("curve","physical_comparison.csv",None),("scalar","scalar_safeguards.csv","error")):
        for _,row in pd.read_csv(root/"comparison"/file).iterrows():
            values=[]
            for arm in ARMS:
                frame=subset(physical[arm] if kind=="curve" else trials[arm],row.task,row.group)
                values.append(frame[(frame.model=="Student_KD")&(frame.target==row.target)].groupby("subject")[metric or row.metric].mean())
            assert np.isclose(values[0].mean(),row.reference,atol=1e-12) and np.isclose(values[1].mean(),row.modified,atol=1e-12)
            assert np.isclose((values[1]-values[0]).mean(),row.delta,atol=1e-12)
    pd.DataFrame(effects).to_csv(out/"paired_effects.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(people).to_csv(out/"participant_deltas.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(histories).to_csv(out/"training_overview.csv",index=False,encoding="utf-8-sig")
    diagnostics=[]
    for arm in ARMS:
        for file in sorted((root/arm/"diagnostics").glob(f"fold_*_{arm}_clean_fit_val.csv")):
            frame=pd.read_csv(file);frame["arm"]=arm;diagnostics.extend(frame.to_dict("records"))
    df=pd.DataFrame(diagnostics);df.to_csv(out/"clean_fit_validation.csv",index=False,encoding="utf-8-sig")
    df.groupby(["arm","role","task","group"])[["scalar_peak_td_mae_m","scalar_path_mae_m","scalar_ratio_mae","curve_path_mae_m","curve_peak_td_mae_m","phase_macro_f1"]].mean().reset_index().to_csv(out/"clean_fit_validation_fold_average.csv",index=False,encoding="utf-8-sig")
    status=dict(source_commit=provenance["commit"],source_files_verified=len(provenance["files"]),
        artifact_sha256_checks=artifact_checks,published_summary_rows_verified=summary_checks,
        subjects=20,valid_trials=438,frame_metric_records_verified=438*3*2,physical_readouts_verified=438*6*2,
        reference_matches_original_B=True,shared_teacher_direct_and_ridge_predictions_identical=True,
        gain_student_new_fits=int(activity["EMG_gain"].new_student_fit_this_execution.sum()),reference_new_fits=0,
        source_notebook_commit="61563a5a426e31a8fee9085b912183d437fc5968",executed_notebook_AST_matched=True,
        source_note="Executed original v3.4 before GPU-provenance-only patch; both arms ran on L4. Model/augmentation recipe unchanged.",
        all_augmentation_epochs_verified=len(aug_summary),augmentation_parent_views=int(aug_summary.parents.sum()),
        applied_parent_views=int(aug_summary.applied.sum()),applied_fraction=float(aug_summary.applied.sum()/aug_summary.parents.sum()),
        clip_values=int(aug_summary.clip_count.sum()),clip_fraction=float(aug_summary.clip_count.sum()/aug_summary.valid_values.sum()),
        environment=payloads["B_ref"]["environment"],
        bootstrap="20000 paired participant resamples, seed 3201, conditional on saved models; no retraining or new seed uncertainty",
        no_pickle_deserialization=True)
    (out/"verification.json").write_text(json.dumps(status,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps(status,ensure_ascii=False,indent=2))
    e=pd.DataFrame(effects);print(e[(e.task=="ALL_TASKS")&(e.group=="all")].to_string(index=False))
    print("Saved",out)


if __name__=="__main__":main()
