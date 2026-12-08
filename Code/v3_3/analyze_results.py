"""Independently audit saved v3.3 results and compute participant-paired effects. No training."""

import argparse
import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from experiment_io import audit_file_hash, audit_hash, audit_validate_comparison

ARMS = ("B_ref", "B_low", "B_guarded")
CONTRASTS = (("B_low_minus_B_ref", "B_ref", "B_low"),
             ("B_guarded_minus_B_low", "B_low", "B_guarded"),
             ("B_guarded_minus_B_ref", "B_ref", "B_guarded"))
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path(__file__).resolve().parents[2] /
                        "model_results/v3_3_BA_HM_HH_emg6_split3201_student3201_r01")
    args = parser.parse_args()
    root, out = args.source, args.source / "results"
    out.mkdir(exist_ok=True)
    notebook = load_json(Path(__file__).with_name("Colab_Multitask_Distill_v3_3.ipynb"))
    manifests = {arm: load_json(root/arm/"experiment_manifest.json") for arm in ARMS}
    payloads = {arm: manifests[arm]["payload"] for arm in ARMS}
    verified_artifacts, published_rows = 0, 0
    for arm in ARMS:
        directory, manifest = root/arm, manifests[arm]
        payload = manifest["payload"]
        assert audit_hash(payload) == manifest["sha256"]
        protocol = load_json(directory/"comparison_protocol.json")
        assert audit_hash(protocol["payload"]) == protocol["sha256"] == payload["protocol_sha256"]
        done = load_json(directory/"COMPLETED.json")
        assert done["experiment_sha256"] == manifest["sha256"]
        assert done["artifact_manifest_sha256"] == audit_file_hash(directory/"artifact_manifest.json")
        for item in load_json(directory/"artifact_manifest.json"):
            file = directory/item["file"]
            assert file.stat().st_size == item["bytes"] and audit_file_hash(file) == item["sha256"], file
            verified_artifacts += 1
        audit_validate_comparison(payloads["B_ref"]["config"], payload["config"])
        for key in ("protocol_sha256", "data_sha256", "cache_sha256", "environment"):
            assert payload[key] == payloads["B_ref"][key], key
        for name, digest in payload["reference_source"]["checkpoint_sha256"].items():
            refdir = root.parent/"v3_2_BA_HM_HH_emg6_split3201_student3201_r01/amplitude"
            if refdir.exists(): assert audit_file_hash(refdir/name) == digest
        executed = load_json(directory/"executed_sources.json")
        for label, source in executed["cells"].items():
            expected = next("".join(c["source"]) for c in notebook["cells"]
                            if "".join(c["source"]).startswith(f"# === {label}："))
            assert ast.dump(ast.parse(source), include_attributes=False) == ast.dump(ast.parse(expected), include_attributes=False)
    complete = load_json(root/"THREE_VARIANTS_COMPLETED.json")
    for arm,digest in complete["arms"].items():
        assert audit_file_hash(root/arm/"COMPLETED.json") == digest
    for file,digest in complete["comparison"].items():
        assert audit_file_hash(root/"comparison"/file) == digest
    assert [(payloads[a]["config"]["AMP_WEIGHT"],payloads[a]["config"]["CONS_WEIGHT"]) for a in ARMS] == [(.1,0),(.05,0),(.05,0)]

    overview = load_json(root/"selection_overview.json")
    assert complete["training_bundle_manifest_sha256"] == audit_file_hash(root/"training_bundle_manifest.json")
    assert complete["selection_overview_sha256"] == audit_file_hash(root/"selection_overview.json")
    bundle_hashes = load_json(root/"training_bundle_manifest.json")
    assert len(bundle_hashes) == 5
    for name,digest in bundle_hashes.items(): assert audit_file_hash(root/"training_bundles"/name) == digest
    activity_frames = {arm:pd.read_csv(root/arm/"training_activity.csv") for arm in ARMS}
    for arm in ("B_low","B_guarded"):
        for _,row in activity_frames[arm].iterrows():
            assert row.source_bundle_sha256 == bundle_hashes[f"fold_{row.fold:02d}.pt"]
    assert not activity_frames["B_ref"].new_student_fit_this_execution.any()
    assert not activity_frames["B_guarded"].new_student_fit_this_execution.any()
    guard_decisions, diagnostic_rows = {}, []
    for fold in range(1,6):
        decision = load_json(root/"B_guarded/selection"/f"fold_{fold:02d}.json")
        guard_decisions[fold] = decision
        data = pd.read_csv(root/"B_guarded/selection"/f"fold_{fold:02d}_candidates.csv")
        other = pd.read_csv(root/"B_low/selection"/f"fold_{fold:02d}_candidates.csv")
        pd.testing.assert_frame_equal(data,other)
        reference=decision["reference"]
        eps=1e-12
        scalar_keys=["peak_td_m","wrist_path_m","compensation_ratio"]
        mask=[]
        for i,key in enumerate(scalar_keys):
            passed=data[f"scalar_{key}_mae"] <= reference["scalar_mae"][i]+eps
            assert (passed == data[f"scalar_{key}_pass"]).all()
            mask.append(passed.to_numpy())
        phase=data.phase_f1 >= reference["phase_f1"]-eps
        assert (phase==data.phase_pass).all()
        eligible=np.logical_and.reduce(mask)&phase.to_numpy()
        assert np.array_equal(eligible,data.eligible.to_numpy())
        best=reference["curve_path_mae"];accepted=[];chosen_epoch=None
        for i,row in data.iterrows():
            ok=bool(eligible[i] and row.curve_path_mae<best-eps)
            accepted.append(ok)
            if ok:best=row.curve_path_mae;chosen_epoch=int(row.epoch)
        assert np.array_equal(accepted,data.accepted.to_numpy())
        assert len(data)==decision["n_candidates"] and int(eligible.sum())==decision["eligible_candidates"]
        assert decision["fallback_to_reference"] == (chosen_epoch is None)
        if chosen_epoch is None: assert decision["selected"]==decision["reference"] and decision["selected_source"]=="B_ref"
        else: assert chosen_epoch==decision["selected_epoch"] and decision["selected_source"]=="B_low"
        low_history=load_json(root/"B_low/training_history"/f"fold_{fold:02d}_Student_KD.json")
        assert len(low_history["history"])==len(data)
        for record,(_,row) in zip(low_history["history"],data.iterrows()):
            for field,key in [("val_scalar_peak_td_subject_macro_mae_m","scalar_peak_td_m_mae"),
                ("val_scalar_path_subject_macro_mae_m","scalar_wrist_path_m_mae"),
                ("val_scalar_ratio_subject_macro_mae","scalar_compensation_ratio_mae"),
                ("val_phase_subject_macro_f1","phase_f1"),("val_curve_path_subject_macro_mae_m","curve_path_mae")]:
                assert np.isclose(record[field],row[key],atol=1e-12)
        diagnostic_rows.append(dict(fold=fold,epochs=len(data),eligible_epochs=int(eligible.sum()),
            accepted_epochs=sum(accepted),td_pass=int(mask[0].sum()),path_pass=int(mask[1].sum()),
            ratio_pass=int(mask[2].sum()),phase_pass=int(phase.sum()),
            all_scalar_pass=int(np.logical_and.reduce(mask).sum()),
            curve_better_epochs=int((data.curve_path_mae<reference["curve_path_mae"]-eps).sum()),
            reference_curve_path_mae=reference["curve_path_mae"],lowest_candidate_curve_mae=data.curve_path_mae.min(),
            selected_source=decision["selected_source"]))
    assert overview["guarded_fallback_folds"]==sum(x["fallback_to_reference"] for x in guard_decisions.values())
    assert overview["distinct_low_training_bundles"]==len(bundle_hashes) and overview["guarded_additional_training_runs"]==0
    pd.DataFrame(diagnostic_rows).to_csv(out/"selection_diagnostics.csv",index=False,encoding="utf-8-sig")

    trials, physical, dense, lca = {}, {}, {}, {}
    physical_summary, scalar_summary, dense_summary, readout_summary = [], [], [], []
    history_overview, raw_curves = [], {}
    frame_checks, physical_checks = 0, 0
    for arm in ARMS:
        directory = root/arm
        t = trials[arm] = pd.read_csv(directory/"v3_trial_predictions.csv")
        p = physical[arm] = pd.read_csv(directory/"physical_readout_predictions.csv")
        d = dense[arm] = pd.read_csv(directory/"v3_dense_trial_metrics.csv")
        lca[arm] = pd.read_csv(directory/"v3_lca_predictions.csv")
        assert t.trial_id.nunique() == 438 and t.subject.nunique() == 20
        assert t.groupby("subject").fold.nunique().eq(1).all()
        assert not t.duplicated(["trial_id","model","target"]).any()
        assert not p.duplicated(["trial_id","model","target"]).any()
        t["error"] = abs(t.truth-t.pred)
        for _, row in pd.read_csv(directory/"v3_trial_summary.csv").iterrows():
            s = subset(t,row.task,"all")
            s = s[(s.model==row.model)&(s.target==row.target)]
            score = s.groupby("subject").error.mean().mean()
            assert np.isclose(score,row.macro_mae,atol=1e-12)
            scalar_summary.append(dict(arm=arm,**row.to_dict()))
            published_rows += 1
        for _, row in pd.read_csv(directory/"physical_readout_summary.csv").iterrows():
            s = subset(p,row.task,row.group)
            s = s[(s.model==row.model)&(s.target==row.target)]
            means = s.groupby("subject")[list(PHYS_METRICS)].mean().mean()
            assert np.allclose(means, row[list(PHYS_METRICS)].astype(float), atol=1e-12)
            physical_summary.append(dict(arm=arm,**row.to_dict()))
            published_rows += 1
        for _, row in pd.read_csv(directory/"v3_dense_summary.csv").iterrows():
            s = subset(d,row.task,"all")
            means = s[s.model==row.model].groupby("subject")[list(DENSE_METRICS)].mean().mean()
            assert np.allclose(means,row[list(DENSE_METRICS)].astype(float),atol=1e-12)
            dense_summary.append(dict(arm=arm,**row.to_dict()))
            published_rows += 1
        for _, row in pd.read_csv(directory/"v3_hybrid_readout_summary.csv").iterrows():
            s = lca[arm][lca[arm].model==row.model]
            assert len(s)==s.subject.nunique()==10
            assert np.isclose(abs(s.truth-s.pred).mean(),row.lca_mae,atol=1e-12)
            assert np.isclose(spearmanr(s.truth,s.pred).statistic,row.lca_spearman,atol=1e-12)
            readout_summary.append(dict(arm=arm,**row.to_dict()))
            published_rows += 1

        pindex = p.set_index(["trial_id","model","target"])
        dindex = d.set_index(["trial_id","model"])
        for file in sorted((directory/"frame_predictions").glob("*.npz")):
            with np.load(file,allow_pickle=False) as saved:
                assert int(saved["sample_rate_hz"])==50
                for i,trial in enumerate(saved["trial_id"]):
                    lo,hi=saved["offsets"][i:i+2]
                    model=str(saved["model"][i])
                    pred=saved["pred_dense"][lo:hi];truth=saved["truth_dense"][lo:hi]
                    phase=saved["phase_pred"][lo:hi];phase_t=saved["phase_truth"][lo:hi]
                    prob=saved["phase_prob"][lo:hi]
                    assert len(pred)==saved["lengths"][i] and np.allclose(prob.sum(1),1,atol=1e-5)
                    assert np.array_equal(phase,prob.argmax(1))
                    if arm!="B_ref":
                        base=raw_curves[("B_ref",str(trial),model)]
                        assert np.array_equal(truth,base[1]) and np.array_equal(phase_t,base[2])
                        if model in ("Teacher","Student_Direct") or (arm=="B_guarded" and guard_decisions[int(saved["fold"][i])]["fallback_to_reference"]):
                            assert np.array_equal(pred,base[0])
                    if arm=="B_guarded" and guard_decisions[int(saved["fold"][i])]["fallback_to_reference"]:
                        base=raw_curves[("B_ref",str(trial),model)]
                        assert np.array_equal(phase,base[3]) and np.array_equal(prob,base[4])
                        assert np.array_equal(saved["trial_embeddings"][i],base[5])
                    raw_curves[(arm,str(trial),model)]=(pred.copy(),truth.copy(),phase_t.copy(),phase.copy(),prob.copy(),saved["trial_embeddings"][i].copy())
                    metrics=dict(td_curve_mae_m=float(abs(pred[:,0]-truth[:,0]).mean()),td_curve_r=corr(pred[:,0],truth[:,0]),
                        wspeed_curve_mae_m_s=float(abs(pred[:,1]-truth[:,1]).mean()),wspeed_curve_r=corr(pred[:,1],truth[:,1]),
                        phase_acc=float(np.mean(phase==phase_t)),phase_macro_f1=phase_f1(phase_t,phase))
                    row=dindex.loc[(trial,model)]
                    assert all(np.isclose(metrics[k],row[k],atol=1e-6,equal_nan=True) for k in DENSE_METRICS)
                    frame_checks+=1
                    x,y=np.asarray(pred,float),np.asarray(truth,float)
                    integral=lambda z:float(np.sum((z[:-1,1]+z[1:,1])*.5)/50)
                    for target,derived,reference in (("wrist_path_m",integral(x),integral(y)),
                            ("sternum_displacement_m",float(x[:,0].max()),float(y[:,0].max()))):
                        row=pindex.loc[(trial,model,target)]
                        assert np.isclose(derived,row.curve_pred,atol=1e-10)
                        assert np.isclose(abs(derived-row.truth),row.curve_error,atol=1e-10)
                        assert np.isclose(abs(derived-row.head_pred),row.consistency_error,atol=1e-10)
                        assert np.isclose(abs(reference-row.truth),row.reference_discretization_error,atol=1e-10)
                        physical_checks+=1
        for _,best in pd.read_csv(directory/"best_epochs.csv").iterrows():
            history = load_json(directory/"training_history"/f"fold_{best.fold:02d}_{best.model}.json")
            assert history["best_epoch"]==best.best_epoch and history["epochs_ran"]==best.epochs_ran
            assert np.isclose(history["history"][int(best.best_epoch)-1]["val_loss"],best.best_val)
            if best.model=="Student_KD":
                a,c=payloads[arm]["config"]["AMP_WEIGHT"],payloads[arm]["config"]["CONS_WEIGHT"]
                if arm=="B_guarded" and guard_decisions[int(best.fold)]["fallback_to_reference"]: a=.1
                for epoch in history["history"]:
                    factor=np.clip((epoch["epoch"]-5)/5,0,1)
                    assert np.isclose(epoch["amp_weight_effective"],a*factor)
                    assert np.isclose(epoch["cons_weight_effective"],c*factor)
            history_overview.append(dict(arm=arm,**best.to_dict()))

    assert frame_checks==438*9 and physical_checks==438*9*2
    reference_index=trials["B_ref"].set_index(["trial_id","model","target"]).sort_index()
    guarded_index=trials["B_guarded"].set_index(["trial_id","model","target"]).sort_index()
    if all(r["fallback_to_reference"] for r in guard_decisions.values()):
        assert reference_index.index.equals(guarded_index.index)
        assert np.array_equal(reference_index.pred,guarded_index.pred)
    source_file=root.parent/"v3_2_BA_HM_HH_emg6_split3201_student3201_r01/amplitude/v3_trial_predictions.csv"
    reference_matches_v32=None
    if source_file.exists():
        original=pd.read_csv(source_file).set_index(["trial_id","model","target"]).sort_index()
        assert original.index.equals(reference_index.index) and np.array_equal(original.pred,reference_index.pred)
        reference_matches_v32=True
    # Validate uploaded comparison tables before reporting independently computed effects.
    for _,row in pd.read_csv(root/"comparison/physical_comparison.csv").iterrows():
        base,modified=next((a,b) for name,a,b in CONTRASTS if name==row.contrast)
        means=[]
        for arm in (base,modified):
            block=subset(physical[arm],row.task,row.group)
            block=block[(block.model=="Student_KD")&(block.target==row.target)]
            means.append(block.groupby("subject")[row.metric].mean().sort_index())
        assert np.isclose(means[0].mean(),row.reference,atol=1e-12)
        assert np.isclose(means[1].mean(),row.modified,atol=1e-12)
        assert np.isclose((means[1]-means[0]).mean(),row.delta,atol=1e-12)
    for _,row in pd.read_csv(root/"comparison/scalar_safeguards.csv").iterrows():
        base,modified=next((a,b) for name,a,b in CONTRASTS if name==row.contrast)
        means=[]
        for arm in (base,modified):
            block=subset(trials[arm],row.task,row.group)
            means.append(block[(block.model=="Student_KD")&(block.target==row.target)].groupby("subject").error.mean().sort_index())
        assert np.isclose((means[1]-means[0]).mean(),row.delta,atol=1e-12)

    effects,participant_rows=[],[]
    for contrast,base,modified in CONTRASTS:
        for task in ("ALL_TASKS","BA","HM","HH"):
            for group in ("all","affected"):
                for kind,targets,metric in (
                    ("curve",("wrist_path_m","sternum_displacement_m"),"curve_error"),
                    ("agreement",("wrist_path_m","sternum_displacement_m"),"consistency_error"),
                    ("scalar",("wrist_path_m","sternum_displacement_m","trunk_comp_ratio"),"error")):
                    for target in targets:
                        values=[]
                        for arm in (base,modified):
                            data=trials[arm] if kind=="scalar" else physical[arm]
                            data=subset(data,task,group)
                            data=data[(data.model=="Student_KD")&(data.target==target)]
                            values.append(data.groupby("subject")[metric].mean())
                        effects.append(dict(contrast=contrast,kind=kind,task=task,group=group,target=target,
                                             **paired_stats(*values)))
                        for subject in sorted(values[0].index):
                            x,y=values[0][subject],values[1][subject]
                            participant_rows.append(dict(contrast=contrast,kind=kind,task=task,group=group,target=target,
                                subject=subject,reference=x,modified=y,delta=y-x))
    for name,rows in (("paired_effects.csv",effects),("participant_deltas.csv",participant_rows),
        ("physical_summary_verified.csv",physical_summary),("scalar_summary_verified.csv",scalar_summary),
        ("dense_summary_verified.csv",dense_summary),("readout_summary_verified.csv",readout_summary),
        ("training_overview.csv",history_overview)):
        pd.DataFrame(rows).to_csv(out/name,index=False,encoding="utf-8-sig")
    status=dict(subjects=20,valid_trials=438,artifact_sha256_checks=verified_artifacts,
        published_summary_rows_verified=published_rows,frame_metric_records_verified=frame_checks,
        physical_readouts_verified=physical_checks,shared_teacher_direct_predictions_identical=True,
        data_code_environment_and_folds_matched=True,executed_notebook_AST_matched=True,
        warmup_and_ramp_verified=True,guarded_fallback_folds=sum(x["fallback_to_reference"] for x in guard_decisions.values()),
        distinct_low_bundles=len(bundle_hashes),guarded_additional_fits=int(activity_frames["B_guarded"].new_student_fit_this_execution.sum()),
        reference_additional_fits=int(activity_frames["B_ref"].new_student_fit_this_execution.sum()),
        current_gpu=payloads["B_ref"]["environment"]["gpu"],
        reference_matches_v32_predictions=reference_matches_v32,
        low_fits_this_execution=int(activity_frames["B_low"].new_student_fit_this_execution.sum()),
        candidate_epochs_verified=sum(r["epochs"] for r in diagnostic_rows),
        eligible_candidates=sum(r["eligible_epochs"] for r in diagnostic_rows),
        guarded_matches_reference_predictions=all(r["fallback_to_reference"] for r in guard_decisions.values()),
        bootstrap="20000 paired participant resamples, seed 3201, conditional on saved trained models; no retraining",
        contrast_status={"B_low_minus_B_ref":"planned weight contrast","B_guarded_minus_B_low":"selection-policy contrast; inspect fallback provenance","B_guarded_minus_B_ref":"reference identity/selection check"},
        no_pickle_deserialization=True)
    (out/"verification.json").write_text(json.dumps(status,indent=2,ensure_ascii=False)+"\n")
    print(json.dumps(status,indent=2,ensure_ascii=False))
    print("Saved",out)


if __name__=="__main__":
    main()
