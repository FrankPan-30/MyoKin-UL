"""Audit saved v3.1 arms and derive participant-level comparisons; never train networks."""

import argparse
import ast
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

from experiment_io import audit_file_hash, audit_hash, audit_validate_comparison

ARMS = ("baseline", "no_trial_kd")
MODELS = ("Teacher", "Student_Direct", "Student_KD")
TASKS = ("ALL_TASKS", "BA", "HM", "HH")
METRICS = ("td_curve_mae_m", "td_curve_r", "wspeed_curve_mae_m_s",
           "wspeed_curve_r", "phase_acc", "phase_macro_f1")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(path, rows):
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")


def f1(truth, pred):
    matrix = np.bincount(3 * truth + pred, minlength=9).reshape(3, 3)
    denom = matrix.sum(0) + matrix.sum(1)
    return float(np.divide(2 * matrix.diagonal(), denom,
                           out=np.zeros(3, dtype=float), where=denom > 0).mean())


def correlation(x, y):
    return float(np.corrcoef(x, y)[0, 1]) if min(np.std(x), np.std(y)) > 1e-6 else np.nan


def selected(frame, task, group="all"):
    frame = frame if task == "ALL_TASKS" else frame[frame.task == task]
    return frame if group == "all" else frame[frame.group == group]


def pair_stats(base, control):
    if set(base.index) != set(control.index) or len(base) == 0:
        raise ValueError("Unpaired or empty participant comparison")
    base, control = base.sort_index(), control.sort_index()
    delta = control.to_numpy() - base.to_numpy()
    rng = np.random.default_rng(3201)
    lo, hi = np.quantile(rng.choice(delta, (20000, len(delta))).mean(1), [.025, .975])
    return dict(n_subjects=len(delta), baseline=float(base.mean()), control=float(control.mean()),
                delta=float(delta.mean()), conditional_ci_low=float(lo), conditional_ci_high=float(hi),
                improved_subjects=int((delta < 0).sum()), median_delta=float(np.median(delta)),
                min_delta=float(delta.min()), max_delta=float(delta.max()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path(__file__).resolve().parents[2] /
                        "model_results/v3_1_BA_HM_HH_emg6_r01")
    args = parser.parse_args()
    root, out = args.source, args.source / "results"
    out.mkdir(exist_ok=True)
    notebook = read_json(Path(__file__).with_name("Colab_Multitask_Distill_v3_1.ipynb"))
    verified = []
    for arm in ARMS:
        directory = root / arm
        manifest = read_json(directory / "experiment_manifest.json")
        assert audit_hash(manifest["payload"]) == manifest["sha256"]
        protocol = read_json(directory / "comparison_protocol.json")
        assert audit_hash(protocol["payload"]) == protocol["sha256"]
        assert manifest["payload"]["protocol_sha256"] == protocol["sha256"]
        done = read_json(directory / "COMPLETED.json")
        assert done["experiment_sha256"] == manifest["sha256"]
        assert done["artifact_manifest_sha256"] == audit_file_hash(directory / "artifact_manifest.json")
        executed = read_json(directory / "executed_sources.json")
        for label, source in executed["cells"].items():
            expected = next("".join(c["source"]) for c in notebook["cells"]
                            if "".join(c["source"]).lstrip().startswith(f"# === {label}："))
            assert ast.dump(ast.parse(source), include_attributes=False) == ast.dump(ast.parse(expected), include_attributes=False)
        for item in read_json(directory / "artifact_manifest.json"):
            file = directory / item["file"]
            assert file.stat().st_size == item["bytes"] and audit_file_hash(file) == item["sha256"], file
            verified.append(str(file.relative_to(root)))
    base_manifest, control_manifest = [read_json(root / arm / "experiment_manifest.json")["payload"] for arm in ARMS]
    audit_validate_comparison(base_manifest["config"], control_manifest["config"])
    for key in ("protocol_sha256", "logic_sha256", "executed_cells_sha256", "data_sha256", "cache_sha256", "environment"):
        assert base_manifest[key] == control_manifest[key], key
    for filename, digest in control_manifest["shared_baseline_checkpoints"].items():
        assert audit_file_hash(root / "baseline" / filename) == digest
    pair_done = read_json(root / "PAIR_COMPLETED.json")
    for arm, digest in pair_done["arms"].items():
        assert audit_file_hash(root / arm / "COMPLETED.json") == digest
    for filename, digest in pair_done["comparison"].items():
        assert audit_file_hash(root / "comparison" / filename) == digest

    trials, dense, lca, cohort = {}, {}, {}, {}
    summary_verified = 0
    for arm in ARMS:
        directory = root / arm
        trials[arm] = pd.read_csv(directory / "v3_trial_predictions.csv")
        dense[arm] = pd.read_csv(directory / "v3_dense_trial_metrics.csv")
        lca[arm] = pd.read_csv(directory / "v3_lca_predictions.csv")
        cohort[arm] = pd.read_csv(directory / "v3_cohort_probe.csv")
        frame = trials[arm]
        assert not frame.duplicated(["trial_id", "model", "target"]).any()
        frame["error"] = np.abs(frame.truth - frame.pred)
        assert frame.subject.nunique() == 20 and frame.trial_id.nunique() == 438
        assert frame.groupby("subject").fold.nunique().eq(1).all()
        assert Counter(frame[frame.model == "Teacher"].drop_duplicates("trial_id").task) == {"BA":149, "HM":145, "HH":144}
        for _, row in pd.read_csv(directory / "v3_trial_summary.csv").iterrows():
            sub = selected(frame, row.task)
            sub = sub[(sub.model == row.model) & (sub.target == row.target)]
            score = sub.groupby("subject").error.mean().mean()
            assert np.isclose(score, row.macro_mae, atol=1e-12)
            summary_verified += 1
        for _, row in pd.read_csv(directory / "v3_dense_summary.csv").iterrows():
            sub = selected(dense[arm], row.task)
            scores = sub[sub.model == row.model].groupby("subject")[list(METRICS)].mean().mean()
            assert np.allclose(scores.to_numpy(), row[list(METRICS)].astype(float), atol=1e-12)
            summary_verified += 1
        for _, row in pd.read_csv(directory / "v3_hybrid_readout_summary.csv").iterrows():
            sub = lca[arm][lca[arm].model == row.model]
            assert len(sub) == sub.subject.nunique() == 10
            assert np.isclose(np.abs(sub.truth-sub.pred).mean(), row.lca_mae, atol=1e-12)
            assert np.isclose(spearmanr(sub.truth, sub.pred).statistic, row.lca_spearman, atol=1e-12)
            sub = cohort[arm][cohort[arm].model == row.model]
            assert len(sub) == sub.subject.nunique() == 20
            accuracy = np.mean((sub.prob >= .5).astype(int) == sub.truth)
            assert np.isclose(accuracy, row.cohort_bal_acc, atol=1e-12)
            summary_verified += 1

    paired = []
    for task in TASKS:
        for target in sorted(trials["baseline"].target.unique()):
            for group in ("all", "healthy", "affected", "nonaffected"):
                means = []
                for arm in ARMS:
                    sub = selected(trials[arm], task, group)
                    sub = sub[(sub.model == "Student_KD") & (sub.target == target)]
                    means.append(sub.groupby("subject").error.mean())
                paired.append(dict(task=task, target=target, group=group, **pair_stats(*means)))
    write_csv(out / "paired_trial_uncertainty.csv", paired)

    lca_rows, constant_rows = [], []
    for arm in ARMS:
        for model in lca[arm].model.unique():
            a = lca[arm][lca[arm].model == model].copy()
            a["error"] = np.abs(a.truth-a.pred)
            for _, row in a.iterrows():
                lca_rows.append(dict(arm=arm, model=model, subject=row.subject, fold=int(row.fold),
                                     truth=row.truth, pred=row.pred, error=row.error))
        values = lca[arm].drop_duplicates("subject").set_index("subject").truth.to_dict()
        for fold in read_json(root / arm / "fold_splits.json"):
            train_subjects = fold["fit_subjects"] + fold["validation_subjects"]
            train = [v for s,v in values.items() if s in train_subjects]
            for subject in fold["test_subjects"]:
                if subject in values:
                    for method, pred in (("train_mean", np.mean(train)), ("train_median", np.median(train))):
                        constant_rows.append(dict(arm=arm, method=method, subject=subject, fold=fold["fold"],
                                                   truth=values[subject], pred=pred, error=abs(values[subject]-pred)))
    write_csv(out / "lca_subject_errors.csv", lca_rows)
    write_csv(out / "lca_constant_baselines.csv", constant_rows)

    # Verify physical curves, probability arrays and scores without deserializing any pickle.
    canonical, curve_rows, phase_rows, frame_checks = {}, [], [], 0
    per_model_data = {}
    for arm in ARMS:
        for model in MODELS:
            for file in sorted((root / arm / "frame_predictions").glob(f"fold_*_{model}.npz")):
                with np.load(file, allow_pickle=False) as saved:
                    hz = int(saved["sample_rate_hz"])
                    assert hz == 50 and saved["offsets"][-1] == len(saved["pred_dense"])
                    for i, trial in enumerate(saved["trial_id"]):
                        lo, hi = saved["offsets"][i:i+2]
                        pred, truth = saved["pred_dense"][lo:hi], saved["truth_dense"][lo:hi]
                        pp, pt = saved["phase_pred"][lo:hi], saved["phase_truth"][lo:hi]
                        prob = saved["phase_prob"][lo:hi]
                        assert len(pred) == saved["lengths"][i]
                        assert np.allclose(prob.sum(1), 1, atol=1e-5) and np.array_equal(pp, prob.argmax(1))
                        meta = dict(arm=arm, model=model, trial_id=str(trial), subject=str(saved["subject"][i]),
                                    task=str(saved["task"][i]), group=str(saved["group"][i]), fold=int(saved["fold"][i]))
                        if trial not in canonical:
                            canonical[trial] = dict(meta, truth=truth.copy(), phase=pt.copy(), hz=hz)
                        else:
                            assert np.array_equal(truth, canonical[trial]["truth"])
                            assert np.array_equal(pt, canonical[trial]["phase"])
                        key = (arm, model, str(trial))
                        per_model_data[key] = pred.copy()
                        if arm == "no_trial_kd" and model in ("Teacher", "Student_Direct"):
                            assert np.array_equal(pred, per_model_data[("baseline", model, str(trial))])
                        metrics = dict(td_curve_mae_m=float(np.abs(pred[:,0]-truth[:,0]).mean()),
                            td_curve_r=correlation(pred[:,0], truth[:,0]),
                            wspeed_curve_mae_m_s=float(np.abs(pred[:,1]-truth[:,1]).mean()),
                            wspeed_curve_r=correlation(pred[:,1], truth[:,1]),
                            phase_acc=float(np.mean(pt==pp)), phase_macro_f1=f1(pt,pp))
                        exported = dense[arm][(dense[arm].trial_id == trial) & (dense[arm].model == model)].iloc[0]
                        assert all(np.isclose(metrics[k], exported[k], atol=1e-6, equal_nan=True) for k in METRICS)
                        frame_checks += 1
                        targets = trials[arm][(trials[arm].trial_id == trial) & (trials[arm].model == model)].set_index("target")
                        for target, derived, reference in (
                            ("wrist_path_m", float(np.sum((pred[:-1,1]+pred[1:,1])*.5)/hz),
                             float(np.sum((truth[:-1,1]+truth[1:,1])*.5)/hz)),
                            ("sternum_displacement_m", float(pred[:,0].max()), float(truth[:,0].max()))):
                            actual = float(targets.loc[target, "truth"])
                            head = float(targets.loc[target, "pred"])
                            curve_rows.append(dict(meta, target=target, truth=actual, head_pred=head,
                                curve_pred=derived, head_error=abs(head-actual), curve_error=abs(derived-actual),
                                curve_signed_error=derived-actual, reference_discretization_error=abs(reference-actual)))
    assert frame_checks == 438 * 6
    write_csv(out / "curve_readout_trial_metrics.csv", curve_rows)
    curves = pd.DataFrame(curve_rows)
    curve_summary = []
    for task in TASKS:
        sub = selected(curves, task)
        for (arm, model, target), data in sub.groupby(["arm", "model", "target"]):
            means = data.groupby("subject")[["head_error", "curve_error", "curve_signed_error", "reference_discretization_error"]].mean().mean()
            curve_summary.append(dict(task=task, arm=arm, model=model, target=target, **means.to_dict()))
    write_csv(out / "curve_readout_summary.csv", curve_summary)

    # Exploratory time-only comparator: boundaries estimated on the 14 internal-fit subjects.
    phase_reference = []
    for trial, record in canonical.items():
        labels = record["phase"]
        if set(labels) != {0, 1, 2}: raise ValueError("Reference does not contain all three phases")
        bounds = [np.flatnonzero(labels >= x)[0] / (len(labels)-1) for x in (1, 2)]
        phase_reference.append(dict(trial_id=trial, subject=record["subject"], task=record["task"],
                                    group=record["group"], enter=bounds[0], exit=bounds[1]))
    references = pd.DataFrame(phase_reference)
    for fold in read_json(root / "baseline/fold_splits.json"):
        for task in ("BA", "HM", "HH"):
            fit = references[(references.task == task) & references.subject.isin(fold["fit_subjects"])]
            bounds = fit.groupby("subject")[["enter", "exit"]].mean().median().to_numpy()
            for trial, record in canonical.items():
                if record["subject"] in fold["test_subjects"] and record["task"] == task:
                    truth = record["phase"]
                    clock = np.arange(len(truth)) / (len(truth)-1)
                    pred = (clock >= bounds[0]).astype(int) + (clock >= bounds[1]).astype(int)
                    phase_rows.append(dict(trial_id=trial, subject=record["subject"], task=task,
                                           fold=fold["fold"], phase_acc=float(np.mean(truth==pred)),
                                           phase_macro_f1=f1(truth,pred), enter_fraction=bounds[0], exit_fraction=bounds[1]))
    assert len(phase_rows) == 438
    write_csv(out / "time_only_phase_baseline.csv", phase_rows)

    history_rows = []
    for arm in ARMS:
        for _, best in pd.read_csv(root / arm / "best_epochs.csv").iterrows():
            data = read_json(root / arm / "training_history" / f"fold_{best.fold:02d}_{best.model}.json")
            assert len(data["history"]) == int(best.epochs_ran) == data["epochs_ran"]
            assert int(best.best_epoch) == data["best_epoch"]
            assert np.isclose(data["history"][int(best.best_epoch)-1]["val_loss"], best.best_val)
            history_rows.append(dict(arm=arm, fold=int(best.fold), model=best.model,
                best_epoch=int(best.best_epoch), epochs_ran=int(best.epochs_ran), best_val=best.best_val,
                logged_epoch_seconds=sum(r["seconds"] for r in data["history"]),
                reused=(arm=="no_trial_kd" and best.model in ("Teacher","Student_Direct"))))
    write_csv(out / "training_overview.csv", history_rows)

    verification = dict(subjects=20, valid_trials=438, tasks={"BA":149,"HM":145,"HH":144},
        artifact_hashes_verified=len(verified), published_summary_rows_verified=summary_verified,
        per_trial_frame_metrics_verified=frame_checks, same_data_code_protocol_environment=True,
        changed_parameter={"KD_TRIAL_WEIGHT":[.15,0]}, shared_teacher_direct_curves_identical=True,
        bootstrap="20000 paired participant resamples, seed 3201; conditional on saved models; no retraining",
        exploratory_additions=["physical curve readouts", "14-fit-subject time-only phase comparator", "L_CA fold-training constants"],
        executed_sources_match_notebook=True, pickle_deserialization=False)
    (out / "verification.json").write_text(json.dumps(verification,indent=2)+"\n")
    print(json.dumps(verification,indent=2))
    print("Saved analysis to", out)


if __name__ == "__main__":
    main()
