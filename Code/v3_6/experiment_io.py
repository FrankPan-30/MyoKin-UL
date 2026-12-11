"""V3.6 experiment provenance, completed-fold restore, V35_ref reuse and comparison exports.

Embedded verbatim in the standalone Colab notebook; no repository import needed there.
"""

import ast
import csv
import hashlib
import json
import os
import tempfile
import types
from pathlib import Path

import numpy as np
import pandas as pd

V36_VARIANTS = ("V35_ref", "FK_v36")

AUDIT_SCHEMA = "bme3201-v3.6-audit-1"


def audit_jsonable(value):
    if isinstance(value, dict):
        return {str(k): audit_jsonable(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [audit_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def audit_hash(value):
    raw = json.dumps(audit_jsonable(value), sort_keys=True, ensure_ascii=False,
                     separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def audit_file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def audit_atomic(path, writer):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix="." + path.name + ".", dir=path.parent)
    os.close(fd)
    tmp = Path(name)
    try:
        writer(tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def audit_write_json(path, payload):
    def writer(tmp):
        tmp.write_text(json.dumps(audit_jsonable(payload), ensure_ascii=False,
                                  indent=2, allow_nan=False) + "\n", encoding="utf-8")
    audit_atomic(path, writer)


def audit_write_csv(path, rows):
    rows = list(rows)
    if not rows:
        raise ValueError(f"Refusing an empty audit table: {path}")
    def writer(tmp):
        with tmp.open("w", encoding="utf-8-sig", newline="") as stream:
            out = csv.DictWriter(stream, fieldnames=list(rows[0]))
            out.writeheader()
            out.writerows(rows)
    audit_atomic(path, writer)


def audit_freeze(path, payload):
    path = Path(path)
    expected = {"schema": AUDIT_SCHEMA, "sha256": audit_hash(payload),
                "payload": audit_jsonable(payload)}
    if path.exists():
        found = json.loads(path.read_text(encoding="utf-8"))
        if found != expected:
            raise ValueError(f"Identity mismatch: {path}. Use a new experiment/run ID; "
                             "do not overwrite this manifest or reuse its checkpoints.")
    else:
        audit_write_json(path, expected)
    return expected["sha256"]


def audit_code_hash(namespace, names):
    def code_record(code):
        def const(x):
            if isinstance(x, types.CodeType):
                return code_record(x)
            if isinstance(x, (bytes, bytearray)):
                return {"bytes": bytes(x).hex()}
            if isinstance(x, (tuple, frozenset)):
                return [const(v) for v in (sorted(x, key=repr) if isinstance(x, frozenset) else x)]
            if x is None or isinstance(x, (str, int, float, bool)):
                return x
            return repr(x)
        return {"bytecode": code.co_code.hex(), "constants": [const(v) for v in code.co_consts],
                "names": code.co_names, "varnames": code.co_varnames,
                "freevars": code.co_freevars, "cellvars": code.co_cellvars,
                "argcount": code.co_argcount, "kwonly": code.co_kwonlyargcount,
                "posonly": code.co_posonlyargcount, "flags": code.co_flags,
                "exceptiontable": getattr(code, "co_exceptiontable", b"").hex()}
    records = {}
    for name in sorted(names):
        obj = namespace[name]
        if isinstance(obj, type):
            records[name] = {n: code_record(v.__code__) for n, v in vars(obj).items()
                             if isinstance(v, types.FunctionType)}
        else:
            records[name] = {"code": code_record(obj.__code__),
                             "defaults": repr(obj.__defaults__), "kwdefaults": repr(obj.__kwdefaults__)}
    return audit_hash(records)


def audit_source_manifest(paths):
    return [{"file": Path(p).name, "bytes": Path(p).stat().st_size,
             "sha256": audit_file_hash(p)} for p in sorted(map(Path, paths))]


def audit_executed_sources(history):
    if not isinstance(history, list):
        raise ValueError("IPython execution history unavailable; run all notebook cells in order")
    cells = {}
    for label in ("Cell 2", "Cell 3", "Cell 4"):
        prefix = f"# === {label}："
        matches = [source for source in history if isinstance(source, str) and source.lstrip().startswith(prefix)]
        if not matches:
            raise ValueError(f"Missing executed {label}; run all notebook cells in order")
        cells[label] = matches[-1]
    syntax = {name: ast.dump(ast.parse(source), include_attributes=False) for name, source in cells.items()}
    return {"sha256": audit_hash(syntax), "cells": cells}


def audit_validate_fold(fold_spec, expected_uids):
    partitions = [fold_spec[k] for k in ("fit_trial_ids", "validation_trial_ids", "test_trial_ids")]
    parts = [set(x) for x in partitions]
    if any(len(x) != len(y) for x, y in zip(partitions, parts)):
        raise ValueError("Duplicate trial IDs within fold")
    if any(parts[i] & parts[j] for i in range(3) for j in range(i)):
        raise ValueError("Overlapping trial partitions")
    if set.union(*parts) != set(expected_uids):
        raise ValueError("Fold does not cover the selected trials exactly")
    subjects = [set(fold_spec[k]) for k in ("fit_subjects", "validation_subjects", "test_subjects")]
    if any(subjects[i] & subjects[j] for i in range(3) for j in range(i)):
        raise ValueError("Subject leakage across fold partitions")


def audit_environment_identity(environment):
    """GPU model is provenance only; not part of compatibility or resume identity."""
    return {key: value for key, value in audit_jsonable(environment).items() if key != "gpu"}


def audit_validate_comparison(reference, candidate, allowed=("FK_PRIOR", "CONS_WEIGHT")):
    def shared(record):
        record = audit_jsonable(record)
        return {k: v for k, v in record.items() if k not in allowed}
    if shared(reference) != shared(candidate):
        raise ValueError("Comparison contract changed outside the declared v3.6 ablation variables")


def audit_save_scalers(path, scalers):
    arrays = {}
    for key, value in scalers.items():
        if isinstance(value, tuple):
            arrays.update({f"{key}__{i}": np.asarray(v) for i, v in enumerate(value)})
        else:
            arrays[key] = np.asarray(value)
    def writer(tmp):
        with tmp.open("wb") as stream:
            np.savez_compressed(stream, **arrays)
    audit_atomic(path, writer)


def audit_scalers_equal(a, b, rtol=0.0, atol=0.0):
    if set(a) != set(b):
        return False
    for key in a:
        x = a[key] if isinstance(a[key], tuple) else (a[key],)
        y = b[key] if isinstance(b[key], tuple) else (b[key],)
        if len(x) != len(y):
            return False
        if rtol == 0.0 and atol == 0.0:
            if not all(np.array_equal(i, j, equal_nan=True) for i, j in zip(x, y)):
                return False
        else:
            if not all(np.allclose(i, j, rtol=rtol, atol=atol, equal_nan=True) for i, j in zip(x, y)):
                return False
    return True


def audit_save_checkpoint(path, payload):
    import torch
    required = {"schema", "identity", "teacher", "student_direct", "student_kd",
                "projector", "scalers", "training"}
    if not required.issubset(payload) or payload["schema"] != AUDIT_SCHEMA:
        raise ValueError("Incomplete completed-fold checkpoint")
    audit_atomic(path, lambda tmp: torch.save(payload, tmp))


def audit_load_checkpoint(path, identity, recomputed_scalers):
    import torch
    saved = torch.load(path, map_location="cpu", weights_only=False)
    if saved.get("schema") != AUDIT_SCHEMA or saved.get("identity") != identity:
        raise ValueError(f"Checkpoint identity mismatch: {path}; keep it and use a new run ID.")
    if not audit_scalers_equal(saved.get("scalers", {}), recomputed_scalers):
        raise ValueError(f"Fold scalers differ from checkpoint: {path}")
    for key in ("teacher", "student_direct", "student_kd", "projector", "training"):
        if key not in saved:
            raise ValueError(f"Checkpoint missing {key}: {path}")
    for key in ("Teacher", "Student_Direct", "Student_KD"):
        stats = saved["training"].get(key, {})
        if not stats.get("history") or not 1 <= stats.get("best_epoch", 0) <= stats.get("epochs_ran", 0):
            raise ValueError(f"Checkpoint missing valid training history: {path}/{key}")
    return saved


def audit_export_dense(path, metadata, lengths, predictions, truths, phase_prob,
                       phase_truth, embeddings, hz):
    lengths = np.asarray(lengths, dtype=np.int64)
    n = len(lengths)
    if not n or np.any(lengths < 1) or len(metadata) != n or hz <= 0:
        raise ValueError("Invalid dense-export metadata/lengths/sample rate")
    ids = [r["trial_id"] for r in metadata]
    if len(set(ids)) != n:
        raise ValueError("Duplicate dense-export trial_id")
    if any(len(x) != n for x in (predictions, truths, phase_prob, phase_truth, embeddings)):
        raise ValueError("Dense-export batch length mismatch")
    def flatten(arr):
        if any(len(arr[i]) < length for i, length in enumerate(lengths)):
            raise ValueError("Export length exceeds array length")
        return np.concatenate([np.asarray(arr[i])[:length] for i, length in enumerate(lengths)])
    pred, truth, prob, labels = map(flatten, (predictions, truths, phase_prob, phase_truth))
    if pred.shape[1:] != (2,) or truth.shape != pred.shape or prob.shape != (len(pred), 3):
        raise ValueError("Expected physical TD/speed curves and three phase probabilities")
    if not all(np.isfinite(x).all() for x in (pred, truth, prob, embeddings)):
        raise ValueError("Nonfinite valid-frame output")
    if not np.allclose(prob.sum(axis=1), 1, atol=1e-5) or np.any(prob < 0) or np.any(prob > 1):
        raise ValueError("Invalid phase probability")
    if not np.isin(labels, [0, 1, 2]).all():
        raise ValueError("Invalid valid-frame phase label")
    arrays = {k: np.asarray([r[k] for r in metadata]) for k in metadata[0]}
    arrays.update(offsets=np.r_[0, np.cumsum(lengths)], lengths=lengths,
                  frame_index=np.concatenate([np.arange(x) for x in lengths]),
                  time_s=np.concatenate([np.arange(x) / hz for x in lengths]),
                  time_basis=np.array("relative_to_trial_start"), sample_rate_hz=np.array(hz),
                  dense_columns=np.array(["td_displacement_m", "wrist_speed_m_s"]),
                  phase_names=np.array(["Outward", "Apex", "Return"]),
                  pred_dense=pred, truth_dense=truth, phase_prob=prob,
                  phase_pred=prob.argmax(axis=1), phase_truth=labels,
                  trial_embeddings=np.asarray(embeddings))
    def writer(tmp):
        with tmp.open("wb") as stream:
            np.savez_compressed(stream, **arrays)
    audit_atomic(path, writer)


def audit_run_groups(groups, runner, cleanup):
    if tuple(groups) != V36_VARIANTS:
        raise ValueError("Run V35_ref, then FK_v36")
    results = []
    for group in groups:
        try:
            results.append(runner(group))
        finally:
            cleanup()
    return results


def audit_curve_rows(metadata, lengths, pred_dense, true_dense, pred_trial, true_trial, hz=50):
    rows = []
    for i, length in enumerate(lengths):
        pred, truth = np.asarray(pred_dense[i, :length], float), np.asarray(true_dense[i, :length], float)
        integral = lambda x: float(np.sum((x[:-1, 1] + x[1:, 1]) * 0.5) / hz)
        for target, idx, curve, reference in (
                ("wrist_path_m", 1, integral(pred), integral(truth)),
                ("sternum_displacement_m", 0, float(pred[:, 0].max()), float(truth[:, 0].max()))):
            actual, head = float(true_trial[i, idx]), float(pred_trial[i, idx])
            rows.append(dict(metadata[i], target=target, truth=actual, head_pred=head, curve_pred=curve,
                             head_error=abs(head - actual), curve_error=abs(curve - actual),
                             consistency_error=abs(curve - head), signed_curve_error=curve - actual,
                             reference_discretization_error=abs(reference - actual)))
    return rows


def audit_physical_summary(directory):
    directory = Path(directory)
    files = sorted((directory / "physical_predictions").glob("*.csv"))
    data = pd.concat([pd.read_csv(p) for p in files], ignore_index=True)
    if data.duplicated(["trial_id", "model", "target"]).any():
        raise ValueError("Duplicate physical predictions")
    columns = ["head_error", "curve_error", "consistency_error", "signed_curve_error", "reference_discretization_error"]
    rows = []
    for task in ("ALL_TASKS", "BA", "HM", "HH"):
        tasks = data if task == "ALL_TASKS" else data[data.task == task]
        for group in ("all", "healthy", "affected", "nonaffected"):
            subset = tasks if group == "all" else tasks[tasks.group == group]
            for (model, target), block in subset.groupby(["model", "target"]):
                subjects = block.groupby("subject")[columns].mean()
                rows.append(dict(task=task, group=group, model=model, target=target,
                                 n_subjects=len(subjects), **subjects.mean().to_dict()))
    audit_write_csv(directory / "physical_readout_predictions.csv", data.to_dict("records"))
    audit_write_csv(directory / "physical_readout_summary.csv", rows)
    return rows


def audit_compare_groups(batch_dir):
    """FK_v36 - V35_ref comparisons: physical curves, 3 scalars, phase F1, AND 9-cell phase SPARC ranking."""
    root = Path(batch_dir)
    manifests = {arm: json.loads((root / arm / "experiment_manifest.json").read_text()) for arm in V36_VARIANTS}
    for arm, manifest in manifests.items():
        done = json.loads((root / arm / "COMPLETED.json").read_text())
        if done["experiment_sha256"] != manifest["sha256"]:
            raise ValueError("Incomplete group")
        if manifest["payload"]["protocol_sha256"] != manifests["V35_ref"]["payload"]["protocol_sha256"]:
            raise ValueError("Comparison protocol differs")
        audit_validate_comparison(manifests["V35_ref"]["payload"]["config"], manifest["payload"]["config"])
    contrasts = (("FK_v36_minus_V35_ref", "V35_ref", "FK_v36"),)
    phys = {arm: pd.read_csv(root / arm / "physical_readout_predictions.csv") for arm in V36_VARIANTS}
    trials = {arm: pd.read_csv(root / arm / "v3_trial_predictions.csv") for arm in V36_VARIANTS}
    for arm in V36_VARIANTS[1:]:
        for collection in (phys, trials):
            left, right = [collection[k].set_index(["trial_id", "model", "target"]).sort_index() for k in ("V35_ref", arm)]
            if not left.index.is_unique or not right.index.is_unique:
                raise ValueError("Duplicate paired prediction keys")
            for column in ("subject", "task", "group", "side", "fold"):
                if not left.index.equals(right.index) or not np.array_equal(left[column], right[column]):
                    raise ValueError("Comparison metadata differs")
            if not left.index.equals(right.index) or not np.array_equal(left.truth, right.truth):
                raise ValueError("Comparison trial IDs/targets differ")
            common = left.index.get_level_values("model").isin(["Teacher", "Student_Direct"])
            field = "head_pred" if collection is phys else "pred"
            if not np.allclose(left.loc[common, field], right.loc[common, field], atol=1e-7, rtol=1e-5):
                raise ValueError("Shared reference predictions changed")
            if collection is phys and not np.allclose(left.loc[common, "curve_pred"], right.loc[common, "curve_pred"], atol=1e-7, rtol=1e-5):
                raise ValueError("Shared reference curves changed")

    physical, safeguards, subjects, scalar_subjects = [], [], [], []
    for contrast, base, modified in contrasts:
        for task in ("ALL_TASKS", "BA", "HM", "HH"):
            for group in ("all", "healthy", "affected", "nonaffected"):
                def subset(frame):
                    frame = frame[frame.model == "Student_KD"]
                    if task != "ALL_TASKS":
                        frame = frame[frame.task == task]
                    if group != "all":
                        frame = frame[frame.group == group]
                    return frame
                for target in ("wrist_path_m", "sternum_displacement_m"):
                    for metric in ("curve_error", "head_error", "consistency_error"):
                        pairs = []
                        for arm in (base, modified):
                            frame = subset(phys[arm])
                            pairs.append(frame[frame.target == target].groupby("subject")[metric].mean().sort_index())
                        a, b = pairs
                        if not a.index.equals(b.index):
                            raise ValueError("Unpaired participants")
                        physical.append(dict(
                            contrast=contrast, task=task, group=group, target=target, metric=metric,
                            n_subjects=len(a), reference=float(a.mean()), modified=float(b.mean()),
                            delta=float((b - a).mean()), improved_subjects=int((b < a).sum()),
                        ))
                        for subject in a.index:
                            subjects.append(dict(
                                contrast=contrast, task=task, group=group, target=target, metric=metric,
                                subject=subject, reference=a[subject], modified=b[subject], delta=b[subject] - a[subject],
                            ))
                for target in ("wrist_path_m", "sternum_displacement_m", "trunk_comp_ratio"):
                    means = []
                    for arm in (base, modified):
                        frame = subset(trials[arm])
                        frame = frame[frame.target == target].copy()
                        frame["error"] = abs(frame.truth - frame.pred)
                        means.append(frame.groupby("subject").error.mean().sort_index())
                    a, b = means
                    if not a.index.equals(b.index):
                        raise ValueError("Unpaired scalar participants")
                    for subject in a.index:
                        scalar_subjects.append(dict(
                            contrast=contrast, task=task, group=group, target=target, subject=subject,
                            reference=a[subject], modified=b[subject], delta=b[subject] - a[subject],
                        ))
                    safeguards.append(dict(
                        contrast=contrast, task=task, group=group, target=target,
                        reference=float(a.mean()), modified=float(b.mean()),
                        delta=float((b - a).mean()), n_subjects=len(a),
                    ))

    out = root / "comparison"
    audit_write_csv(out / "physical_comparison.csv", physical)
    audit_write_csv(out / "subject_physical_deltas.csv", subjects)
    audit_write_csv(out / "scalar_safeguards.csv", safeguards)
    audit_write_csv(out / "subject_scalar_deltas.csv", scalar_subjects)

    for filename, keys, metrics, output in (
        ("v3_dense_summary.csv", ["task", "model"],
         ["td_curve_mae_m", "td_curve_r", "wspeed_curve_mae_m_s", "wspeed_curve_r", "phase_acc", "phase_macro_f1"],
         "curve_phase_comparison.csv"),
        ("v3_hybrid_readout_summary.csv", ["model"],
         ["cohort_bal_acc", "lca_mae", "lca_spearman"],
         "exploratory_readout_comparison.csv"),
    ):
        tables = {arm: pd.read_csv(root / arm / filename).set_index(keys).sort_index() for arm in V36_VARIANTS}
        rows = []
        for contrast, a, b in contrasts:
            if not tables[a].index.equals(tables[b].index):
                raise ValueError("Summary keys differ")
            for index in tables[a].index:
                identifiers = dict(zip(keys, index if isinstance(index, tuple) else (index,)))
                for metric in metrics:
                    x, y = float(tables[a].loc[index, metric]), float(tables[b].loc[index, metric])
                    rows.append(dict(contrast=contrast, **identifiers, metric=metric, reference=x, modified=y, delta=y - x))
        audit_write_csv(out / output, rows)

    sparc_fn = globals().get("evaluate_variant_sparc_ranking")
    if sparc_fn is None:
        from sparc_eval import evaluate_variant_sparc_ranking as sparc_fn
    sparc_df = sparc_fn(root, variants=V36_VARIANTS)

    primary_path = [r for r in physical if r["task"] == "ALL_TASKS" and r["group"] == "all"
                    and r["target"] == "wrist_path_m" and r["metric"] == "curve_error"]
    ba_ratio_sg = [r for r in safeguards if r["task"] == "BA" and r["group"] == "affected"
                   and r["target"] == "trunk_comp_ratio"]
    ba_out_sp = sparc_df[(sparc_df.task == "BA") & (sparc_df.phase == "Outward") & (sparc_df.boundary == "predicted")].to_dict("records")
    ba_ret_sp = sparc_df[(sparc_df.task == "BA") & (sparc_df.phase == "Return") & (sparc_df.boundary == "predicted")].to_dict("records")
    hh_apex_sp = sparc_df[(sparc_df.task == "HH") & (sparc_df.phase == "Apex") & (sparc_df.boundary == "predicted")].to_dict("records")
    hm_apex_sp = sparc_df[(sparc_df.task == "HM") & (sparc_df.phase == "Apex") & (sparc_df.boundary == "predicted")].to_dict("records")

    audit_write_json(out / "primary_result.json", dict(
        curve_path_contrasts=primary_path,
        ba_affected_ratio_safeguard=ba_ratio_sg,
        ba_outward_sparc_predicted=ba_out_sp,
        ba_return_sparc_predicted=ba_ret_sp,
        hh_apex_sparc_predicted=hh_apex_sp,
        hm_apex_sparc_predicted=hm_apex_sp,
        interpretation="Compare FK_v36 against the new V35_ref baseline across curve path, all 3 scalar safeguards (incl. BA affected ratio), boundary errors, and 9-cell SPARC ranking.",
    ))
    audit_write_json(root / "TWO_VARIANTS_COMPLETED.json", dict(
        arms={arm: audit_file_hash(root / arm / "COMPLETED.json") for arm in V36_VARIANTS},
        comparison={p.name: audit_file_hash(p) for p in sorted(out.iterdir()) if p.is_file()},
    ))
    return dict(physical=primary_path, sparc_summary=sparc_df)


def resolve_v35_reference(directory, legacy_config, v35_fk_config, environment, raw_hash, cache_hash, folds,
                          preprocess_source, model_source, strict_env_match=False):
    """Strict data/code/fold/weight verification for V35_ref (v3.5 FK_prior) reuse."""
    directory = Path(directory)
    if not directory.is_dir():
        raise FileNotFoundError(f"Need completed v3.5 FK_prior folder: {directory}")
    manifest = json.loads((directory / "experiment_manifest.json").read_text())
    payload = manifest["payload"]
    if manifest.get("schema") != "bme3201-v3.5-audit-1" or audit_hash(payload) != manifest["sha256"] or payload["arm"] != "FK_prior":
        raise ValueError("Reference must be the verified v3.5 FK_prior group")
    expected_cfg = dict(audit_jsonable(legacy_config), FK_PRIOR=audit_jsonable(v35_fk_config))
    if payload["config"] != expected_cfg:
        raise ValueError("V35_ref configuration differs; use the verified completed v3.5 FK_prior folder")
    env_match = audit_environment_identity(payload["environment"]) == audit_environment_identity(environment)
    if strict_env_match and not env_match:
        raise ValueError("V35_ref software/runtime settings differ; set STRICT_ENV_MATCH=False to record and continue")
    if not env_match:
        print("[v3.6 note] Colab runtime differs slightly from archived v3.5 environment; recorded in environment_records/.", flush=True)
    if payload["data_sha256"] != raw_hash:
        raise ValueError("V35_ref raw MAT data differs")
    cache_match = payload["cache_sha256"] == cache_hash
    if strict_env_match and not cache_match:
        raise ValueError("V35_ref cache differs")
    if not cache_match:
        print("[v3.6 note] cache file hash differs (e.g. rebuilt on updated NumPy/BLAS); raw MAT SHA-256 matches exactly and fold scalers will be verified within 1e-6.", flush=True)
    done = json.loads((directory / "COMPLETED.json").read_text())
    if done["experiment_sha256"] != manifest["sha256"] or done["artifact_manifest_sha256"] != audit_file_hash(directory / "artifact_manifest.json"):
        raise ValueError("V35_ref completion/hash chain differs")
    if json.loads((directory / "fold_splits.json").read_text()) != audit_jsonable(folds):
        raise ValueError("V35_ref folds differ")
    cells = json.loads((directory / "executed_sources.json").read_text())["cells"]
    for name, source in (("Cell 2", preprocess_source), ("Cell 3", model_source)):
        if ast.dump(ast.parse(cells[name]), include_attributes=False) != ast.dump(ast.parse(source), include_attributes=False):
            raise ValueError(f"V35_ref {name} differs")
    proto = json.loads((directory / "comparison_protocol.json").read_text())
    if audit_hash(proto["payload"]) != proto["sha256"] or proto["sha256"] != payload["protocol_sha256"]:
        raise ValueError("V35_ref protocol hash chain differs")
    assets = {x["file"]: x["sha256"] for x in json.loads((directory / "artifact_manifest.json").read_text())}
    hashes = {}
    for spec in folds:
        name = f"fold_{spec['fold']:02d}.pt"
        hashes[name] = audit_file_hash(directory / name)
        if hashes[name] != assets[name]:
            raise ValueError(f"V35_ref checkpoint changed: {name}")
    return dict(
        directory=str(directory),
        manifest_sha256=manifest["sha256"],
        payload=payload,
        protocol_payload=proto["payload"],
        checkpoint_sha256=hashes,
        reference_env_exact_match=env_match,
        reference_cache_exact_match=cache_match,
    )


def load_v35_reference(info, fold_spec, v35_scalers):
    import torch
    path = Path(info["directory"]) / f"fold_{fold_spec['fold']:02d}.pt"
    if audit_file_hash(path) != info["checkpoint_sha256"][path.name]:
        raise ValueError("V35_ref checkpoint changed after registration")
    saved = torch.load(path, map_location="cpu", weights_only=False)
    p = info["payload"]
    pp = info["protocol_payload"]
    fname = f"fold_{fold_spec['fold']:02d}.pt"
    expected = dict(
        experiment_sha256=info["manifest_sha256"],
        protocol_sha256=p["protocol_sha256"],
        fold_sha256=audit_hash(fold_spec),
        fold=fold_spec["fold"],
        data_sha256=p["data_sha256"],
        cache_sha256=p["cache_sha256"],
        reference_checkpoint_sha256=pp["reference"]["checkpoint_sha256"][fname],
        executed_logic_sha256=pp["logic_sha256"],
        executed_cells_sha256=pp["cells_sha256"],
    )
    if saved.get("schema") != "bme3201-v3.5-audit-1" or saved.get("identity") != expected:
        raise ValueError("V35_ref checkpoint identity mismatch")
    exact_cache = info.get("reference_cache_exact_match", True)
    ok_scalers = (audit_scalers_equal(saved.get("scalers", {}), v35_scalers) if exact_cache
                  else audit_scalers_equal(saved.get("scalers", {}), v35_scalers, rtol=1e-5, atol=1e-6))
    if not ok_scalers:
        raise ValueError("V35_ref scalers differ")
    for key in ("teacher", "student_direct", "student_kd", "projector", "training"):
        if key not in saved:
            raise ValueError(f"V35_ref missing {key}")
    return saved


def cpu_state(module):
    return {name: value.detach().cpu().clone() for name, value in module.state_dict().items()}


def states_equal(saved, actual):
    import torch
    return saved.keys() == actual.keys() and all(torch.equal(saved[k].cpu(), actual[k].detach().cpu()) for k in saved)
