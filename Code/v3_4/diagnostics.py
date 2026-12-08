"""Clean fit/validation diagnostics only; never changes checkpoint selection."""

import copy
import numpy as np
import torch

SCALAR_ORDER = ("peak_td_m", "wrist_path_m", "compensation_ratio")


def validation_metrics(out, batch, scalers, subject_ids, expected_subjects, curve_values):
    """No fitting. Mean trials within each participant, then mean participants."""
    subjects = np.asarray(subject_ids, dtype=str)
    expected = sorted(map(str, expected_subjects))
    if sorted(set(subjects)) != expected or not expected:
        raise ValueError("Metrics must use exactly this fold's internal-validation participants")
    mu, sd = (torch.as_tensor(x, device=out["pred_trial_z"].device,
                             dtype=out["pred_trial_z"].dtype) for x in scalers["y_trial"])
    pred = (out["pred_trial_z"].detach() * sd + mu).cpu().numpy()
    truth = np.asarray(batch["y_trial_raw"], dtype=float)
    curve = curve_values.detach().cpu().numpy()
    valid = batch["valid"].detach().cpu().numpy()
    phase_pred = out["phase_logits"].detach().argmax(-1).cpu().numpy()
    phase_truth = batch["phase_lbl"].detach().cpu().numpy()
    if pred.shape != truth.shape or pred.shape != (len(subjects), 3) or curve.shape != (len(subjects), 2):
        raise ValueError("Invalid validation prediction shape")
    scalar = abs(pred-truth)
    path = abs(curve[:, 0]-truth[:, 1])
    phase = []
    for i in range(len(subjects)):
        y, p = phase_truth[i, valid[i]], phase_pred[i, valid[i]]
        if not np.isin(y, [0, 1, 2]).all() or not len(y):
            raise ValueError("Invalid valid-frame phase reference")
        matrix = np.bincount(3*y+p, minlength=9).reshape(3,3)
        denominator = matrix.sum(0)+matrix.sum(1)
        phase.append(np.divide(2*matrix.diagonal(), denominator,
                                out=np.zeros(3, dtype=float), where=denominator>0).mean())
    macro = lambda a: np.mean([np.asarray(a)[subjects==s].mean(axis=0) for s in expected],axis=0)
    result = dict(subjects=expected, n_trials=len(subjects), scalar_mae=macro(scalar).tolist(),
                  curve_path_mae=float(macro(path)), phase_f1=float(macro(phase)))
    validate_metrics(result)
    return result


def validate_metrics(metrics):
    values = np.asarray(metrics["scalar_mae"], dtype=float)
    if values.shape != (3,) or not np.isfinite(values).all() or (values<0).any():
        raise ValueError("Need three finite nonnegative scalar MAEs")
    if not np.isfinite(metrics["curve_path_mae"]) or metrics["curve_path_mae"]<0:
        raise ValueError("Invalid physical validation score")
    if not np.isfinite(metrics["phase_f1"]) or not 0<=metrics["phase_f1"]<=1:
        raise ValueError("Invalid phase F1")
    if not metrics.get("subjects") or len(set(metrics["subjects"]))!=len(metrics["subjects"]):
        raise ValueError("Missing/duplicate validation participants")
