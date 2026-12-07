"""Internal-validation-only, participant-macro checkpoint protection for v3.3."""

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


class GuardedSelector:
    """Keep B_ref unless a candidate passes all protections and strictly improves path MAE."""
    def __init__(self, reference, reference_epoch):
        validate_metrics(reference)
        self.reference = copy.deepcopy(reference)
        self.best = copy.deepcopy(reference)
        self.selected_source = "B_ref"
        self.selected_epoch = int(reference_epoch)
        self.trajectory_epoch = None
        self.records = []

    def consider(self, epoch, metrics):
        validate_metrics(metrics)
        if metrics["subjects"] != self.reference["subjects"] or metrics["n_trials"] != self.reference["n_trials"]:
            raise ValueError("Candidate uses different validation records")
        # Only numerical equality tolerance; no clinical/engineering non-inferiority margin.
        eps = 1e-12
        passed = np.asarray(metrics["scalar_mae"]) <= np.asarray(self.reference["scalar_mae"])+eps
        phase_ok = metrics["phase_f1"] >= self.reference["phase_f1"]-eps
        eligible = bool(passed.all() and phase_ok)
        improve = bool(eligible and metrics["curve_path_mae"] < self.best["curve_path_mae"]-eps)
        record = dict(epoch=int(epoch), curve_path_mae=metrics["curve_path_mae"],
            phase_f1=metrics["phase_f1"], eligible=eligible, accepted=improve,
            phase_pass=bool(phase_ok), **{f"scalar_{key}_mae":float(value) for key,value in zip(SCALAR_ORDER,metrics["scalar_mae"])},
            **{f"scalar_{key}_pass":bool(value) for key,value in zip(SCALAR_ORDER,passed)})
        self.records.append(record)
        if improve:
            self.best = copy.deepcopy(metrics)
            self.selected_source = "B_low"
            self.selected_epoch = int(epoch)
            self.trajectory_epoch = int(epoch)
        return improve

    def summary(self):
        return dict(reference=self.reference, selected=self.best, selected_source=self.selected_source,
                    selected_epoch=self.selected_epoch, trajectory_epoch=self.trajectory_epoch,
                    fallback_to_reference=self.selected_source=="B_ref", n_candidates=len(self.records),
                    eligible_candidates=sum(r["eligible"] for r in self.records),
                    rule="all three scalar MAEs <= B_ref, phase F1 >= B_ref, then minimize curve path MAE; internal validation only")
