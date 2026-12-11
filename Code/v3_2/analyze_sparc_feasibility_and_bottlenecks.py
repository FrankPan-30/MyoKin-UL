"""Step 06: Selective-prediction feasibility & bottleneck discrimination for phase SPARC.

Zero new training. Uses saved five-fold outputs, step04 frozen-B development records,
frozen baseline weights (Student_Direct & v3.2 A replay with OOF verification),
saved Teacher OOF predictions, and read-only common9 kinematic diagnostics.
"""
import argparse
import hashlib
import json
import os
import sys
import tempfile
from itertools import combinations
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "myokin_mpl_cache"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.signal import butter, sosfiltfilt
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "model_results/v3_2_BA_HM_HH_emg6_split3201_student3201_r01"
SPARC_DIR = SOURCE / "results/sparc_phase_analysis"
STEP04_DIR = SPARC_DIR / "step04"
OUT_DIR = SPARC_DIR / "step06_feasibility"

HZ = 50
TOL = 1e-10
PHASES = ["Outward", "Apex", "Return"]
WINTER_ALPHA = 0.785  # Winter (2009) textbook forearm/upper-arm ratio: 0.146 / 0.186


def sparc(speed, fs=HZ, cutoff=10.0, amplitude=0.05):
    """Exact SPARC definition matching Code/task_features.py."""
    if len(speed) < 8 or not np.isfinite(speed).all() or np.sum(speed) <= 1e-10:
        return np.nan
    nfft = 2 ** (int(np.ceil(np.log2(len(speed)))) + 4)
    spectrum = np.abs(np.fft.rfft(speed, n=nfft))
    spectrum /= spectrum.max()
    freq = np.fft.rfftfreq(nfft, 1 / fs)
    eligible = np.flatnonzero((freq <= cutoff) & (spectrum >= amplitude))
    if not len(eligible) or eligible[-1] < 1:
        return np.nan
    end = eligible[-1] + 1
    f, mag = freq[:end], spectrum[:end]
    return -float(np.sqrt((np.diff(f) / f[-1]) ** 2 + np.diff(mag) ** 2).sum())


def sparc_with_cutoff(speed, fs=HZ, cutoff=10.0, amplitude=0.05):
    if len(speed) < 8 or not np.isfinite(speed).all() or np.sum(speed) <= 1e-10:
        return np.nan, np.nan, np.nan
    nfft = 2 ** (int(np.ceil(np.log2(len(speed)))) + 4)
    spectrum = np.abs(np.fft.rfft(speed, n=nfft))
    spectrum /= spectrum.max()
    freq = np.fft.rfftfreq(nfft, 1 / fs)
    eligible = np.flatnonzero((freq <= cutoff) & (spectrum >= amplitude))
    if not len(eligible) or eligible[-1] < 1:
        return np.nan, np.nan, np.nan
    end = eligible[-1] + 1
    f, mag = freq[:end], spectrum[:end]
    val = -float(np.sqrt((np.diff(f) / f[-1]) ** 2 + np.diff(mag) ** 2).sum())
    hf = float(np.mean(spectrum[(freq >= 1.5) & (freq <= 10.0)]))
    return val, float(f[-1]), hf


def runs(labels, phase):
    edges = np.diff(np.r_[False, labels == phase, False].astype(int))
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))


def select_span(labels, phase):
    segs = runs(labels, phase)
    return max(segs, key=lambda x: x[1] - x[0]) if segs else None


def make_phase_labels(rel_wrist_xyz):
    exc = np.linalg.norm(rel_wrist_xyz - rel_wrist_xyz[0], axis=1)
    L = len(exc)
    labels = np.zeros(L, dtype=np.int64)
    pk = float(exc.max())
    if pk < 0.02 or L < 9:
        c1, c2 = L // 3, (2 * L) // 3
        labels[c1:c2] = 1
        labels[c2:] = 2
        return labels
    high = np.flatnonzero(exc >= 0.90 * pk)
    i_enter = max(1, int(high[0]))
    i_exit = min(L - 2, max(i_enter + 1, int(high[-1])))
    labels[:i_enter] = 0
    labels[i_enter : i_exit + 1] = 1
    labels[i_exit + 1 :] = 2
    return labels


def agree(ref, pred):
    if not np.isfinite(ref + pred) or abs(ref) <= TOL:
        return np.nan
    return 0.5 if abs(pred) <= TOL else float(np.sign(ref) == np.sign(pred))


def boot_ci(vals, seed=3201, n=4000):
    vals = np.asarray(vals, float)
    vals = vals[np.isfinite(vals)]
    if not len(vals):
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    samples = rng.choice(vals, (n, len(vals)), replace=True).mean(axis=1)
    return float(np.quantile(samples, 0.025)), float(np.quantile(samples, 0.975))


def auroc(scores, labels):
    scores = np.asarray(scores, float)
    labels = np.asarray(labels, float)
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if not len(pos) or not len(neg):
        return np.nan
    return float(np.mean((pos[:, None] > neg[None, :]) + 0.5 * (pos[:, None] == neg[None, :])))


def save_csv(df, name):
    df.to_csv(OUT_DIR / name, index=False, encoding="utf-8-sig")


# ---------------------------------------------------------------------------
# 1. Audit of existing pairwise prediction tables (Step 01-02 cross-check)
# ---------------------------------------------------------------------------
def audit_existing_tables():
    pp = pd.read_csv(SPARC_DIR / "pair_predictions.csv")
    ba = pp[(pp.task == "BA") & (pp.phase == "Outward")].copy()
    assert len(ba) == 600
    assert np.allclose(ba.reference_j - ba.reference_i, ba.delta_j_minus_i, atol=1e-12)
    assert np.allclose(ba.predicted_sparc_j - ba.predicted_sparc_i, ba.delta_prediction, atol=1e-12)
    assert (ba.delta_j_minus_i.abs() <= TOL).sum() == 0
    assert (ba.delta_prediction.abs() <= TOL).sum() == 0
    assert ((ba.status_i != "ok") | (ba.status_j != "ok")).sum() == 0
    assert (ba.agreement == 0.5).sum() == 0

    rows = []
    for subset, mask in [
        ("all", ba.delta_j_minus_i.abs() > TOL),
        ("stable40", ba.status40 == "stable"),
        ("sensitive40", ba.status40 == "sensitive"),
        ("stable100", ba.status100 == "stable"),
    ]:
        sub = ba[mask]
        for boundary in ["optical", "predicted"]:
            for method in ["Student_Direct", "v3.2 A", "v3.2 B"]:
                g = sub[(sub.boundary == boundary) & (sub.method == method)]
                by = g.groupby("subject").agreement.agg(["mean", "sum", "count"])
                lo, hi = boot_ci(by["mean"].values)
                rows.append(dict(
                    subset=subset, boundary=boundary, method=method,
                    patients=len(by), raw_correct=int(by["sum"].sum()),
                    raw_pairs=int(by["count"].sum()),
                    raw_accuracy=float(by["sum"].sum() / by["count"].sum()),
                    patient_macro_accuracy=float(by["mean"].mean()),
                    ci_low=lo, ci_high=hi,
                ))
    audit_df = pd.DataFrame(rows)
    save_csv(audit_df, "audit_ba_outward_summary.csv")

    # Per-patient audit table
    p_rows = []
    for subj in sorted(ba.subject.unique()):
        base = ba[(ba.subject == subj) & (ba.boundary == "optical") & (ba.method == "v3.2 B")]
        rec = dict(
            subject=subj, fold=int(base.fold.iloc[0]), side=str(base.side.iloc[0]),
            pairs_all=len(base),
            pairs_stable40=int((base.status40 == "stable").sum()),
            pairs_stable100=int((base.status100 == "stable").sum()),
        )
        for bnd, bt in [("optical", "opt"), ("predicted", "pred")]:
            for m, mt in [("Student_Direct", "Direct"), ("v3.2 A", "A"), ("v3.2 B", "B")]:
                g = ba[(ba.subject == subj) & (ba.boundary == bnd) & (ba.method == m)]
                gs = g[g.status40 == "stable"]
                rec[f"{bt}_{mt}_all_correct"] = int(g.agreement.sum())
                rec[f"{bt}_{mt}_st40_correct"] = int(gs.agreement.sum())
                rec[f"{bt}_{mt}_st40_acc"] = float(gs.agreement.mean())
        p_rows.append(rec)
    save_csv(pd.DataFrame(p_rows), "audit_ba_outward_per_patient.csv")
    return audit_df


# ---------------------------------------------------------------------------
# 2. Replay frozen Student_Direct & v3.2 A on fit/val/test (with verification)
# ---------------------------------------------------------------------------
def replay_direct_and_A(data_dir, cache_path):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from replay_sparc_development import load_inputs

    ns = load_inputs(data_dir, cache=cache_path)
    base_dir = SOURCE / "baseline"
    splits = json.loads((base_dir / "fold_splits.json").read_text())
    amp_splits = json.loads((SOURCE / "amplitude/fold_splits.json").read_text())
    assert splits == amp_splits
    sha_map = {x["file"]: x["sha256"] for x in json.loads((base_dir / "artifact_manifest.json").read_text())}
    ops40 = pd.read_csv(SPARC_DIR / "optical_pair_stability.csv").query("perturbation_ms==40").set_index(
        ["phase", "trial_i", "trial_j"]
    )
    saved_pp = pd.read_csv(SPARC_DIR / "pair_predictions.csv").query(
        'task=="BA" and phase=="Outward" and boundary=="predicted"'
    )

    torch.set_num_threads(2)
    pair_rows = []
    checks = []
    for method_name, ckpt_key, fp_tag in [
        ("Student_Direct", "student_direct", "Student_Direct"),
        ("v3.2 A", "student_kd", "Student_KD"),
    ]:
        t_rows = []
        for split in splits:
            fold = split["fold"]
            fname = f"fold_{fold:02d}.pt"
            assert hashlib.sha256((base_dir / fname).read_bytes()).hexdigest() == sha_map[fname]
            cp = torch.load(base_dir / fname, map_location="cpu", weights_only=False)
            scales = cp["scalers"]
            model = ns["DenseJointSemanticNet"](9, 6, 3, 20, 24, 3, len(ns["ACTIVE_PHYS_COLS"]), True, 0.25)
            model.load_state_dict(cp[ckpt_key])
            model.eval()
            for role in ["test", "fit", "validation"]:
                ids = np.flatnonzero(np.isin(ns["SUBJECTS"], split[f"{role}_subjects"]))
                assert set(ns["UIDS"][ids]) == set(split[f"{role}_trial_ids"])
                with torch.inference_mode():
                    batch = ns["build_batch"](ids, scales)
                    pred = model(batch, "common9", "emg6")
                    speed = pred["pred_dense"].numpy()[:, :, 1] * scales["dense_sd"][1]
                    phase = pred["phase_logits"].argmax(-1).numpy()
                if role == "test":
                    with np.load(base_dir / "frame_predictions" / f"fold_{fold:02d}_{fp_tag}.npz", allow_pickle=False) as old:
                        assert np.array_equal(old["trial_id"], ns["UIDS"][ids])
                        pred_cat = np.concatenate([speed[j, : int(ns["LENGTHS"][idx])] for j, idx in enumerate(ids)])
                        phase_cat = np.concatenate([phase[j, : int(ns["LENGTHS"][idx])] for j, idx in enumerate(ids)])
                        err = np.abs(old["pred_dense"][:, 1] - pred_cat)
                        checks.append(dict(
                            method=method_name, fold=fold,
                            speed_max_abs=float(err.max()), speed_mean_abs=float(err.mean()),
                            phase_match=float(np.mean(old["phase_pred"] == phase_cat)),
                        ))
                for j, idx in enumerate(ids):
                    if ns["GROUPS"][idx] != "affected" or ns["TASKS"][idx] != "BA":
                        continue
                    L = int(ns["LENGTHS"][idx])
                    y = ns["DENSE2"][idx, :L, 1].astype(float)
                    v = speed[j, :L].astype(float)
                    pt = ns["PHASE_LBL"][idx, :L]
                    pp = phase[j, :L]
                    ts = select_span(pt, 0)
                    ps = select_span(pp, 0)
                    t_rows.append(dict(
                        method=method_name, role=role, fold=fold, subject=str(ns["SUBJECTS"][idx]),
                        side=str(ns["SIDES"][idx]), task="BA", phase="Outward",
                        trial_id=str(ns["UIDS"][idx]), repetition=int(ns["REPETITIONS"][idx]),
                        optical_sparc=sparc(y[ts[0] : ts[1]]),
                        fixed_sparc=sparc(v[ts[0] : ts[1]]),
                        auto_sparc=sparc(v[ps[0] : ps[1]]) if ps else np.nan,
                    ))
        tdf = pd.DataFrame(t_rows)
        for key, g in tdf.groupby(["method", "role", "fold", "subject", "side", "task", "phase"]):
            for i, j in combinations(g.sort_values("repetition").itertuples(), 2):
                st = ops40.loc[("Outward", i.trial_id, j.trial_id), "status"]
                gold = j.optical_sparc - i.optical_sparc
                fixed = j.fixed_sparc - i.fixed_sparc
                auto = j.auto_sparc - i.auto_sparc
                pair_rows.append(dict(
                    method=key[0], role=key[1], fold=key[2], subject=key[3], side=key[4],
                    task=key[5], phase=key[6], trial_i=i.trial_id, trial_j=j.trial_id,
                    stable40=(st == "stable"), sparc_ref_delta=gold,
                    sparc_fixed_delta=fixed, sparc_auto_delta=auto,
                    fixed_score=agree(gold, fixed), auto_score=agree(gold, auto),
                ))

    pdf = pd.DataFrame(pair_rows)
    for m in ["Student_Direct", "v3.2 A"]:
        rep_t = pdf[(pdf.method == m) & (pdf.role == "test")].set_index(["trial_i", "trial_j"])
        sav_t = saved_pp[saved_pp.method == m].set_index(["trial_i", "trial_j"])
        assert (rep_t.loc[sav_t.index, "auto_score"] == sav_t["agreement"]).all()

    save_csv(pd.DataFrame(checks), "replay_verification_direct_A.csv")
    save_csv(pdf[pdf.role.isin(["fit", "validation"])], "dev_pairs_direct_A.csv")
    return ns, pdf


# ---------------------------------------------------------------------------
# 3. Selective-prediction feasibility (Frozen B primary + A, Direct)
# ---------------------------------------------------------------------------
def evaluate_selective_curve(dev_df, test_df, method_name, subset_name="all"):
    """Compute fit-quantile and fixed-threshold accuracy-coverage tables with strict fold isolation."""
    fit_all = dev_df[dev_df.role == "fit"].copy()
    val_all = dev_df[dev_df.role == "validation"].copy()
    tst_all = test_df.copy()

    for df in (fit_all, val_all, tst_all):
        df["abs_auto"] = df["sparc_auto_delta"].abs()

    # Strict fold isolation assertion
    for f in range(1, 6):
        fs = set(fit_all[fit_all.fold == f].subject)
        vs = set(val_all[val_all.fold == f].subject)
        ts = set(tst_all[tst_all.fold == f].subject)
        assert fs.isdisjoint(vs) and fs.isdisjoint(ts) and vs.isdisjoint(ts)

    def eval_split(df, taus_by_fold, use_subset):
        sub = df[df.stable40] if use_subset == "stable40" else df
        # Patient-level aggregation (if a subject appears in multiple folds as in fit, avg across folds first)
        per_pt_cov, per_pt_acc, zero_pts = [], [], []
        raw_k, raw_c, raw_n = 0, 0, 0
        details = []
        for subj, sg in sub.groupby("subject"):
            f_covs, f_accs = [], []
            sk, sc, sn = 0, 0, 0
            for f, fg in sg.groupby("fold"):
                sel = fg[fg.abs_auto >= taus_by_fold[f]]
                k, c, n = len(sel), int(sel.auto_score.sum()), len(fg)
                f_covs.append(k / n if n else np.nan)
                if k > 0:
                    f_accs.append(c / k)
                sk += k; sc += c; sn += n
            raw_k += sk; raw_c += sc; raw_n += sn
            per_pt_cov.append(float(np.mean(f_covs)))
            if len(f_accs) > 0:
                per_pt_acc.append(float(np.mean(f_accs)))
            else:
                per_pt_acc.append(np.nan)
                zero_pts.append(subj)
            details.append(f"{subj}:{sc}/{sk}")
        acc_lo, acc_hi = boot_ci(per_pt_acc)
        cov_lo, cov_hi = boot_ci(per_pt_cov)
        return dict(
            cov_macro=float(np.mean(per_pt_cov)), cov_ci_low=cov_lo, cov_ci_high=cov_hi,
            acc_macro=float(np.nanmean(per_pt_acc)) if np.any(np.isfinite(per_pt_acc)) else np.nan,
            acc_ci_low=acc_lo, acc_ci_high=acc_hi,
            raw_correct=raw_c, raw_judged=raw_k, raw_candidates=raw_n,
            raw_acc=float(raw_c / raw_k) if raw_k else np.nan,
            covered_patients=len(per_pt_cov) - len(zero_pts),
            total_patients=len(per_pt_cov),
            zero_output_count=len(zero_pts),
            zero_output_patients=",".join(zero_pts),
            per_patient_counts=" ".join(details),
        )

    rows = []
    # Fit quantiles (thresholds ALWAYS computed strictly on fit ALL pairs per fold!)
    for q in [0.0, 0.10, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.70, 0.75, 0.80]:
        taus = {f: (0.0 if q == 0.0 else float(fit_all[fit_all.fold == f].abs_auto.quantile(q))) for f in range(1, 6)}
        for split_name, df in [("fit", fit_all), ("validation", val_all), ("outer_test_secondary", tst_all)]:
            res = eval_split(df, taus, subset_name)
            rows.append(dict(
                method=method_name, subset=subset_name, threshold_type="fit_quantile",
                rule=f"Q{int(round(q*100)):02d}", split=split_name,
                tau_mean=float(np.mean(list(taus.values()))),
                tau_min=float(min(taus.values())), tau_max=float(max(taus.values())),
                **res,
            ))
    # Fixed physical thresholds
    for tau in [0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]:
        taus = {f: tau for f in range(1, 6)}
        for split_name, df in [("fit", fit_all), ("validation", val_all), ("outer_test_secondary", tst_all)]:
            res = eval_split(df, taus, subset_name)
            rows.append(dict(
                method=method_name, subset=subset_name, threshold_type="fixed_tau",
                rule=f"tau={tau:.2f}", split=split_name,
                tau_mean=tau, tau_min=tau, tau_max=tau,
                **res,
            ))
    return pd.DataFrame(rows)


def run_feasibility(direct_A_pairs):
    # Load Frozen B development pairs directly from step04/pair_diagnostics.csv
    b_dev = pd.read_csv(STEP04_DIR / "pair_diagnostics.csv").query('task=="BA" and phase=="Outward"').copy()
    b_dev["method"] = "v3.2 B"
    saved_pp = pd.read_csv(SPARC_DIR / "pair_predictions.csv").query(
        'task=="BA" and phase=="Outward" and boundary=="predicted"'
    ).copy()

    def prep_test(method):
        g = saved_pp[saved_pp.method == method].copy()
        return g.rename(columns={"delta_j_minus_i": "sparc_ref_delta", "delta_prediction": "sparc_auto_delta",
                                 "agreement": "auto_score"}).assign(stable40=lambda d: d.status40 == "stable")

    tables = []
    mono_rows = []
    pt_val_rows = []

    datasets = [
        ("v3.2 B", b_dev, prep_test("v3.2 B")),
        ("v3.2 A", direct_A_pairs[direct_A_pairs.method == "v3.2 A"], prep_test("v3.2 A")),
        ("Student_Direct", direct_A_pairs[direct_A_pairs.method == "Student_Direct"], prep_test("Student_Direct")),
    ]

    for mname, dev_df, tst_df in datasets:
        tables.append(evaluate_selective_curve(dev_df, tst_df, mname, "all"))
        if mname == "v3.2 B":
            tables.append(evaluate_selective_curve(dev_df, tst_df, mname, "stable40"))

        # Monotonicity diagnostics
        for split_name, df in [
            ("fit", dev_df[dev_df.role == "fit"]),
            ("validation", dev_df[dev_df.role == "validation"]),
            ("outer_test_secondary", tst_df),
        ]:
            x = df["sparc_auto_delta"].abs().values
            y = df["auto_score"].values
            p_aucs = []
            for subj, sg in df.groupby("subject"):
                s_aucs = [auroc(fg["sparc_auto_delta"].abs(), fg["auto_score"]) for _, fg in sg.groupby("fold")]
                s_aucs = [v for v in s_aucs if np.isfinite(v)]
                if s_aucs:
                    p_aucs.append(float(np.mean(s_aucs)))
            mono_rows.append(dict(
                method=mname, split=split_name, pairs=len(df), patients=df.subject.nunique(),
                pooled_auroc=auroc(x, y),
                pooled_spearman=float(spearmanr(x, y).statistic),
                patient_macro_auroc=float(np.nanmean(p_aucs)),
                mean_abs_delta_right=float(x[y == 1].mean()),
                mean_abs_delta_wrong=float(x[y == 0].mean()),
            ))

        # Per-patient internal validation breakdown (exposes Simpson's paradox)
        val = dev_df[dev_df.role == "validation"]
        for (f, subj), g in val.groupby(["fold", "subject"]):
            xa = g["sparc_auto_delta"].abs()
            pt_val_rows.append(dict(
                method=mname, fold=int(f), subject=subj, pairs=len(g),
                fixed_correct=int(g.fixed_score.sum()), auto_correct=int(g.auto_score.sum()),
                auto_acc=float(g.auto_score.mean()), stable40_pairs=int(g.stable40.sum()),
                stable40_auto_correct=int(g[g.stable40].auto_score.sum()),
                within_auroc=auroc(xa, g.auto_score),
                abs_delta_min=float(xa.min()), abs_delta_median=float(xa.median()),
                abs_delta_max=float(xa.max()),
                abs_delta_right_mean=float(xa[g.auto_score == 1].mean()),
                abs_delta_wrong_mean=float(xa[g.auto_score == 0].mean()),
            ))

    feas_df = pd.concat(tables, ignore_index=True)
    mono_df = pd.DataFrame(mono_rows)
    pt_val_df = pd.DataFrame(pt_val_rows)
    save_csv(feas_df, "selective_accuracy_coverage_all_models.csv")
    save_csv(mono_df, "confidence_monotonicity_summary.csv")
    save_csv(pt_val_df, "internal_val_per_patient_confidence.csv")
    return feas_df, mono_df, pt_val_df


# ---------------------------------------------------------------------------
# 4. Bottleneck discrimination: Teacher, 2x2 decomposition, common9 FK & IMU stress
# ---------------------------------------------------------------------------
def run_bottleneck_diagnostics(ns):
    manifest = pd.read_csv(SOURCE / "baseline/trial_manifest.csv").set_index("trial_id")
    ops40 = pd.read_csv(SPARC_DIR / "optical_pair_stability.csv").query("perturbation_ms==40").set_index(
        ["phase", "trial_i", "trial_j"]
    )
    ops100 = pd.read_csv(SPARC_DIR / "optical_pair_stability.csv").query("perturbation_ms==100").set_index(
        ["phase", "trial_i", "trial_j"]
    )

    model_specs = {
        "Teacher": ("baseline", "Teacher"),
        "Student_Direct": ("baseline", "Student_Direct"),
        "v3.2 A": ("baseline", "Student_KD"),
        "v3.2 B": ("amplitude", "Student_KD"),
    }

    t_rows = []
    for mname, (arm, tag) in model_specs.items():
        for fold in range(1, 6):
            with np.load(SOURCE / arm / "frame_predictions" / f"fold_{fold:02d}_{tag}.npz", allow_pickle=False) as z:
                for j, tid in enumerate(z["trial_id"]):
                    tid = str(tid)
                    if z["group"][j] != "affected":
                        continue
                    task = str(z["task"][j])
                    if task not in ("BA", "HM"):
                        continue
                    a, b = z["offsets"][j : j + 2]
                    y = z["truth_dense"][a:b, 1].astype(float)
                    v = z["pred_dense"][a:b, 1].astype(float)
                    pt = z["phase_truth"][a:b]
                    pp = z["phase_pred"][a:b]
                    ph_idx = 0 if task == "BA" else 1
                    ph_name = "Outward" if task == "BA" else "Apex"
                    ts = select_span(pt, ph_idx)
                    ps = select_span(pp, ph_idx)
                    s_yy, fc_yy, hf_yy = sparc_with_cutoff(y[ts[0] : ts[1]])
                    s_vy, fc_vy, hf_vy = sparc_with_cutoff(v[ts[0] : ts[1]])
                    s_yp, _, _ = sparc_with_cutoff(y[ps[0] : ps[1]]) if ps else (np.nan, np.nan, np.nan)
                    s_vp, fc_vp, _ = sparc_with_cutoff(v[ps[0] : ps[1]]) if ps else (np.nan, np.nan, np.nan)
                    t_rows.append(dict(
                        method=mname, fold=fold, subject=str(z["subject"][j]), task=task, phase=ph_name,
                        trial_id=tid, rep=int(manifest.loc[tid, "repetition"]),
                        s_yy=s_yy, s_vy=s_vy, s_yp=s_yp, s_vp=s_vp,
                        fc_yy=fc_yy, fc_vy=fc_vy, hf_yy=hf_yy, hf_vy=hf_vy,
                        p10_y=float(np.percentile(y[ts[0] : ts[1]], 10)),
                        p10_v=float(np.percentile(v[ts[0] : ts[1]], 10)),
                        end_err_ms=(ps[1] - ts[1]) * 20.0 if ps else np.nan,
                        sparc_auto_minus_fixed=s_vp - s_vy,
                        speed_r=float(np.corrcoef(y[ts[0] : ts[1]], v[ts[0] : ts[1]])[0, 1]),
                    ))
    tdf = pd.DataFrame(t_rows)
    save_csv(tdf, "bottleneck_neural_trial_diagnostics.csv")

    # 2x2 decomposition across neural models
    p_rows = []
    for (mname, subj, task, phase), g in tdf.groupby(["method", "subject", "task", "phase"]):
        for r1, r2 in combinations(g.sort_values("rep").itertuples(), 2):
            st40 = ops40.loc[(phase, r1.trial_id, r2.trial_id), "status"]
            st100 = ops100.loc[(phase, r1.trial_id, r2.trial_id), "status"]
            dref = r2.s_yy - r1.s_yy
            p_rows.append(dict(
                method=mname, subject=subj, task=task, phase=phase, st40=st40, st100=st100,
                dref=dref, d_vy=r2.s_vy - r1.s_vy, d_vp=r2.s_vp - r1.s_vp,
                a_vy=agree(dref, r2.s_vy - r1.s_vy),
                a_yp=agree(dref, r2.s_yp - r1.s_yp),
                a_vp=agree(dref, r2.s_vp - r1.s_vp),
            ))
    pdf = pd.DataFrame(p_rows)

    decomp_rows = []
    for (task, phase), sub_tp in pdf.groupby(["task", "phase"]):
        for subname, cond in [
            ("all", lambda d: d.dref.abs() > TOL),
            ("stable40", lambda d: d.st40 == "stable"),
            ("stable100", lambda d: d.st100 == "stable"),
        ]:
            for m in model_specs:
                g = sub_tp[sub_tp.method == m]
                g = g[cond(g)]
                by = g.groupby("subject")[["a_vy", "a_yp", "a_vp"]].mean()
                decomp_rows.append(dict(
                    task=task, phase=phase, subset=subname, method=m,
                    patients=len(by), pairs=len(g),
                    pred_speed_opt_win=float(by.a_vy.mean()),
                    opt_speed_pred_win=float(by.a_yp.mean()),
                    pred_speed_pred_win=float(by.a_vp.mean()),
                    median_abs_delta_ratio_fixed=float(g.d_vy.abs().median() / g.dref.abs().median()),
                    median_abs_delta_ratio_auto=float(g.d_vp.abs().median() / g.dref.abs().median()),
                ))
    decomp_df = pd.DataFrame(decomp_rows)
    save_csv(decomp_df, "bottleneck_2x2_neural_decomposition.csv")

    # Spectral & boundary summary for BA Outward
    ba_t = tdf[(tdf.task == "BA") & (tdf.phase == "Outward")]
    spec_rows = []
    for m in model_specs:
        g = ba_t[ba_t.method == m]
        by = g.groupby("subject").mean(numeric_only=True)
        ws = g.groupby("subject")[["s_yy", "s_vy", "s_vp"]].std().mean()
        spec_rows.append(dict(
            method=m, speed_r=float(by.speed_r.mean()),
            p10_bias=float((by.p10_v - by.p10_y).mean()),
            fc_ref_hz=float(by.fc_yy.mean()), fc_pred_opt_hz=float(by.fc_vy.mean()),
            ws_std_ref=float(ws.s_yy), ws_std_pred_opt=float(ws.s_vy), ws_std_pred_auto=float(ws.s_vp),
            end_err_mean_ms=float(by.end_err_ms.mean()),
            end_err_mae_ms=float(g.end_err_ms.abs().groupby(g.subject).mean().mean()),
            corr_end_vs_sparc_shift=float(np.corrcoef(g.end_err_ms, g.sparc_auto_minus_fixed)[0, 1]),
        ))
    spec_df = pd.DataFrame(spec_rows)
    save_csv(spec_df, "bottleneck_ba_spectral_boundary_summary.csv")

    # Zero-training common9 FK diagnostics across all 9 task x phase + alpha sensitivity + selective curve + IMU stress
    C9, O15, D2, PL = ns["COMMON9"], ns["OPTICAL15"], ns["DENSE2"], ns["PHASE_LBL"]
    LEN, UID, SUB, TSK, GRP, REP = ns["LENGTHS"], ns["UIDS"], ns["SUBJECTS"], ns["TASKS"], ns["GROUPS"], ns["REPETITIONS"]
    TGT, TGT_COLS = ns["TARGETS_RAW"], list(ns["TARGET_NAMES"]) if "TARGET_NAMES" in ns else ["sternum_displacement_m", "wrist_path_m", "trunk_comp_ratio", "wrist_sparc", "mean_speed_m_s", "capacity"]

    fk_trials = []
    for idx in range(len(UID)):
        if GRP[idx] != "affected":
            continue
        L = int(LEN[idx])
        c9 = C9[idx, :L].astype(float)
        o15 = O15[idx, :L].astype(float)
        y_glob = D2[idx, :L, 1].astype(float)
        td = D2[idx, :L, 0].astype(float)
        pt = PL[idx, :L]
        v_rel = np.linalg.norm(o15[:, 12:15], axis=1)
        rk = c9[:, 0:3] + WINTER_ALPHA * c9[:, 3:6]
        vk = np.linalg.norm(np.gradient(rk, 1.0 / HZ, axis=0), axis=1)
        pk = make_phase_labels(rk)
        for pi, pname in enumerate(PHASES):
            ts = select_span(pt, pi)
            ks = select_span(pk, pi)
            fk_trials.append(dict(
                subject=str(SUB[idx]), task=str(TSK[idx]), phase=pname,
                trial_id=str(UID[idx]), rep=int(REP[idx]),
                s_glob=sparc(y_glob[ts[0] : ts[1]]),
                s_rel_opt=sparc(v_rel[ts[0] : ts[1]]),
                s_fk_opt=sparc(vk[ts[0] : ts[1]]),
                s_fk_auto=sparc(vk[ks[0] : ks[1]]) if ks else np.nan,
                s_glob_fkwin=sparc(y_glob[ks[0] : ks[1]]) if ks else np.nan,
                fk_end_err_ms=(ks[1] - ts[1]) * 20.0 if ks else np.nan,
                comp_ratio=float(TGT[idx, 2]),
                lca=float(TGT[idx, 5]),
                td_max_cm=float(100.0 * td[ts[0] : ts[1]].max()),
            ))
    fk_tdf = pd.DataFrame(fk_trials)

    fk_task_rows = []
    fk_ba_pairs = []
    for (task, phase), g in fk_tdf.groupby(["task", "phase"]):
        pr = []
        for subj, sg in g.groupby("subject"):
            for i, j in combinations(sg.sort_values("rep").itertuples(), 2):
                st40 = ops40.loc[(phase, i.trial_id, j.trial_id), "status"]
                d = j.s_glob - i.s_glob
                rec = dict(
                    subject=subj, task=task, phase=phase, trial_i=i.trial_id, trial_j=j.trial_id,
                    st40=st40, d_ref=d, d_fk_auto=j.s_fk_auto - i.s_fk_auto,
                    a_rel=agree(d, j.s_rel_opt - i.s_rel_opt),
                    a_fk_opt=agree(d, j.s_fk_opt - i.s_fk_opt),
                    a_fk_auto=agree(d, j.s_fk_auto - i.s_fk_auto),
                    a_glob_fkwin=agree(d, j.s_glob_fkwin - i.s_glob_fkwin),
                )
                pr.append(rec)
                if task == "BA" and phase == "Outward":
                    fk_ba_pairs.append(rec)
        pf = pd.DataFrame(pr)
        st = pf[pf.st40 == "stable"]
        err_auto = g.s_fk_auto - g.s_glob
        fk_task_rows.append(dict(
            task=task, phase=phase, alpha=WINTER_ALPHA,
            mae_auto=float(err_auto.abs().groupby(g.subject).mean().mean()),
            bias_auto=float(err_auto.groupby(g.subject).mean().mean()),
            all_opt_rel=float(pf.groupby("subject").a_rel.mean().mean()),
            all_fk_opt=float(pf.groupby("subject").a_fk_opt.mean().mean()),
            all_fk_auto=float(pf.groupby("subject").a_fk_auto.mean().mean()),
            st40_fk_opt=float(st.groupby("subject").a_fk_opt.mean().mean()),
            st40_fk_auto=float(st.groupby("subject").a_fk_auto.mean().mean()),
        ))
    fk_task_df = pd.DataFrame(fk_task_rows)
    save_csv(fk_task_df, "common9_fk_all_tasks_summary.csv")

    # Alpha sensitivity & trunk compensation per patient on BA Outward
    ba_fk_t = fk_tdf[(fk_tdf.task == "BA") & (fk_tdf.phase == "Outward")]
    ba_fk_p = pd.DataFrame(fk_ba_pairs)
    pt_trunk_rows = []
    for subj, sg in ba_fk_t.groupby("subject"):
        pg = ba_fk_p[ba_fk_p.subject == subj]
        pgs = pg[pg.st40 == "stable"]
        pt_trunk_rows.append(dict(
            subject=subj, lca=float(sg.lca.iloc[0]),
            comp_ratio=float(sg.comp_ratio.mean()), td_max_cm=float(sg.td_max_cm.mean()),
            opt_rel_all=float(pg.a_rel.mean()),
            fk_opt_all=float(pg.a_fk_opt.mean()), fk_auto_all=float(pg.a_fk_auto.mean()),
            fk_auto_st40=float(pgs.a_fk_auto.mean()), fk_end_err_mae_ms=float(sg.fk_end_err_ms.abs().mean()),
        ))
    trunk_df = pd.DataFrame(pt_trunk_rows).sort_values("comp_ratio", ascending=False)
    save_csv(trunk_df, "common9_fk_trunk_compensation_per_patient.csv")

    # Selective prediction curve for zero-training common9 FK (Winter alpha=0.785) using fit-only thresholds
    splits = json.loads((SOURCE / "amplitude/fold_splits.json").read_text())
    ba_fk_p["abs_fk"] = ba_fk_p["d_fk_auto"].abs()
    fk_sel_rows = []
    for q in [0.0, 0.10, 0.20, 0.25, 0.30, 0.40]:
        vc, va, vz, tc, ta, tz, taus = [], [], [], [], [], [], []
        for sp in splits:
            fit_st = [s for s in sp["fit_subjects"] if s.startswith("ST")]
            val_st = [s for s in sp["validation_subjects"] if s.startswith("ST")]
            tst_st = [s for s in sp["test_subjects"] if s.startswith("ST")]
            tau = 0.0 if q == 0.0 else float(ba_fk_p[ba_fk_p.subject.isin(fit_st)].abs_fk.quantile(q))
            taus.append(tau)
            for s in val_st:
                g = ba_fk_p[ba_fk_p.subject == s]
                sel = g[g.abs_fk >= tau]
                vc.append(len(sel) / len(g))
                if len(sel): va.append(sel.a_fk_auto.mean())
                else: va.append(np.nan); vz.append(s)
            for s in tst_st:
                g = ba_fk_p[ba_fk_p.subject == s]
                sel = g[g.abs_fk >= tau]
                tc.append(len(sel) / len(g))
                if len(sel): ta.append(sel.a_fk_auto.mean())
                else: ta.append(np.nan); tz.append(s)
        vlo, vhi = boot_ci(va); tlo, thi = boot_ci(ta)
        fk_sel_rows.append(dict(
            rule=f"Q{int(round(q*100)):02d}", tau_mean=float(np.mean(taus)),
            val_cov=float(np.mean(vc)), val_acc=float(np.nanmean(va)), val_ci_low=vlo, val_ci_high=vhi,
            val_covered=5 - len(vz), val_zero=",".join(vz),
            test_cov=float(np.mean(tc)), test_acc=float(np.nanmean(ta)), test_ci_low=tlo, test_ci_high=thi,
            test_covered=10 - len(tz), test_zero=",".join(tz),
        ))
    fk_sel_df = pd.DataFrame(fk_sel_rows)
    save_csv(fk_sel_df, "common9_fk_selective_curve.csv")

    # Alpha sensitivity & IMU noise stress test
    ba_idx = [idx for idx in range(len(UID)) if GRP[idx] == "affected" and TSK[idx] == "BA"]
    alpha_rows = []
    for alpha in [0.75, 0.785, 0.80, 0.85, 0.90, 1.00]:
        tr = []
        for idx in ba_idx:
            L = int(LEN[idx]); c9 = C9[idx, :L].astype(float)
            y = D2[idx, :L, 1].astype(float); pt = PL[idx, :L]
            rk = c9[:, 0:3] + alpha * c9[:, 3:6]
            vk = np.linalg.norm(np.gradient(rk, 1.0 / HZ, axis=0), axis=1)
            ts = select_span(pt, 0); ks = select_span(make_phase_labels(rk), 0)
            tr.append(dict(subject=str(SUB[idx]), trial_id=str(UID[idx]), rep=int(REP[idx]),
                           s_y=sparc(y[ts[0] : ts[1]]), s_ko=sparc(vk[ts[0] : ts[1]]),
                           s_ka=sparc(vk[ks[0] : ks[1]])))
        df_a = pd.DataFrame(tr)
        pr = []
        for subj, sg in df_a.groupby("subject"):
            for i, j in combinations(sg.sort_values("rep").itertuples(), 2):
                st40 = ops40.loc[("Outward", i.trial_id, j.trial_id), "status"]
                d = j.s_y - i.s_y
                pr.append(dict(subject=subj, st40=st40, a_ko=agree(d, j.s_ko - i.s_ko), a_ka=agree(d, j.s_ka - i.s_ka)))
        pf = pd.DataFrame(pr); st = pf[pf.st40 == "stable"]
        alpha_rows.append(dict(
            alpha=alpha,
            all_opt=float(pf.groupby("subject").a_ko.mean().mean()),
            all_auto=float(pf.groupby("subject").a_ka.mean().mean()),
            st40_opt=float(st.groupby("subject").a_ko.mean().mean()),
            st40_auto=float(st.groupby("subject").a_ka.mean().mean()),
        ))
    save_csv(pd.DataFrame(alpha_rows), "common9_fk_alpha_sensitivity.csv")

    def rot_matrix(axis, angle_rad):
        axis = axis / np.linalg.norm(axis)
        K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
        return np.eye(3) + np.sin(angle_rad) * K + (1 - np.cos(angle_rad)) * np.einsum("ij,jk->ik", K, K)

    def perturb(u, sigma_deg, rng, filt_hz):
        if sigma_deg > 0:
            noise = rng.normal(0, np.deg2rad(sigma_deg), size=u.shape)
            u_p = u + np.cross(noise, u)
            u_p = u_p / np.maximum(np.linalg.norm(u_p, axis=1, keepdims=True), 1e-8)
        else:
            u_p = u.copy()
        if filt_hz is not None and len(u_p) > 15:
            sos = butter(4, filt_hz, fs=HZ, output="sos")
            u_p = sosfiltfilt(sos, u_p, axis=0)
            u_p = u_p / np.maximum(np.linalg.norm(u_p, axis=1, keepdims=True), 1e-8)
        return u_p

    stress_rows = []
    for label, dyn_deg, static_deg, filt_hz in [
        ("Clean optical-derived common9", 0.0, 0.0, None),
        ("Static 10 deg mounting bias only", 0.0, 10.0, None),
        ("1 deg dyn noise (unfiltered)", 1.0, 0.0, None),
        ("1 deg dyn noise + 6 Hz lowpass", 1.0, 0.0, 6.0),
        ("2 deg dyn noise + 6 Hz lowpass", 2.0, 0.0, 6.0),
        ("3 deg dyn noise + 6 Hz lowpass", 3.0, 0.0, 6.0),
        ("2 deg dyn + 10 deg static + 6 Hz LP", 2.0, 10.0, 6.0),
    ]:
        a_all, a_st = [], []
        for seed in range(3201, 3206):
            rng = np.random.default_rng(seed)
            rots = {
                s: (rot_matrix(rng.normal(size=3), np.deg2rad(static_deg)),
                    rot_matrix(rng.normal(size=3), np.deg2rad(static_deg)))
                if static_deg > 0 else (np.eye(3), np.eye(3))
                for s in sorted(set(SUB[ba_idx]))
            }
            tr = []
            for idx in ba_idx:
                L = int(LEN[idx]); c9 = C9[idx, :L].astype(float)
                y = D2[idx, :L, 1].astype(float); pt = PL[idx, :L]; ts = select_span(pt, 0)
                Ra, Rf = rots[SUB[idx]]
                ua = perturb(np.einsum("ti,ji->tj", c9[:, 0:3], Ra), dyn_deg, rng, filt_hz)
                fa = perturb(np.einsum("ti,ji->tj", c9[:, 3:6], Rf), dyn_deg, rng, filt_hz)
                rk = ua + WINTER_ALPHA * fa
                vk = np.linalg.norm(np.gradient(rk, 1.0 / HZ, axis=0), axis=1)
                ks = select_span(make_phase_labels(rk), 0)
                tr.append(dict(subject=str(SUB[idx]), trial_id=str(UID[idx]), rep=int(REP[idx]),
                               s_y=sparc(y[ts[0] : ts[1]]), s_ka=sparc(vk[ks[0] : ks[1]]) if ks else np.nan))
            tdf_n = pd.DataFrame(tr)
            pr = []
            for subj, sg in tdf_n.groupby("subject"):
                for i, j in combinations(sg.sort_values("rep").itertuples(), 2):
                    st40 = ops40.loc[("Outward", i.trial_id, j.trial_id), "status"]
                    pr.append(dict(subject=subj, st40=st40, a=agree(j.s_y - i.s_y, j.s_ka - i.s_ka)))
            pf = pd.DataFrame(pr)
            a_all.append(pf.groupby("subject").a.mean().mean())
            a_st.append(pf[pf.st40 == "stable"].groupby("subject").a.mean().mean())
        stress_rows.append(dict(
            condition=label, dyn_noise_deg=dyn_deg, static_bias_deg=static_deg, lowpass_hz=filt_hz or 0.0,
            ba_outward_all=float(np.mean(a_all)), ba_outward_stable40=float(np.mean(a_st)),
        ))
    stress_df = pd.DataFrame(stress_rows)
    save_csv(stress_df, "common9_fk_imu_noise_stress_test.csv")
    return decomp_df, spec_df, fk_task_df, fk_sel_df, trunk_df, stress_df, tdf


# ---------------------------------------------------------------------------
# 5. Publication-grade diagnostic figures
# ---------------------------------------------------------------------------
def make_figures(feas_df, pt_val_df, decomp_df, fk_sel_df, trunk_df, stress_df, neural_tdf):
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"], "font.size": 9,
        "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "legend.frameon": False,
    })

    # --- Figure 1: Accuracy-Coverage Curves & Per-Patient Simpson's Paradox ---
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.2), layout="constrained")
    colors = {"v3.2 B": "#765799", "v3.2 A": "#C17C36", "Student_Direct": "#287A9B", "common9 FK": "#2E7D5B"}

    # Panel a: Internal validation (5 pts, fit-quantile thresholds)
    ax = axes[0]
    ax.fill_between([80, 104], 80, 102, color="#E2F4EA", alpha=0.85, zorder=0)
    ax.axhline(80, color="#2E7D5B", linestyle="--", linewidth=0.9, alpha=0.7)
    ax.axvline(80, color="#2E7D5B", linestyle="--", linewidth=0.9, alpha=0.7)
    ax.axhline(50, color="#888888", linestyle=":", linewidth=0.8)
    for m, mk in [("v3.2 B", "o"), ("v3.2 A", "s"), ("Student_Direct", "^")]:
        g = feas_df[(feas_df.method == m) & (feas_df.subset == "all") &
                    (feas_df.threshold_type == "fit_quantile") & (feas_df.split == "validation")]
        ax.plot(100 * g.cov_macro, 100 * g.acc_macro, marker=mk, markersize=4.5, linewidth=1.6,
                color=colors[m], label=f"{m} (val, n=5)")
    ax.plot(100 * fk_sel_df.val_cov, 100 * fk_sel_df.val_acc, marker="D", markersize=4.5, linewidth=1.6,
            linestyle="-.", color=colors["common9 FK"], label="common9 FK (zero-train, n=5)")
    ax.text(81.5, 92, "80%/80%\ntarget", fontsize=8, color="#1B5E3C", fontweight="bold")
    ax.set_title("a  Internal validation (5 pts, fit-only thresholds)", loc="left", fontsize=9.5)
    ax.set_xlabel("Patient-macro coverage (%)")
    ax.set_ylabel("Patient-macro selective accuracy (%)")
    ax.set_xlim(15, 104); ax.set_ylim(18, 102); ax.grid(alpha=0.25)
    ax.legend(fontsize=7.3, loc="lower left", framealpha=0.85)

    # Panel b: Outer-test secondary cross-check (10 pts, fit-only thresholds)
    ax = axes[1]
    ax.fill_between([80, 104], 80, 102, color="#E2F4EA", alpha=0.85, zorder=0)
    ax.axhline(80, color="#2E7D5B", linestyle="--", linewidth=0.9, alpha=0.7)
    ax.axvline(80, color="#2E7D5B", linestyle="--", linewidth=0.9, alpha=0.7)
    ax.axhline(50, color="#888888", linestyle=":", linewidth=0.8)
    for m, mk in [("v3.2 B", "o"), ("v3.2 A", "s"), ("Student_Direct", "^")]:
        g = feas_df[(feas_df.method == m) & (feas_df.subset == "all") &
                    (feas_df.threshold_type == "fit_quantile") & (feas_df.split == "outer_test_secondary")]
        ax.plot(100 * g.cov_macro, 100 * g.acc_macro, marker=mk, markersize=4.5, linewidth=1.6,
                color=colors[m], label=f"{m} (test, n=10)")
    ax.plot(100 * fk_sel_df.test_cov, 100 * fk_sel_df.test_acc, marker="D", markersize=4.5, linewidth=1.6,
            linestyle="-.", color=colors["common9 FK"], label="common9 FK (zero-train, n=10)")
    ax.set_title("b  Outer held-out check (10 pts, fit-only thresholds)", loc="left", fontsize=9.5)
    ax.set_xlabel("Patient-macro coverage (%)")
    ax.set_ylabel("Patient-macro selective accuracy (%)")
    ax.set_xlim(10, 104); ax.set_ylim(18, 102); ax.grid(alpha=0.25)
    ax.legend(fontsize=7.3, loc="lower left", framealpha=0.85)

    # Panel c: Per-patient Simpson's paradox in Frozen B internal validation
    ax = axes[2]
    bv = pt_val_df[pt_val_df.method == "v3.2 B"].sort_values("abs_delta_median")
    label_pos = {
        "ST04": (0.10, 84.0, "left"),
        "ST05": (0.01, 63.5, "left"),
        "ST02": (0.47, 74.0, "left"),
        "ST08": (0.38, 54.0, "left"),
        "ST01": (0.35, 34.0, "left"),
    }
    for r in bv.itertuples():
        c = "#D64541" if r.auto_acc <= 0.5 else "#765799"
        ax.scatter(r.abs_delta_median, 100 * r.auto_acc, s=75, color=c, zorder=3)
        ax.plot([r.abs_delta_min, r.abs_delta_max], [100 * r.auto_acc, 100 * r.auto_acc],
                color=c, linewidth=1.8, alpha=0.6)
        lx, ly, ha = label_pos[r.subject]
        ax.text(lx, ly, f"{r.subject} (AUC {r.within_auroc:.2f})", fontsize=7.8, ha=ha, color="#222222")
    ax.axvline(0.127, color="#444444", linestyle="--", linewidth=0.9)
    ax.text(0.115, 22, "Fit Q40\n(ST05→0)", fontsize=7.3, color="#444444", ha="right")
    ax.axvline(0.259, color="#444444", linestyle=":", linewidth=0.9)
    ax.text(0.275, 22, "Fit Q60\n(ST04&05→0)", fontsize=7.3, color="#444444", ha="left")
    ax.set_title("c  Frozen B val Simpson's paradox (min-med-max |Δ|)", loc="left", fontsize=9.5)
    ax.set_xlabel("Predicted auto |ΔSPARC| range per patient")
    ax.set_ylabel("Full-set patient accuracy (%)")
    ax.set_xlim(-0.02, 1.08); ax.set_ylim(18, 102); ax.grid(alpha=0.25)

    for ext in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"step06_feasibility_accuracy_coverage.{ext}", dpi=300)
    plt.close(fig)

    # --- Figure 2: Bottleneck Discrimination Panel ---
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3), layout="constrained")

    # Panel a: Model / Physics hierarchy on BA Outward ALL vs STABLE40 (auto vs opt window)
    ax = axes[0]
    labels = ["v3.2 B", "v3.2 A", "Direct", "Teacher\n(opt15)", "common9 FK\n(zero-train)"]
    ba_all = decomp_df[(decomp_df.task == "BA") & (decomp_df.phase == "Outward") & (decomp_df.subset == "all")].set_index("method")
    ba_st = decomp_df[(decomp_df.task == "BA") & (decomp_df.phase == "Outward") & (decomp_df.subset == "stable40")].set_index("method")
    # Also grab FK numbers from CSV
    fk_t = pd.read_csv(OUT_DIR / "common9_fk_all_tasks_summary.csv").query('task=="BA" and phase=="Outward"').iloc[0]

    opt_all = [100 * ba_all.loc[m, "pred_speed_opt_win"] for m in ["v3.2 B", "v3.2 A", "Student_Direct", "Teacher"]] + [100 * fk_t.all_fk_opt]
    auto_all = [100 * ba_all.loc[m, "pred_speed_pred_win"] for m in ["v3.2 B", "v3.2 A", "Student_Direct", "Teacher"]] + [100 * fk_t.all_fk_auto]
    auto_st = [100 * ba_st.loc[m, "pred_speed_pred_win"] for m in ["v3.2 B", "v3.2 A", "Student_Direct", "Teacher"]] + [100 * fk_t.st40_fk_auto]

    x = np.arange(len(labels)); w = 0.25
    ax.bar(x - w, opt_all, width=w, color="#8DA0CB", label="ALL 100 (optical win)")
    ax.bar(x, auto_all, width=w, color="#765799", label="ALL 100 (auto win)")
    ax.bar(x + w, auto_st, width=w, color="#2E7D5B", label="STABLE40 (auto win)")
    ax.axhline(80, color="#2E7D5B", linestyle="--", linewidth=0.9)
    ax.axhline(50, color="#888888", linestyle=":", linewidth=0.8)
    ax.set_xticks(x, labels, fontsize=8)
    ax.set_ylabel("Patient-macro concordance (%)")
    ax.set_ylim(35, 102); ax.grid(axis="y", alpha=0.25)
    ax.set_title("a  BA Outward: Neural bottleneck vs common9 FK", loc="left", fontsize=9.5)
    ax.legend(fontsize=7.3, loc="upper left")

    # Panel b: Outward endpoint truncation error vs SPARC boundary shift
    ax = axes[1]
    ba_tr = neural_tdf[(neural_tdf.task == "BA") & (neural_tdf.phase == "Outward")]
    for m, col in [("v3.2 B", "#765799"), ("v3.2 A", "#C17C36"), ("Student_Direct", "#287A9B")]:
        g = ba_tr[ba_tr.method == m]
        r_val = np.corrcoef(g.end_err_ms, g.sparc_auto_minus_fixed)[0, 1]
        ax.scatter(g.end_err_ms, g.sparc_auto_minus_fixed, s=22, alpha=0.65, color=col,
                   label=f"{m} (r={r_val:.2f})")
    ax.axhline(0, color="#888888", linestyle=":", linewidth=0.8)
    ax.axvline(0, color="#888888", linestyle=":", linewidth=0.8)
    ax.set_title("b  Early Outward cutoff shifts SPARC negative", loc="left", fontsize=9.5)
    ax.set_xlabel("Predicted − optical Outward end (ms)")
    ax.set_ylabel("SPARC(auto win) − SPARC(opt win)")
    ax.grid(alpha=0.25); ax.legend(fontsize=7.5, loc="upper left")

    # Panel c: IMU noise stress test on common9 FK (caution for real hardware)
    ax = axes[2]
    y_pos = np.arange(len(stress_df))
    ax.barh(y_pos - 0.18, 100 * stress_df.ba_outward_all, height=0.35, color="#5B8FB9", label="ALL 100")
    ax.barh(y_pos + 0.18, 100 * stress_df.ba_outward_stable40, height=0.35, color="#2E7D5B", label="STABLE40")
    ax.axvline(80, color="#2E7D5B", linestyle="--", linewidth=0.9)
    ax.axvline(55, color="#765799", linestyle=":", linewidth=1.0, label="Frozen B (55% ALL)")
    ax.set_yticks(y_pos, stress_df.condition, fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xlabel("Patient-macro concordance (%)")
    ax.set_xlim(40, 102); ax.grid(axis="x", alpha=0.25)
    ax.set_title("c  common9 FK stress test (hardware caution)", loc="left", fontsize=9.5)
    ax.legend(fontsize=7.2, loc="lower right")

    for ext in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"step06_bottleneck_discrimination.{ext}", dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "emg_dataset")
    parser.add_argument("--temporary-pack", type=Path, default=Path(tempfile.gettempdir()) / "myokin_v3_2_pack_readonly.npz")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    audit_df = audit_existing_tables()
    ns, direct_A_pairs = replay_direct_and_A(args.data, args.temporary_pack)
    feas_df, mono_df, pt_val_df = run_feasibility(direct_A_pairs)
    decomp_df, spec_df, fk_task_df, fk_sel_df, trunk_df, stress_df, neural_tdf = run_bottleneck_diagnostics(ns)
    make_figures(feas_df, pt_val_df, decomp_df, fk_sel_df, trunk_df, stress_df, neural_tdf)

    manifest = dict(
        script=str(Path(__file__).relative_to(ROOT)),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        winter_forearm_upperarm_ratio=WINTER_ALPHA,
        bootstrap_resamples=4000,
        bootstrap_seed=3201,
        new_training=False,
        outputs=sorted(p.name for p in OUT_DIR.iterdir() if p.is_file()),
    )
    (OUT_DIR / "step06_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print("Saved Step 06 outputs to", OUT_DIR)
    print("\n--- Monotonicity summary ---")
    print(mono_df.round(3).to_string(index=False))
    print("\n--- Frozen B internal val (ALL, fit quantiles) ---")
    b_val = feas_df[(feas_df.method == "v3.2 B") & (feas_df.subset == "all") &
                    (feas_df.threshold_type == "fit_quantile") & (feas_df.split == "validation")]
    print(b_val[["rule", "tau_mean", "cov_macro", "acc_macro", "raw_correct", "raw_judged",
                 "covered_patients", "zero_output_patients"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
