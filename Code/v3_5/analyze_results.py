"""Independently audit saved v3.5 results and compute participant-paired effects & SPARC diagnostics.

Read-only verification & statistical analysis; no model training and no remote pickle/checkpoint unpickling.
"""

import argparse
import ast
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "myokin_mpl_cache"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
ROOT_DIR = HERE.parents[1]
sys.path.insert(0, str(HERE))

from experiment_io import audit_file_hash, audit_hash, audit_validate_comparison, audit_write_csv, audit_write_json
from sparc_eval import evaluate_variant_sparc_ranking, sparc_score, _phase_span, _optical_bounds, _agree

ARMS = ("B_ref", "FK_prior")
DENSE_METRICS = ("td_curve_mae_m", "td_curve_r", "wspeed_curve_mae_m_s", "wspeed_curve_r", "phase_acc", "phase_macro_f1")
PHYS_METRICS = ("head_error", "curve_error", "consistency_error", "signed_curve_error", "reference_discretization_error")


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def phase_f1(truth, pred):
    matrix = np.bincount(3 * truth + pred, minlength=9).reshape(3, 3)
    denom = matrix.sum(0) + matrix.sum(1)
    return float(np.divide(2 * matrix.diagonal(), denom, out=np.zeros(3, dtype=float), where=denom > 0).mean())


def corr(x, y):
    return float(np.corrcoef(x, y)[0, 1]) if min(np.std(x), np.std(y)) > 1e-6 else float("nan")


def subset_df(df, task, group):
    res = df if task == "ALL_TASKS" else df[df.task == task]
    return res if group == "all" else res[res.group == group]


def paired_stats(a, b, higher_is_better=False, n_boot=20000, seed=3201):
    a, b = a.sort_index(), b.sort_index()
    assert a.index.equals(b.index) and len(a) > 0
    delta = (b - a).to_numpy(dtype=float)
    rng = np.random.default_rng(seed)
    draws = rng.choice(delta, size=(n_boot, len(delta)), replace=True).mean(axis=1)
    lo, hi = np.quantile(draws, [0.025, 0.975])
    if higher_is_better:
        imp = int((delta > 0).sum())
        wors = int((delta < 0).sum())
    else:
        imp = int((delta < 0).sum())
        wors = int((delta > 0).sum())
    tied = int((delta == 0).sum())
    return dict(
        n_subjects=len(a),
        reference=float(a.mean()),
        modified=float(b.mean()),
        delta=float(delta.mean()),
        conditional_ci_low=float(lo),
        conditional_ci_high=float(hi),
        improved_subjects=imp,
        tied_subjects=tied,
        worsened_subjects=wors,
        median_delta=float(np.median(delta)),
        min_delta=float(delta.min()),
        max_delta=float(delta.max()),
    )


def load_arm_npz_trials(arm_dir, model_name="Student_KD"):
    trials = {}
    for fold in range(1, 6):
        z = np.load(arm_dir / "frame_predictions" / f"fold_{fold:02d}_{model_name}.npz", allow_pickle=False)
        offs = z["offsets"]
        for i in range(len(z["lengths"])):
            a, b = int(offs[i]), int(offs[i + 1])
            tid = str(z["trial_id"][i])
            trials[tid] = dict(
                trial_id=tid,
                subject=str(z["subject"][i]),
                task=str(z["task"][i]),
                group=str(z["group"][i]),
                side=str(z["side"][i]),
                fold=int(fold),
                length=int(z["lengths"][i]),
                hz=float(z["sample_rate_hz"]),
                pred_dense=z["pred_dense"][a:b].astype(float),
                truth_dense=z["truth_dense"][a:b].astype(float),
                phase_prob=z["phase_prob"][a:b].astype(float),
                phase_pred=z["phase_pred"][a:b].astype(int),
                phase_truth=z["phase_truth"][a:b].astype(int),
            )
    return trials


def compute_cohort_ba_sparc(trials_map, group, phase_idx=0, boundary="predicted"):
    """Compute trial SPARC & pairwise ranking for any cohort (affected / healthy / nonaffected)."""
    rows = []
    for tid, tr in sorted(trials_map.items()):
        if tr["task"] != "BA" or tr["group"] != group:
            continue
        hz = tr["hz"]
        os_, oe = _phase_span(tr["phase_truth"], phase_idx)
        ps, pe = _phase_span(tr["phase_pred"], phase_idx) if boundary == "predicted" else (os_, oe)
        s_opt = sparc_score(tr["truth_dense"][os_:oe, 1], hz) if os_ is not None else float("nan")
        s_prd = sparc_score(tr["pred_dense"][ps:pe, 1], hz) if ps is not None else float("nan")
        end_err_ms = abs(pe - oe) * (1000.0 / hz) if (pe is not None and oe is not None) else float("nan")
        p10_bias = (
            float(np.percentile(tr["pred_dense"][ps:pe, 1], 10) - np.percentile(tr["truth_dense"][os_:oe, 1], 10))
            if (ps is not None and os_ is not None)
            else float("nan")
        )
        rows.append(dict(
            trial_id=tid, subject=tr["subject"],
            sparc_opt=s_opt, sparc_pred=s_prd,
            abs_err=abs(s_prd - s_opt), bias=s_prd - s_opt,
            end_err_ms=end_err_ms, p10_bias=p10_bias,
        ))
    tdf = pd.DataFrame(rows)
    pair_rows = []
    for subj, g in tdf.groupby("subject"):
        g = g.sort_values("trial_id").reset_index(drop=True)
        for i in range(len(g)):
            for j in range(i + 1, len(g)):
                a, b = g.iloc[i], g.iloc[j]
                do = b.sparc_opt - a.sparc_opt
                dp = b.sparc_pred - a.sparc_pred
                if np.isfinite(do) and do != 0 and np.isfinite(dp):
                    pair_rows.append(dict(
                        subject=subj, trial_a=a.trial_id, trial_b=b.trial_id,
                        delta_opt=do, delta_pred=dp, correct=_agree(do, dp),
                    ))
    pdf = pd.DataFrame(pair_rows)
    per_subj = pdf.groupby("subject")["correct"].mean().sort_index()
    rng = np.random.default_rng(3201)
    vals = per_subj.to_numpy(dtype=float)
    boots = rng.choice(vals, size=(20000, len(vals)), replace=True).mean(axis=1)
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return dict(
        group=group,
        n_subjects=int(tdf.subject.nunique()),
        n_trials=len(tdf),
        n_pairs=len(pdf),
        raw_correct=float(pdf.correct.sum()),
        agreement=float(per_subj.mean()),
        ci_low=float(lo),
        ci_high=float(hi),
        sparc_mae=float(tdf.groupby("subject")["abs_err"].mean().mean()),
        sparc_bias=float(tdf.groupby("subject")["bias"].mean().mean()),
        end_mae_ms=float(tdf.groupby("subject")["end_err_ms"].mean().mean()),
        p10_bias_m_s=float(tdf.groupby("subject")["p10_bias"].mean().mean()),
    ), per_subj


def compute_p0_curve_path_baseline(v35_root):
    """Evaluate zero-training P0 (fixed alpha=0.785, nominal L_ua=0.316 m) curve-integrated path MAE on all 438 trials."""
    pack_candidates = [
        Path("/tmp/myokin_v3_2_pack_readonly.npz"),
        Path("/tmp/v35_chk/cache/multitask_v3_1_ae640512c4d480f3dc25ca93762e8a09f27a4cad1db318bb29979d436de2129c.npz"),
    ]
    pack_path = next((p for p in pack_candidates if p.exists()), None)
    if pack_path is None:
        return None
    pack = np.load(pack_path, allow_pickle=True)
    c9 = pack["common9"]
    lengths = pack["lengths"]
    uids = [str(u) for u in pack["uids"]]
    uid2i = {u: i for i, u in enumerate(uids)}
    dt = 1.0 / 50.0
    phys_b = pd.read_csv(v35_root / "B_ref/physical_readout_predictions.csv")
    phys_b = phys_b[(phys_b.model == "Student_KD") & (phys_b.target == "wrist_path_m")].copy()
    errs = []
    for _, r in phys_b.iterrows():
        idx = uid2i[r["trial_id"]]
        L = int(lengths[idx])
        x = c9[idx, :L].astype(np.float64)
        ua = x[:, 0:3] / np.maximum(np.linalg.norm(x[:, 0:3], axis=1, keepdims=True), 1e-8)
        fa = x[:, 3:6] / np.maximum(np.linalg.norm(x[:, 3:6], axis=1, keepdims=True), 1e-8)
        rel = 0.316 * (ua + 0.785 * fa)
        spd = np.linalg.norm(np.gradient(rel, dt, axis=0), axis=1)
        path_p0 = float(np.sum((spd[:-1] + spd[1:]) * 0.5 * dt))
        errs.append(dict(
            trial_id=r["trial_id"], subject=r["subject"], task=r["task"], group=r["group"],
            truth=r["truth"], p0_curve_pred=path_p0, p0_curve_error=abs(path_p0 - r["truth"]),
            p0_signed_error=path_p0 - r["truth"],
        ))
    edf = pd.DataFrame(errs)
    return edf


def make_figures(out_dir, paired_df, sparc_comp, subj_wp_df, fold_fv_df, per_pt_ba_df, p0_path_mae_cm):
    plt.rcParams.update({
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    })
    C_DIR = "#5B8DB8"
    C_A = "#CC8844"
    C_B = "#7E61A8"
    C_V35 = "#1B9E77"
    C_P0 = "#4D4D4D"

    # === Figure 1: 4-panel Executive Summary ===
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.6), dpi=220)

    # Panel A: Curve-integrated wrist path MAE across model versions (v3.2 A, B, v3.3, v3.4, P0, v3.5)
    ax = axes[0, 0]
    labels_a = ["v3.2 A\n(base)", "v3.2 B\n(B_ref)", "v3.3\n(B_low)", "v3.4\n(EMG gain)", "P0 FK\n(0-train)", "v3.5\n(FK_prior)"]
    vals_a = [22.57, 19.19, 21.88, 22.54, p0_path_mae_cm if p0_path_mae_cm is not None else np.nan, 8.27]
    colors_a = [C_A, C_B, "#999999", "#D55E00", C_P0, C_V35]
    xs = np.arange(len(labels_a))
    bars = ax.bar(xs, vals_a, color=colors_a, width=0.60, edgecolor="white", linewidth=0.8)
    for b, v in zip(bars, vals_a):
        if np.isfinite(v):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.5, f"{v:.2f}", ha="center", va="bottom",
                    fontsize=9, fontweight="bold" if v < 10 else "normal")
    ax.axhline(9.27, color=C_B, linestyle=":", linewidth=1.3, label="v3.2 B scalar-head path (9.27 cm)")
    ax.set_xticks(xs)
    ax.set_xticklabels(labels_a, fontsize=8.5)
    ax.set_ylabel("Subject-macro MAE (cm, lower = better)", fontsize=9.5)
    ax.set_ylim(0, 27.5)
    ax.set_title("A. Curve-Integrated Wrist Path MAE (ALL_TASKS, n=20)", fontweight="bold", fontsize=10.5)
    ax.legend(fontsize=8, loc="upper right", frameon=True, framealpha=0.9)

    # Panel B: BA Outward Affected SPARC Ranking (All 100 & Stable-40 61, predicted boundary)
    ax = axes[0, 1]
    methods_b = ["Direct", "v3.2 A", "v3.2 B\n(B_ref)", "P0 FK\n(0-train)", "v3.5\n(FK_prior)"]
    all_acc = [58.0, 60.0, 55.0, 84.0, 83.0]
    all_lo = [47.0, 47.0, 43.0, 77.0, 76.0]
    all_hi = [69.0, 74.0, 66.0, 90.0, 89.0]
    st_acc = [63.3, 62.5, 58.0, 93.2, 93.2]
    st_lo = [41.7, 39.0, 35.2, 86.7, 85.7]
    st_hi = [82.1, 84.1, 78.3, 98.6, 100.0]
    x = np.arange(len(methods_b))
    w = 0.36
    b1 = ax.bar(x - w / 2, all_acc, width=w, color="#4C78A8", alpha=0.90, label="All 100 pairs")
    b2 = ax.bar(x + w / 2, st_acc, width=w, color=C_V35, alpha=0.90, label="±40 ms stable 61 pairs")
    ax.errorbar(x - w / 2, all_acc, yerr=[np.array(all_acc) - np.array(all_lo), np.array(all_hi) - np.array(all_acc)],
                fmt="none", ecolor="#222222", elinewidth=1.1, capsize=3)
    ax.errorbar(x + w / 2, st_acc, yerr=[np.array(st_acc) - np.array(st_lo), np.array(st_hi) - np.array(st_acc)],
                fmt="none", ecolor="#222222", elinewidth=1.1, capsize=3)
    for xi, v1, h1, v2, h2 in zip(x, all_acc, all_hi, st_acc, st_hi):
        ax.text(xi - w / 2, h1 + 1.5, f"{v1:.1f}%", ha="center", va="bottom",
                fontsize=7.6, color="#1F4E78", fontweight="bold")
        ax.text(xi + w / 2, h2 + 1.5, f"{v2:.1f}%", ha="center", va="bottom",
                fontsize=7.6, color="#0F6E52", fontweight="bold")
    ax.axhline(80.0, color="#C53030", linestyle="--", linewidth=1.2, label="Proposed 80% target")
    ax.axhline(50.0, color="#888888", linestyle=":", linewidth=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(methods_b, fontsize=8.5)
    ax.set_ylabel("Subject-macro concordance (%)", fontsize=9.5)
    ax.set_ylim(20, 113)
    ax.set_title("B. BA Affected Outward Smoothness Ranking (Auto Window)", fontweight="bold", fontsize=10.5)
    ax.legend(fontsize=8, loc="lower right", frameon=True, framealpha=0.92)

    # Panel C: All 9 Task x Phase Affected SPARC Concordance (All pairs, predicted boundary): B_ref vs FK_prior
    ax = axes[1, 0]
    order_tp = [
        ("BA", "Outward"), ("BA", "Apex"), ("BA", "Return"),
        ("HM", "Outward"), ("HM", "Apex"), ("HM", "Return"),
        ("HH", "Outward"), ("HH", "Apex"), ("HH", "Return"),
    ]
    sub_all = sparc_comp[(sparc_comp.subset == "all") & (sparc_comp.boundary == "predicted")]
    b_vals, fk_vals, tlabels = [], [], []
    for t, p in order_tp:
        tlabels.append(f"{t}\n{p[:3]}")
        b_vals.append(100.0 * float(sub_all[(sub_all.task == t) & (sub_all.phase == p) & (sub_all.variant == "B_ref")]["agreement"].iloc[0]))
        fk_vals.append(100.0 * float(sub_all[(sub_all.task == t) & (sub_all.phase == p) & (sub_all.variant == "FK_prior")]["agreement"].iloc[0]))
    x9 = np.arange(len(order_tp))
    ax.bar(x9 - 0.19, b_vals, width=0.36, color=C_B, alpha=0.85, label="v3.2 B (B_ref)")
    ax.bar(x9 + 0.19, fk_vals, width=0.36, color=C_V35, alpha=0.92, label="v3.5 (FK_prior)")
    for xi, vb, vf in zip(x9, b_vals, fk_vals):
        ax.text(xi + 0.19, vf + 1.4, f"{vf:.0f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#0F6E52")
    ax.axhline(50.0, color="#888888", linestyle=":", linewidth=1.0)
    ax.axhline(80.0, color="#C53030", linestyle="--", linewidth=1.0, alpha=0.7)
    ax.set_xticks(x9)
    ax.set_xticklabels(tlabels, fontsize=8.2)
    ax.set_ylabel("All-pairs concordance (%)", fontsize=9.5)
    ax.set_ylim(25, 108)
    ax.set_title("C. Affected SPARC Concordance Across All 9 Task × Phase Cells", fontweight="bold", fontsize=10.5)
    ax.legend(fontsize=8.2, loc="upper left", frameon=True, framealpha=0.9)

    # Panel D: Safeguards & Dense Metrics (Normalized % Change FK_prior vs B_ref)
    ax = axes[1, 1]
    metric_specs = [
        ("Curve wrist path MAE", "physical", "ALL_TASKS", "all", "wrist_path_m", "curve_error", False),
        ("Curve/scalar gap", "physical", "ALL_TASKS", "all", "wrist_path_m", "consistency_error", False),
        ("Wrist speed MAE", "dense", "ALL_TASKS", "all", "wspeed_curve_mae_m_s", "", False),
        ("Phase error (1-F1)", "phase_err", "ALL_TASKS", "all", "phase_macro_f1", "", False),
        ("Scalar wrist path MAE", "scalar", "ALL_TASKS", "all", "wrist_path_m", "", False),
        ("Scalar peak TD MAE", "scalar", "ALL_TASKS", "all", "sternum_displacement_m", "", False),
        ("Scalar comp ratio MAE", "scalar", "ALL_TASKS", "all", "trunk_comp_ratio", "", False),
    ]
    names_d, pct_d, raw_lbls = [], [], []
    for name, kind, tk, grp, tgt, met, _ in metric_specs:
        if kind == "phase_err":
            row = paired_df[(paired_df.family == "dense") & (paired_df.task == tk) & (paired_df.metric == tgt)].iloc[0]
            ref_e, mod_e = 1.0 - row["reference"], 1.0 - row["modified"]
            pct = 100.0 * (mod_e - ref_e) / ref_e
            raw_lbls.append(f"F1 {row['reference']:.3f}→{row['modified']:.3f}")
        elif kind == "physical":
            row = paired_df[(paired_df.family == "physical") & (paired_df.task == tk) & (paired_df.group == grp) & (paired_df.target == tgt) & (paired_df.metric == met)].iloc[0]
            pct = 100.0 * row["delta"] / row["reference"]
            raw_lbls.append(f"{100*row['reference']:.1f}→{100*row['modified']:.1f} cm")
        elif kind == "dense":
            row = paired_df[(paired_df.family == "dense") & (paired_df.task == tk) & (paired_df.metric == tgt)].iloc[0]
            pct = 100.0 * row["delta"] / row["reference"]
            raw_lbls.append(f"{row['reference']:.3f}→{row['modified']:.3f} m/s")
        else:
            row = paired_df[(paired_df.family == "scalar") & (paired_df.task == tk) & (paired_df.group == grp) & (paired_df.target == tgt)].iloc[0]
            pct = 100.0 * row["delta"] / row["reference"]
            if tgt == "trunk_comp_ratio":
                raw_lbls.append(f"{row['reference']:.4f}→{row['modified']:.4f}")
            else:
                raw_lbls.append(f"{100*row['reference']:.2f}→{100*row['modified']:.2f} cm")
        names_d.append(name)
        pct_d.append(pct)
    y_pos = np.arange(len(names_d))[::-1]
    bar_cols = [C_V35 if p < 0 else "#D55E00" for p in pct_d]
    ax.barh(y_pos, pct_d, color=bar_cols, height=0.60, alpha=0.90)
    ax.axvline(0.0, color="#222222", linewidth=1.0)
    for y, p, rl in zip(y_pos, pct_d, raw_lbls):
        if p < -25:
            ax.text(p + 1.8, y, f"{p:+.1f}% ({rl})", va="center", ha="left", fontsize=7.8, color="white", fontweight="bold")
        elif p < 0:
            ax.text(1.5, y, f"{p:+.1f}% ({rl})", va="center", ha="left", fontsize=7.8, color="#0F6E52")
        else:
            ax.text(p + 1.5, y, f"{p:+.1f}% ({rl})", va="center", ha="left", fontsize=7.8, color="#A84300")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(names_d, fontsize=8.5)
    ax.set_xlim(-95, 62)
    ax.set_xlabel("Relative error change vs B_ref (%, negative = better)", fontsize=9.2)
    ax.set_title("D. Physical Gains & Scalar Safeguards (ALL_TASKS, n=20)", fontweight="bold", fontsize=10.5)

    fig.suptitle("MyoKin-UL v3.5 (FK_prior) vs v3.2 B (B_ref): 5-Fold Held-Out Verification Summary", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_dir / "v3_5_summary_comparison.png", dpi=240)
    fig.savefig(out_dir / "v3_5_summary_comparison.pdf")
    plt.close(fig)

    # === Figure 2: Per-Subject Curve Path Deltas + Generalization Gap + Per-Patient BA SPARC ===
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.4), dpi=220, gridspec_kw={"width_ratios": [1.35, 1.0, 1.15]})

    # Left: 20-subject paired delta (cm)
    ax = axes[0]
    s_df = subj_wp_df.sort_values("delta_cm").reset_index(drop=True)
    yy = np.arange(len(s_df))
    cols = [C_V35 if d < 0 else "#D55E00" for d in s_df["delta_cm"]]
    ax.barh(yy, s_df["delta_cm"], color=cols, height=0.72, alpha=0.90)
    ax.axvline(0.0, color="#222222", linewidth=1.0)
    ax.set_yticks(yy)
    ax.set_yticklabels([f"{r.subject} (F{int(r.fold)})" for _, r in s_df.iterrows()], fontsize=7.8)
    for yi, (_, r) in enumerate(s_df.iterrows()):
        d = r["delta_cm"]
        if d < 0:
            ax.text(d - 0.5, yi, f"{d:+.1f}", va="center", ha="right", fontsize=7.2, color="#111111")
        else:
            ax.text(d + 0.5, yi, f"{d:+.1f}", va="center", ha="left", fontsize=7.2, color="#A84300", fontweight="bold")
    ax.set_xlim(-33, 13)
    ax.set_xlabel("Curve wrist-path MAE delta: FK_prior − B_ref (cm)", fontsize=9)
    ax.set_title("A. Per-Subject Curve Path Delta (18/20 Improved)", fontweight="bold", fontsize=10)

    # Middle: Fit / Val / Outer-Test generalization across 5 folds
    ax = axes[1]
    splits = ["Clean Fit\n(5-fold avg)", "Clean Val\n(5-fold avg)", "Outer Test\n(n=20)"]
    b_split = [
        float(fold_fv_df[(fold_fv_df.role == "fit") & (fold_fv_df.model == "B_ref")]["curve_path_cm"].mean()),
        float(fold_fv_df[(fold_fv_df.role == "validation") & (fold_fv_df.model == "B_ref")]["curve_path_cm"].mean()),
        19.1944,
    ]
    fk_split = [
        float(fold_fv_df[(fold_fv_df.role == "fit") & (fold_fv_df.model == "FK_prior")]["curve_path_cm"].mean()),
        float(fold_fv_df[(fold_fv_df.role == "validation") & (fold_fv_df.model == "FK_prior")]["curve_path_cm"].mean()),
        8.2668,
    ]
    xs3 = np.arange(3)
    ax.bar(xs3 - 0.18, b_split, width=0.34, color=C_B, alpha=0.88, label="v3.2 B (B_ref)")
    ax.bar(xs3 + 0.18, fk_split, width=0.34, color=C_V35, alpha=0.92, label="v3.5 (FK_prior)")
    for xi, vb, vf in zip(xs3, b_split, fk_split):
        ax.text(xi - 0.18, vb + 0.4, f"{vb:.1f}", ha="center", va="bottom", fontsize=8.3)
        ax.text(xi + 0.18, vf + 0.4, f"{vf:.1f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#0F6E52")
    ax.set_xticks(xs3)
    ax.set_xticklabels(splits, fontsize=8.8)
    ax.set_ylim(0, 23.5)
    ax.set_ylabel("Curve wrist-path MAE (cm)", fontsize=9)
    ax.set_title("B. Generalization Gap Collapse", fontweight="bold", fontsize=10)
    ax.legend(fontsize=8.3, loc="upper left", frameon=True)

    # Right: Per-patient BA Outward Affected SPARC Concordance (All 10 pairs per patient)
    ax = axes[2]
    pp = per_pt_ba_df.sort_values("subject").reset_index(drop=True)
    y10 = np.arange(len(pp))
    ax.barh(y10 + 0.19, 100 * pp["B_ref_all"], height=0.35, color=C_B, alpha=0.82, label="v3.2 B (55.0%)")
    ax.barh(y10 - 0.19, 100 * pp["FK_prior_all"], height=0.35, color=C_V35, alpha=0.92, label="v3.5 FK_prior (83.0%)")
    ax.axvline(80.0, color="#C53030", linestyle="--", linewidth=1.1)
    ax.axvline(50.0, color="#888888", linestyle=":", linewidth=0.9)
    ax.set_yticks(y10)
    ax.set_yticklabels([f"{r.subject} (F{int(r.fold)})" for _, r in pp.iterrows()], fontsize=8.2)
    ax.set_xlim(0, 112)
    ax.set_xlabel("BA Outward concordance (% of 10 pairs)", fontsize=9)
    ax.set_title("C. Per-Patient BA Outward (All 100 Pairs)", fontweight="bold", fontsize=10)
    ax.legend(fontsize=8.0, loc="lower right", frameon=True, framealpha=0.92)

    fig.suptitle("MyoKin-UL v3.5 Diagnostics: Subject Heterogeneity, Generalization Gap & Per-Patient Ranking", fontsize=11.8, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_dir / "v3_5_per_subject_diagnostics.png", dpi=240)
    fig.savefig(out_dir / "v3_5_per_subject_diagnostics.pdf")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        default=ROOT_DIR / "model_results/v3_5_BA_HM_HH_emg6_split3201_student3201_r01",
    )
    args = parser.parse_args()
    root = args.source
    out = root / "results"
    out.mkdir(parents=True, exist_ok=True)

    # 1) GitHub source blob verification (333 uploaded files from commit 759ee5d)
    gh_manifest = load_json(out / "github_source_manifest.json")
    gh_checked = 0
    for item in gh_manifest["files"]:
        p = root / item["path"]
        blob = p.read_bytes()
        git_sha = hashlib.sha1(b"blob " + str(len(blob)).encode() + b"\0" + blob).hexdigest()
        assert len(blob) == item["size"] and git_sha == item["sha"], f"Git blob mismatch: {p}"
        gh_checked += 1

    # 2) Published notebook AST check
    pub_nb = HERE / "Colab_Multitask_Distill_v3_5.ipynb"
    pub_nb_sha = audit_file_hash(pub_nb)
    nb_json = load_json(pub_nb)

    # 3) Manifest / protocol / artifact hash-chain verification
    manifests = {arm: load_json(root / arm / "experiment_manifest.json") for arm in ARMS}
    payloads = {arm: manifests[arm]["payload"] for arm in ARMS}
    complete = load_json(root / "TWO_VARIANTS_COMPLETED.json")
    for arm, digest in complete["arms"].items():
        assert audit_file_hash(root / arm / "COMPLETED.json") == digest
    for name, digest in complete["comparison"].items():
        assert audit_file_hash(root / "comparison" / name) == digest

    protocol = load_json(root / "comparison_protocol.json")
    assert audit_hash(protocol["payload"]) == protocol["sha256"]

    artifact_checks = 0
    for arm in ARMS:
        d = root / arm
        m, p = manifests[arm], payloads[arm]
        assert audit_hash(p) == m["sha256"]
        assert p["protocol_sha256"] == protocol["sha256"]
        assert load_json(d / "comparison_protocol.json") == protocol
        done = load_json(d / "COMPLETED.json")
        assert done["experiment_sha256"] == m["sha256"]
        assert done["artifact_manifest_sha256"] == audit_file_hash(d / "artifact_manifest.json")
        for item in load_json(d / "artifact_manifest.json"):
            fp = d / item["file"]
            assert fp.stat().st_size == item["bytes"] and audit_file_hash(fp) == item["sha256"], fp
            artifact_checks += 1
        audit_validate_comparison(payloads["B_ref"]["config"], p["config"])
        for k in ("data_sha256", "cache_sha256", "environment", "reference_source"):
            assert p[k] == payloads["B_ref"][k], k
        for fn in ("trial_manifest.csv", "fold_splits.json", "fold_assignments.csv", "calibration_parameters.npz"):
            assert audit_file_hash(d / fn) == audit_file_hash(root / "B_ref" / fn)
        executed = load_json(d / "executed_sources.json")
        for label, src in executed["cells"].items():
            expected = next("".join(c["source"]) for c in nb_json["cells"] if "".join(c["source"]).startswith(f"# === {label}："))
            assert ast.dump(ast.parse(src), include_attributes=False) == ast.dump(ast.parse(expected), include_attributes=False), label
        assert executed == load_json(root / "B_ref/executed_sources.json")
        cfg = p["config"]
        assert cfg["SELECTED_TASKS"] == ["BA", "HM", "HH"]
        assert cfg["AMP_WEIGHT"] == 0.1 and cfg["CONS_WEIGHT"] == 0.0 and cfg["KD_TRIAL_WEIGHT"] == 0.15
        if arm == "B_ref":
            assert cfg["FK_PRIOR"] == {"enabled": False}
        else:
            fkc = cfg["FK_PRIOR"]
            assert fkc["alpha"] == 0.785 and fkc["nominal_lua_m"] == 0.316 and fkc["resid_l2_weight"] == 0.15
            assert fkc["kd_on_wrist_speed"] is False and fkc["kd_on_phase"] is False
            assert fkc["kd_on_td_curve"] is True and fkc["kd_on_features"] is True and fkc["kd_on_trial_scalars"] is True

    # 4) Splits, subjects, original v3.2 B reference checkpoints, and activity audit
    trial_manifest = pd.read_csv(root / "B_ref/trial_manifest.csv")
    assert len(trial_manifest) == trial_manifest.trial_id.nunique() == 438
    assert trial_manifest.subject.nunique() == 20
    folds = load_json(root / "B_ref/fold_splits.json")
    subj2fold = {}
    for spec in folds:
        sets = [set(spec[r + "_subjects"]) for r in ("fit", "validation", "test")]
        assert [len(s) for s in sets] == [14, 2, 4]
        assert not any(sets[i] & sets[j] for i in range(3) for j in range(i))
        for s in spec["test_subjects"]:
            subj2fold[s] = int(spec["fold"])

    old_b_dir = ROOT_DIR / "model_results/v3_2_BA_HM_HH_emg6_split3201_student3201_r01/amplitude"
    for name, digest in payloads["B_ref"]["reference_source"]["checkpoint_sha256"].items():
        assert audit_file_hash(old_b_dir / name) == digest

    act_b = pd.read_csv(root / "B_ref/training_activity.csv")
    act_fk = pd.read_csv(root / "FK_prior/training_activity.csv")
    assert not act_b.new_student_fit_this_execution.any()
    assert len(act_fk) == 5 and act_fk.new_student_fit_this_execution.all()

    # 5) Independent recomputation from safe NPZ / CSV files (zero pickle loading)
    trials, physical, dense = {}, {}, {}
    recomputed_dense_rows = 0
    recomputed_phys_rows = 0
    for arm in ARMS:
        d = root / arm
        t = trials[arm] = pd.read_csv(d / "v3_trial_predictions.csv")
        t["error"] = (t["truth"] - t["pred"]).abs()
        p = physical[arm] = pd.read_csv(d / "physical_readout_predictions.csv")
        dn = dense[arm] = pd.read_csv(d / "v3_dense_trial_metrics.csv")
        assert not t.duplicated(["trial_id", "model", "target"]).any() and t.trial_id.nunique() == 438
        assert not p.duplicated(["trial_id", "model", "target"]).any() and p.trial_id.nunique() == 438
        assert not dn.duplicated(["trial_id", "model"]).any() and dn.trial_id.nunique() == 438

        # Recompute every trial's dense curve/phase metrics AND physical curve integrals from frame_predictions/*.npz
        t_idx = t.set_index(["trial_id", "model", "target"])
        p_idx = p.set_index(["trial_id", "model", "target"])
        dn_idx = dn.set_index(["trial_id", "model"])
        for model in ("Teacher", "Student_Direct", "Student_KD"):
            tr_map = load_arm_npz_trials(d, model)
            assert len(tr_map) == 438
            for tid, arr in tr_map.items():
                pdn, tdn = arr["pred_dense"], arr["truth_dense"]
                ph_p, ph_t = arr["phase_pred"], arr["phase_truth"]
                hz = arr["hz"]
                # Verify dense metrics
                row_dn = dn_idx.loc[(tid, model)]
                assert np.isclose(np.mean(np.abs(pdn[:, 0] - tdn[:, 0])), row_dn["td_curve_mae_m"], atol=1e-6)
                assert np.isclose(np.mean(np.abs(pdn[:, 1] - tdn[:, 1])), row_dn["wspeed_curve_mae_m_s"], atol=1e-6)
                assert np.isclose(np.mean(ph_p == ph_t), row_dn["phase_acc"], atol=1e-6)
                assert np.isclose(phase_f1(ph_t, ph_p), row_dn["phase_macro_f1"], atol=1e-6)
                recomputed_dense_rows += 1
                # Verify physical curve integrals
                wp_int = float(np.sum((pdn[:-1, 1] + pdn[1:, 1]) * 0.5) / hz)
                td_pk = float(pdn[:, 0].max())
                assert np.isclose(wp_int, p_idx.loc[(tid, model, "wrist_path_m"), "curve_pred"], atol=1e-6)
                assert np.isclose(td_pk, p_idx.loc[(tid, model, "sternum_displacement_m"), "curve_pred"], atol=1e-6)
                recomputed_phys_rows += 2

    # Verify B_ref matches original v3.2 B predictions (allowing small L4 vs T4 cuDNN kernel rounding; weights SHA-256 verified above)
    old_t = pd.read_csv(old_b_dir / "v3_trial_predictions.csv").set_index(["trial_id", "model", "target"]).sort_index()
    new_bt = trials["B_ref"].set_index(["trial_id", "model", "target"]).sort_index()
    assert old_t.index.equals(new_bt.index)
    t_diff = (old_t["pred"] - new_bt["pred"]).abs()
    assert float(t_diff.median()) < 1e-5 and float(t_diff.max()) < 2e-3, f"Unexpected B_ref trial drift: max={t_diff.max()}"
    old_p = pd.read_csv(old_b_dir / "physical_readout_predictions.csv").set_index(["trial_id", "model", "target"]).sort_index()
    new_bp = physical["B_ref"].set_index(["trial_id", "model", "target"]).sort_index()
    p_diff = (old_p["curve_pred"] - new_bp["curve_pred"]).abs()
    assert float(p_diff.median()) < 1e-5 and float(p_diff.max()) < 1e-3, f"Unexpected B_ref curve drift: max={p_diff.max()}"
    b_ref_gpu_drift = dict(
        trial_pred_median_abs_diff=float(t_diff.median()),
        trial_pred_max_abs_diff=float(t_diff.max()),
        curve_pred_median_abs_diff=float(p_diff.median()),
        curve_pred_max_abs_diff=float(p_diff.max()),
        ridge_max_abs_diff=float(t_diff.loc[t_diff.index.get_level_values("model") == "InFold_Ridge_Phys"].max()),
        note="Identical v3.2 B checkpoint SHA-256 re-evaluated on Tesla T4 (cuDNN 92900) vs archived NVIDIA L4 (cuDNN 92801).",
    )

    for col_df, fld in ((trials, "pred"), (physical, "curve_pred")):
        left = col_df["B_ref"].set_index(["trial_id", "model", "target"]).sort_index()
        right = col_df["FK_prior"].set_index(["trial_id", "model", "target"]).sort_index()
        common = left.index.get_level_values("model").isin(["Teacher", "Student_Direct", "InFold_Ridge_Phys"])
        assert np.allclose(left.loc[common, fld], right.loc[common, fld], atol=1e-6, rtol=1e-5)

    # Independent SPARC recomputation verification against comparison/sparc_ranking_comparison.csv
    with tempfile.TemporaryDirectory(prefix="v35_sparc_recheck_") as tmp_dir:
        troot = Path(tmp_dir)
        for arm in ARMS:
            (troot / arm).symlink_to(root / arm)
        recomp_sparc = evaluate_variant_sparc_ranking(troot, variants=ARMS)
    saved_sparc = pd.read_csv(root / "comparison/sparc_ranking_comparison.csv")
    key_cols = ["task", "phase", "subset", "boundary", "variant"]
    m_sp = saved_sparc.set_index(key_cols).sort_index()
    r_sp = recomp_sparc.set_index(key_cols).sort_index()
    assert m_sp.index.equals(r_sp.index)
    for col in ("pairs", "raw_correct", "agreement", "sparc_mae", "sparc_bias", "p10_bias_m_s", "end_mae_ms"):
        assert np.allclose(m_sp[col].to_numpy(float), r_sp[col].to_numpy(float), atol=1e-6, equal_nan=True), col

    # 6) Compute full paired bootstrap effects (20,000 resamples) across physical, scalar, dense, and SPARC
    paired_rows = []
    for task in ("ALL_TASKS", "BA", "HM", "HH"):
        for group in ("all", "healthy", "affected", "nonaffected"):
            # Physical curve readouts
            for target in ("wrist_path_m", "sternum_displacement_m"):
                for metric in ("curve_error", "head_error", "consistency_error", "signed_curve_error"):
                    a = subset_df(physical["B_ref"][physical["B_ref"].model == "Student_KD"], task, group)
                    b = subset_df(physical["FK_prior"][physical["FK_prior"].model == "Student_KD"], task, group)
                    sa = a[a.target == target].groupby("subject")[metric].mean()
                    sb = b[b.target == target].groupby("subject")[metric].mean()
                    st = paired_stats(sa, sb, higher_is_better=False)
                    paired_rows.append(dict(family="physical", task=task, group=group, target=target, metric=metric, **st))
            # Scalar safeguards
            for target in ("wrist_path_m", "sternum_displacement_m", "trunk_comp_ratio"):
                a = subset_df(trials["B_ref"][trials["B_ref"].model == "Student_KD"], task, group)
                b = subset_df(trials["FK_prior"][trials["FK_prior"].model == "Student_KD"], task, group)
                sa = a[a.target == target].groupby("subject")["error"].mean()
                sb = b[b.target == target].groupby("subject")["error"].mean()
                st = paired_stats(sa, sb, higher_is_better=False)
                paired_rows.append(dict(family="scalar", task=task, group=group, target=target, metric="mae", **st))
        # Dense metrics (all groups)
        for metric in DENSE_METRICS:
            a = subset_df(dense["B_ref"][dense["B_ref"].model == "Student_KD"], task, "all").groupby("subject")[metric].mean()
            b = subset_df(dense["FK_prior"][dense["FK_prior"].model == "Student_KD"], task, "all").groupby("subject")[metric].mean()
            hib = metric.endswith("_r") or metric in ("phase_acc", "phase_macro_f1")
            st = paired_stats(a, b, higher_is_better=hib)
            paired_rows.append(dict(family="dense", task=task, group="all", target="dense", metric=metric, **st))

    paired_df = pd.DataFrame(paired_rows)
    audit_write_csv(out / "paired_effects.csv", paired_rows)

    # 7) SPARC paired contrasts: FK_prior vs B_ref, Student_Direct, v3.2 A, and P0 (BA Outward affected + HM Apex)
    v35_pairs = pd.read_csv(root / "comparison/sparc_pair_predictions.csv")
    step02_pairs = pd.read_csv(ROOT_DIR / "model_results/v3_2_BA_HM_HH_emg6_split3201_student3201_r01/results/sparc_phase_analysis/pair_predictions.csv")
    p0_pairs = pd.read_csv(ROOT_DIR / "model_results/v3_2_BA_HM_HH_emg6_split3201_student3201_r01/results/sparc_phase_analysis/step07_p0_demo/p0_affected_pair_predictions.csv")

    sparc_contrast_rows = []
    # BA Outward & HM Apex & others from v35_pairs (FK_prior vs B_ref & Student_Direct)
    for task, phase in (("BA", "Outward"), ("HM", "Apex"), ("BA", "Apex"), ("HH", "Outward"), ("HH", "Apex")):
        sub_p = v35_pairs[(v35_pairs.task == task) & (v35_pairs.phase == phase)]
        for sub_name, filt in (("all", lambda d: d), ("stable40", lambda d: d[d.status40 == "stable"])):
            cur = filt(sub_p)
            fk_s = cur[cur.variant == "FK_prior"].groupby("subject")["agree_auto"].mean()
            for base_var in ("B_ref", "Student_Direct"):
                base_s = cur[cur.variant == base_var].groupby("subject")["agree_auto"].mean()
                st = paired_stats(base_s, fk_s, higher_is_better=True)
                sparc_contrast_rows.append(dict(task=task, phase=phase, subset=sub_name, contrast=f"FK_prior_minus_{base_var}", **st))

    # Also BA Outward: FK_prior vs v3.2 A (from step02) and vs P0 (from step07)
    fk_ba = v35_pairs[(v35_pairs.task == "BA") & (v35_pairs.phase == "Outward") & (v35_pairs.variant == "FK_prior")]
    a_ba = step02_pairs[(step02_pairs.task == "BA") & (step02_pairs.phase == "Outward") & (step02_pairs.method == "v3.2 A") & (step02_pairs.boundary == "predicted") & (step02_pairs.common_both == True)]
    p0_ba = p0_pairs[(p0_pairs.task == "BA") & (p0_pairs.phase == "Outward")]
    for sub_name in ("all", "stable40"):
        fk_sub = fk_ba if sub_name == "all" else fk_ba[fk_ba.status40 == "stable"]
        a_sub = a_ba if sub_name == "all" else a_ba[a_ba.status40 == "stable"]
        p0_sub = p0_ba if sub_name == "all" else p0_ba[p0_ba.status40 == "stable"]
        fk_s = fk_sub.groupby("subject")["agree_auto"].mean()
        a_s = a_sub.groupby("subject")["agreement"].mean()
        p0_s = p0_sub.groupby("subject")["agree_auto"].mean()
        sparc_contrast_rows.append(dict(task="BA", phase="Outward", subset=sub_name, contrast="FK_prior_minus_v3.2_A", **paired_stats(a_s, fk_s, higher_is_better=True)))
        sparc_contrast_rows.append(dict(task="BA", phase="Outward", subset=sub_name, contrast="FK_prior_minus_P0_zero_train", **paired_stats(p0_s, fk_s, higher_is_better=True)))

    audit_write_csv(out / "sparc_paired_contrasts.csv", sparc_contrast_rows)

    # Per-patient BA Outward summary (ST01..ST10)
    per_pt_rows = []
    b_ba = v35_pairs[(v35_pairs.task == "BA") & (v35_pairs.phase == "Outward") & (v35_pairs.variant == "B_ref")]
    for subj in sorted(fk_ba.subject.unique()):
        fk_all_s = fk_ba[fk_ba.subject == subj]
        b_all_s = b_ba[b_ba.subject == subj]
        p0_all_s = p0_ba[p0_ba.subject == subj]
        fk_st = fk_all_s[fk_all_s.status40 == "stable"]
        b_st = b_all_s[b_all_s.status40 == "stable"]
        p0_st = p0_all_s[p0_all_s.status40 == "stable"]
        per_pt_rows.append(dict(
            subject=subj,
            fold=subj2fold[subj],
            n_all=len(fk_all_s),
            B_ref_all=float(b_all_s.agree_auto.mean()),
            P0_all=float(p0_all_s.agree_auto.mean()),
            FK_prior_all=float(fk_all_s.agree_auto.mean()),
            delta_all_vs_B=float(fk_all_s.agree_auto.mean() - b_all_s.agree_auto.mean()),
            n_stable40=len(fk_st),
            B_ref_st40=float(b_st.agree_auto.mean()),
            P0_st40=float(p0_st.agree_auto.mean()),
            FK_prior_st40=float(fk_st.agree_auto.mean()),
            delta_st40_vs_B=float(fk_st.agree_auto.mean() - b_st.agree_auto.mean()),
        ))
    per_pt_ba_df = pd.DataFrame(per_pt_rows)
    audit_write_csv(out / "per_patient_ba_sparc.csv", per_pt_rows)

    # 8) Cross-cohort BA Outward SPARC generalization (affected / healthy / nonaffected)
    tr_b = load_arm_npz_trials(root / "B_ref", "Student_KD")
    tr_fk = load_arm_npz_trials(root / "FK_prior", "Student_KD")
    cohort_rows = []
    for grp in ("affected", "healthy", "nonaffected"):
        mb, _ = compute_cohort_ba_sparc(tr_b, grp, phase_idx=0, boundary="predicted")
        mfk, _ = compute_cohort_ba_sparc(tr_fk, grp, phase_idx=0, boundary="predicted")
        cohort_rows.append(dict(variant="B_ref", **mb))
        cohort_rows.append(dict(variant="FK_prior", **mfk))
    audit_write_csv(out / "cross_cohort_ba_sparc.csv", cohort_rows)

    # 9) Compare curve wrist path vs zero-training P0 (nominal L_ua=0.316 m)
    p0_path_df = compute_p0_curve_path_baseline(root)
    p0_path_summary = {}
    p0_path_mae_cm = None
    if p0_path_df is not None:
        p0_s = p0_path_df.groupby("subject")["p0_curve_error"].mean()
        fk_s = physical["FK_prior"][(physical["FK_prior"].model == "Student_KD") & (physical["FK_prior"].target == "wrist_path_m")].groupby("subject")["curve_error"].mean()
        st_p0_vs_fk = paired_stats(p0_s, fk_s, higher_is_better=False)
        p0_path_mae_cm = 100.0 * st_p0_vs_fk["reference"]
        p0_path_summary = dict(
            p0_all_tasks_curve_path_mae_cm=100.0 * st_p0_vs_fk["reference"],
            fk_prior_all_tasks_curve_path_mae_cm=100.0 * st_p0_vs_fk["modified"],
            delta_fk_minus_p0_cm=100.0 * st_p0_vs_fk["delta"],
            ci_low_cm=100.0 * st_p0_vs_fk["conditional_ci_low"],
            ci_high_cm=100.0 * st_p0_vs_fk["conditional_ci_high"],
            improved_vs_p0_subjects=st_p0_vs_fk["improved_subjects"],
            p0_signed_bias_cm=100.0 * float(p0_path_df.groupby("subject")["p0_signed_error"].mean().mean()),
        )

    # 10) Clean fit vs validation across 5 folds + training overview
    fv_rows = []
    for f in range(1, 6):
        for lbl in ARMS:
            df_fv = pd.read_csv(root / f"FK_prior/diagnostics/fold_{f:02d}_{lbl}_clean_fit_val.csv")
            for _, r in df_fv[(df_fv.task == "ALL_TASKS") & (df_fv.group == "all")].iterrows():
                fv_rows.append(dict(
                    fold=f, model=lbl, role=r["role"],
                    curve_path_cm=100.0 * r["curve_path_mae_m"],
                    curve_td_cm=100.0 * r["curve_peak_td_mae_m"],
                    scalar_path_cm=100.0 * r["scalar_path_mae_m"],
                    scalar_td_cm=100.0 * r["scalar_peak_td_mae_m"],
                    scalar_ratio=r["scalar_ratio_mae"],
                    phase_f1=r["phase_macro_f1"],
                ))
    fold_fv_df = pd.DataFrame(fv_rows)
    audit_write_csv(out / "clean_fit_validation.csv", fv_rows)

    train_rows = []
    best_fk = pd.read_csv(root / "FK_prior/best_epochs.csv").query("model=='Student_KD'").set_index("fold")
    best_b = pd.read_csv(root / "B_ref/best_epochs.csv").query("model=='Student_KD'").set_index("fold")
    for f in range(1, 6):
        hf = pd.read_csv(root / f"FK_prior/training_history/fold_{f:02d}_Student_KD.csv")
        be = int(best_fk.loc[f, "best_epoch"])
        row_be = hf[hf.epoch == be].iloc[0]
        train_rows.append(dict(
            fold=f,
            B_ref_best_epoch=int(best_b.loc[f, "best_epoch"]),
            B_ref_epochs_ran=int(best_b.loc[f, "epochs_ran"]),
            FK_best_epoch=be,
            FK_epochs_ran=int(best_fk.loc[f, "epochs_ran"]),
            FK_best_val_loss=float(best_fk.loc[f, "best_val"]),
            FK_best_mean_speed_scale=float(row_be["mean_speed_scale"]),
            FK_best_phase_prior_gain=float(row_be["phase_prior_gain"]),
            FK_best_train_resid_l2=float(row_be["train_resid_l2"]),
            FK_val_path_at_best_cm=100.0 * float(row_be["val_curve_path_subject_macro_mae_m"]),
            FK_min_val_path_any_ep_cm=100.0 * float(hf["val_curve_path_subject_macro_mae_m"].min()),
            FK_ep_of_min_val_path=int(hf.loc[hf["val_curve_path_subject_macro_mae_m"].idxmin(), "epoch"]),
        ))
    audit_write_csv(out / "training_overview.csv", train_rows)

    # 11) Per-subject physical & scalar delta summary table
    sp_delta = pd.read_csv(root / "comparison/subject_physical_deltas.csv")
    sub_wp = sp_delta[(sp_delta.task == "ALL_TASKS") & (sp_delta.group == "all") & (sp_delta.target == "wrist_path_m") & (sp_delta.metric == "curve_error")].copy()
    sub_wp["fold"] = sub_wp["subject"].map(subj2fold)
    sub_wp["ref_cm"] = 100.0 * sub_wp["reference"]
    sub_wp["mod_cm"] = 100.0 * sub_wp["modified"]
    sub_wp["delta_cm"] = 100.0 * sub_wp["delta"]
    # Add signed curve error of FK_prior on ALL_TASKS wrist_path
    fk_signed = physical["FK_prior"][(physical["FK_prior"].model == "Student_KD") & (physical["FK_prior"].target == "wrist_path_m")].groupby("subject")["signed_curve_error"].mean()
    sub_wp["fk_signed_bias_cm"] = 100.0 * sub_wp["subject"].map(fk_signed)
    audit_write_csv(out / "subject_curve_path_summary.csv", sub_wp.sort_values("delta_cm").to_dict("records"))

    # 12) Generate figures
    make_figures(out, paired_df, saved_sparc, sub_wp, fold_fv_df, per_pt_ba_df, p0_path_mae_cm)

    # 13) Write verification.json
    env_rec = [load_json(p) for p in sorted((root / "FK_prior/environment_records").glob("*.json"))]
    verification = dict(
        status="PASSED",
        github_commit=gh_manifest["commit"],
        github_blobs_verified=gh_checked,
        artifact_manifest_files_verified=artifact_checks,
        published_notebook_sha256=pub_nb_sha,
        executed_cells_ast_match=True,
        b_ref_matches_v32_amplitude_weights_sha256=True,
        b_ref_vs_v32_l4_gpu_numeric_drift=b_ref_gpu_drift,
        shared_teacher_direct_ridge_invariant=True,
        recomputed_dense_trial_rows=recomputed_dense_rows,
        recomputed_physical_curve_rows=recomputed_phys_rows,
        sparc_ranking_recomputation_exact=True,
        remote_pickle_unpickled=False,
        actual_colab_environments=env_rec,
        reference_env_exact_match=payloads["B_ref"]["reference_source"]["reference_env_exact_match"],
        reference_cache_exact_match=payloads["B_ref"]["reference_source"]["reference_cache_exact_match"],
        p0_curve_path_comparison=p0_path_summary,
    )
    audit_write_json(out / "verification.json", verification)

    # Print concise audit summary to stdout
    print(f"VERIFICATION PASSED: {gh_checked} Git blobs, {artifact_checks} artifact SHA-256s, "
          f"{recomputed_dense_rows} dense rows, {recomputed_phys_rows} curve readouts, exact SPARC match.")
    print("\n=== Key Paired Effects (ALL_TASKS / all) ===")
    key_show = paired_df[(paired_df.task == "ALL_TASKS") & (paired_df.group == "all") & (
        ((paired_df.family == "physical") & (paired_df.metric.isin(["curve_error", "consistency_error"]))) |
        (paired_df.family == "scalar") |
        ((paired_df.family == "dense") & (paired_df.metric.isin(["wspeed_curve_mae_m_s", "wspeed_curve_r", "td_curve_r", "phase_macro_f1"])))
    )]
    print(key_show[["family", "target", "metric", "reference", "modified", "delta", "conditional_ci_low", "conditional_ci_high", "improved_subjects"]].round(4).to_string(index=False))
    print("\n=== SPARC Paired Contrasts (BA Outward & HM Apex) ===")
    spc = pd.DataFrame(sparc_contrast_rows)
    print(spc[spc.task.isin(["BA", "HM"]) & spc.phase.isin(["Outward", "Apex"])][["task", "phase", "subset", "contrast", "reference", "modified", "delta", "conditional_ci_low", "conditional_ci_high", "improved_subjects", "tied_subjects", "worsened_subjects"]].round(4).to_string(index=False))
    print("\n=== Cross-Cohort BA Outward SPARC ===")
    print(pd.DataFrame(cohort_rows).round(4).to_string(index=False))
    print("\n=== P0 Fixed-Length Curve Path vs v3.5 FK_prior ===")
    print(json.dumps(p0_path_summary, indent=2))
    print("\n=== Training Overview ===")
    print(pd.DataFrame(train_rows).round(4).to_string(index=False))
    print("\n=== Per-Patient BA Outward SPARC ===")
    print(per_pt_ba_df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
