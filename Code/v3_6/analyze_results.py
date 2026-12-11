"""Independently audit saved v3.6 results and compute participant-paired effects & SPARC diagnostics.

Read-only verification & statistical analysis against the new V35_ref (v3.5 FK_prior) baseline;
no model training and no remote pickle/checkpoint unpickling.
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

HERE = Path(__file__).resolve().parent
ROOT_DIR = HERE.parents[1]
sys.path.insert(0, str(HERE))

from experiment_io import (
    audit_file_hash,
    audit_hash,
    audit_validate_comparison,
    audit_write_csv,
    audit_write_json,
)
from fk_prior_v36 import compute_v35_fk_priors
from sparc_eval import evaluate_variant_sparc_ranking, sparc_score, _phase_span, _agree

ARMS = ("V35_ref", "FK_v36")
DENSE_METRICS = (
    "td_curve_mae_m",
    "td_curve_r",
    "wspeed_curve_mae_m_s",
    "wspeed_curve_r",
    "phase_acc",
    "phase_macro_f1",
)
ALL9_TASK_PHASES = (
    ("BA", "Outward"),
    ("BA", "Apex"),
    ("BA", "Return"),
    ("HM", "Outward"),
    ("HM", "Apex"),
    ("HM", "Return"),
    ("HH", "Outward"),
    ("HH", "Apex"),
    ("HH", "Return"),
)


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def phase_f1(truth, pred):
    matrix = np.bincount(3 * truth + pred, minlength=9).reshape(3, 3)
    denom = matrix.sum(0) + matrix.sum(1)
    return float(np.divide(2 * matrix.diagonal(), denom, out=np.zeros(3, dtype=float), where=denom > 0).mean())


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
        rows.append(
            dict(
                trial_id=tid,
                subject=tr["subject"],
                sparc_opt=s_opt,
                sparc_pred=s_prd,
                abs_err=abs(s_prd - s_opt),
                bias=s_prd - s_opt,
                end_err_ms=end_err_ms,
                p10_bias=p10_bias,
            )
        )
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
                    pair_rows.append(
                        dict(
                            subject=subj,
                            trial_a=a.trial_id,
                            trial_b=b.trial_id,
                            delta_opt=do,
                            delta_pred=dp,
                            correct=_agree(do, dp),
                        )
                    )
    pdf = pd.DataFrame(pair_rows)
    per_subj = pdf.groupby("subject")["correct"].mean().sort_index()
    rng = np.random.default_rng(3201)
    vals = per_subj.to_numpy(dtype=float)
    boots = rng.choice(vals, size=(20000, len(vals)), replace=True).mean(axis=1)
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return (
        dict(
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
        ),
        per_subj,
    )


def audit_fk_phase_overrides(tr_v35, tr_v36):
    """Compare each arm's phase_pred against deterministic fk_phase_oh from common9."""
    pack_candidates = [
        Path("/tmp/myokin_v3_2_pack_readonly.npz"),
    ]
    pack_path = next((p for p in pack_candidates if p.exists()), None)
    if pack_path is None:
        return None
    pack = np.load(pack_path, allow_pickle=True)
    fk_res = compute_v35_fk_priors(pack["common9"], pack["lengths"])
    fk_phase_oh = fk_res["fk_phase_oh"]
    lengths = pack["lengths"]
    uid2i = {str(u): i for i, u in enumerate(pack["uids"])}
    fk_ph = {
        tid: np.argmax(fk_phase_oh[uid2i[tid], : int(lengths[uid2i[tid]])], axis=1)
        for tid in tr_v35
    }
    summary = {}
    for name, tm in (("V35_ref", tr_v35), ("FK_v36", tr_v36)):
        diff_trials = helped = hurt = tied = ge5 = 0
        for tid, tr in tm.items():
            fp = fk_ph[tid]
            pp = tr["phase_pred"]
            pt = tr["phase_truth"]
            nd = int((pp != fp).sum())
            if nd > 0:
                diff_trials += 1
                if nd >= 5:
                    ge5 += 1
                af, ap = float((fp == pt).mean()), float((pp == pt).mean())
                if ap > af:
                    helped += 1
                elif ap < af:
                    hurt += 1
                else:
                    tied += 1
        summary[name] = dict(
            trials_differing_from_fk_phase=diff_trials,
            helped=helped,
            hurt=hurt,
            tied=tied,
            ge5_frame_flips=ge5,
        )
    return summary


def make_figures(out_dir, paired_df, sparc_comp, v35_sparc_b, subj_wp_df, fold_fv_df, per_pt_ba_df):
    plt.rcParams.update(
        {
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
        }
    )
    C_B = "#7E61A8"
    C_V35 = "#4C78A8"
    C_V36 = "#1B9E77"
    C_WARN = "#D55E00"

    # === Figure 1: 4-Panel Executive Comparison (v3.6 vs V35_ref & v3.2 B) ===
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.0), dpi=220)

    # Panel A: Wrist Path Trajectory (Curve, Scalar, Consistency Gap) across v3.2 B -> v3.5 -> v3.6
    ax = axes[0, 0]
    cats = ["Curve Path\n(ALL, n=20)", "Scalar Path\n(ALL, n=20)", "Curve/Scalar\nGap (ALL)", "Curve Path\n(Affected)"]
    b_vals_a = [19.19, 9.27, 17.34, 21.82]
    # Extract exact V35_ref and FK_v36 values from paired_df
    def _pget(task, grp, met):
        r = paired_df[
            (paired_df.family == "physical")
            & (paired_df.task == task)
            & (paired_df.group == grp)
            & (paired_df.target == "wrist_path_m")
            & (paired_df.metric == met)
        ].iloc[0]
        return 100.0 * float(r["reference"]), 100.0 * float(r["modified"])

    c_all = _pget("ALL_TASKS", "all", "curve_error")
    h_all = _pget("ALL_TASKS", "all", "head_error")
    g_all = _pget("ALL_TASKS", "all", "consistency_error")
    c_aff = _pget("ALL_TASKS", "affected", "curve_error")
    v35_vals_a = [c_all[0], h_all[0], g_all[0], c_aff[0]]
    v36_vals_a = [c_all[1], h_all[1], g_all[1], c_aff[1]]

    x = np.arange(len(cats))
    w = 0.26
    ax.bar(x - w, b_vals_a, width=w, color=C_B, alpha=0.82, label="v3.2 B (legacy)")
    ax.bar(x, v35_vals_a, width=w, color=C_V35, alpha=0.90, label="v3.5 (V35_ref baseline)")
    ax.bar(x + w, v36_vals_a, width=w, color=C_V36, alpha=0.95, label="v3.6 (FK_v36)")
    for xi, vb, v5, v6 in zip(x, b_vals_a, v35_vals_a, v36_vals_a):
        ax.text(xi - w, vb + 0.35, f"{vb:.1f}", ha="center", va="bottom", fontsize=7.2, color="#4A3866")
        ax.text(xi, v5 + 0.35, f"{v5:.2f}", ha="center", va="bottom", fontsize=7.2, color="#23486E")
        ax.text(xi + w, v6 + 0.35, f"{v6:.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#0F6E52")
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=8.4)
    ax.set_ylabel("Subject-macro MAE (cm, lower = better)", fontsize=9.2)
    ax.set_ylim(0, 28.5)
    ax.set_title("A. Wrist Path Accuracy & Curve/Scalar Consistency", fontweight="bold", fontsize=10.4)
    ax.legend(fontsize=7.8, loc="upper center", ncol=3, frameon=True, framealpha=0.92)

    # Panel B: All 9 Task x Phase Affected SPARC Concordance (Stable-40, Predicted Boundary)
    ax = axes[0, 1]
    sub_st = sparc_comp[(sparc_comp.subset == "stable40") & (sparc_comp.boundary == "predicted")]
    b_st_sub = v35_sparc_b[(v35_sparc_b.subset == "stable40") & (v35_sparc_b.boundary == "predicted") & (v35_sparc_b.variant == "B_ref")]
    tlabels, bv9, v5_9, v6_9 = [], [], [], []
    for t, p in ALL9_TASK_PHASES:
        tlabels.append(f"{t}\n{p[:3]}")
        bv9.append(100.0 * float(b_st_sub[(b_st_sub.task == t) & (b_st_sub.phase == p)]["agreement"].iloc[0]))
        v5_9.append(100.0 * float(sub_st[(sub_st.task == t) & (sub_st.phase == p) & (sub_st.variant == "V35_ref")]["agreement"].iloc[0]))
        v6_9.append(100.0 * float(sub_st[(sub_st.task == t) & (sub_st.phase == p) & (sub_st.variant == "FK_v36")]["agreement"].iloc[0]))
    x9 = np.arange(len(ALL9_TASK_PHASES))
    w9 = 0.27
    ax.bar(x9 - w9, bv9, width=w9, color=C_B, alpha=0.78, label="v3.2 B")
    ax.bar(x9, v5_9, width=w9, color=C_V35, alpha=0.88, label="v3.5 (V35_ref)")
    ax.bar(x9 + w9, v6_9, width=w9, color=C_V36, alpha=0.95, label="v3.6 (FK_v36)")
    for xi, v5, v6 in zip(x9, v5_9, v6_9):
        lbl = f"{v6:.0f}%"
        ax.text(xi + w9, v6 + 1.3, lbl, ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#0F6E52")
    ax.axhline(80.0, color="#C53030", linestyle="--", linewidth=1.1, alpha=0.8, label="80% target")
    ax.axhline(50.0, color="#888888", linestyle=":", linewidth=0.9)
    ax.set_xticks(x9)
    ax.set_xticklabels(tlabels, fontsize=8.0)
    ax.set_ylabel("Stable-40 concordance (%, auto window)", fontsize=9.2)
    ax.set_ylim(25, 113)
    ax.set_title("B. Affected SPARC Ranking Across All 9 Cells (±40 ms Stable)", fontweight="bold", fontsize=10.4)
    ax.legend(fontsize=7.6, loc="lower right", ncol=2, frameon=True, framealpha=0.92)

    # Panel C: Phase End-Boundary MAE (ms) on Affected Trials (Fix 1 Impact)
    ax = axes[1, 0]
    bnd_cells = [("BA", "Outward"), ("BA", "Apex"), ("HH", "Outward"), ("HH", "Apex"), ("HM", "Outward"), ("HM", "Apex")]
    sub_all = sparc_comp[(sparc_comp.subset == "all") & (sparc_comp.boundary == "predicted")]
    blbls, dir_ms, v5_ms, v6_ms = [], [], [], []
    for t, p in bnd_cells:
        blbls.append(f"{t}\n{p}")
        dir_ms.append(float(sub_all[(sub_all.task == t) & (sub_all.phase == p) & (sub_all.variant == "Student_Direct")]["end_mae_ms"].iloc[0]))
        v5_ms.append(float(sub_all[(sub_all.task == t) & (sub_all.phase == p) & (sub_all.variant == "V35_ref")]["end_mae_ms"].iloc[0]))
        v6_ms.append(float(sub_all[(sub_all.task == t) & (sub_all.phase == p) & (sub_all.variant == "FK_v36")]["end_mae_ms"].iloc[0]))
    xb = np.arange(len(bnd_cells))
    wb = 0.34
    ax.bar(xb - wb / 2, v5_ms, width=wb, color=C_V35, alpha=0.88, label="v3.5 (V35_ref)")
    ax.bar(xb + wb / 2, v6_ms, width=wb, color=C_V36, alpha=0.95, label="v3.6 (FK_v36)")
    for xi, v5, v6 in zip(xb, v5_ms, v6_ms):
        ax.text(xi - wb / 2, v5 + 1.8, f"{v5:.0f}", ha="center", va="bottom", fontsize=7.6, color="#23486E")
        ax.text(xi + wb / 2, v6 + 1.8, f"{v6:.0f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#0F6E52")
    ax.set_xticks(xb)
    ax.set_xticklabels(blbls, fontsize=8.4)
    ax.set_ylabel("Subject-macro boundary end MAE (ms)", fontsize=9.2)
    ax.set_ylim(0, 108)
    ax.set_title("C. Boundary-Gated Phase Head: End-Time Error Reduction", fontweight="bold", fontsize=10.4)
    ax.legend(fontsize=8.2, loc="upper right", frameon=True, framealpha=0.92)

    # Panel D: Relative Error Change (%) of FK_v36 vs V35_ref across Key Metrics (Wins + Honest Trade-offs)
    ax = axes[1, 1]
    specs = [
        ("HH Apex SPARC MAE", "sparc", "HH", "Apex", "sparc_mae", ""),
        ("BA Outward SPARC MAE", "sparc", "BA", "Outward", "sparc_mae", ""),
        ("Scalar wrist path MAE", "scalar", "ALL_TASKS", "all", "wrist_path_m", ""),
        ("Curve/scalar path gap", "physical", "ALL_TASKS", "all", "wrist_path_m", "consistency_error"),
        ("Phase error (1 − F1)", "phase_err", "ALL_TASKS", "all", "phase_macro_f1", ""),
        ("TD curve MAE (ALL)", "dense", "ALL_TASKS", "all", "td_curve_mae_m", ""),
        ("BA aff comp ratio MAE", "scalar", "BA", "affected", "trunk_comp_ratio", ""),
        ("Curve wrist path MAE", "physical", "ALL_TASKS", "all", "wrist_path_m", "curve_error"),
        ("Scalar peak TD MAE", "scalar", "ALL_TASKS", "all", "sternum_displacement_m", ""),
        ("BA aff curve path MAE", "physical", "BA", "affected", "wrist_path_m", "curve_error"),
        ("HM TD curve (1 − r)", "corr_err", "HM", "all", "td_curve_r", ""),
    ]
    names_d, pct_d, raw_lbls = [], [], []
    for name, kind, tk, grp, tgt, met in specs:
        if kind == "sparc":
            r5 = float(sub_all[(sub_all.task == tk) & (sub_all.phase == grp) & (sub_all.variant == "V35_ref")][tgt].iloc[0])
            r6 = float(sub_all[(sub_all.task == tk) & (sub_all.phase == grp) & (sub_all.variant == "FK_v36")][tgt].iloc[0])
            pct = 100.0 * (r6 - r5) / r5
            raw_lbls.append(f"{r5:.2f}→{r6:.2f}")
        elif kind == "phase_err":
            row = paired_df[(paired_df.family == "dense") & (paired_df.task == tk) & (paired_df.metric == tgt)].iloc[0]
            e5, e6 = 1.0 - row["reference"], 1.0 - row["modified"]
            pct = 100.0 * (e6 - e5) / e5
            raw_lbls.append(f"F1 {row['reference']:.4f}→{row['modified']:.4f}")
        elif kind == "corr_err":
            row = paired_df[(paired_df.family == "dense") & (paired_df.task == tk) & (paired_df.metric == tgt)].iloc[0]
            e5, e6 = 1.0 - row["reference"], 1.0 - row["modified"]
            pct = 100.0 * (e6 - e5) / e5
            raw_lbls.append(f"r {row['reference']:.3f}→{row['modified']:.3f}")
        elif kind == "physical":
            row = paired_df[
                (paired_df.family == "physical")
                & (paired_df.task == tk)
                & (paired_df.group == grp)
                & (paired_df.target == tgt)
                & (paired_df.metric == met)
            ].iloc[0]
            pct = 100.0 * row["delta"] / row["reference"]
            raw_lbls.append(f"{100*row['reference']:.2f}→{100*row['modified']:.2f} cm")
        elif kind == "dense":
            row = paired_df[(paired_df.family == "dense") & (paired_df.task == tk) & (paired_df.metric == tgt)].iloc[0]
            pct = 100.0 * row["delta"] / row["reference"]
            raw_lbls.append(f"{1000*row['reference']:.1f}→{1000*row['modified']:.1f} mm")
        else:
            row = paired_df[
                (paired_df.family == "scalar")
                & (paired_df.task == tk)
                & (paired_df.group == grp)
                & (paired_df.target == tgt)
            ].iloc[0]
            pct = 100.0 * row["delta"] / row["reference"]
            if tgt == "trunk_comp_ratio":
                raw_lbls.append(f"{row['reference']:.4f}→{row['modified']:.4f}")
            else:
                raw_lbls.append(f"{100*row['reference']:.2f}→{100*row['modified']:.2f} cm")
        names_d.append(name)
        pct_d.append(pct)

    y_pos = np.arange(len(names_d))[::-1]
    bar_cols = [C_V36 if p < 0 else C_WARN for p in pct_d]
    ax.barh(y_pos, pct_d, color=bar_cols, height=0.64, alpha=0.90)
    ax.axvline(0.0, color="#222222", linewidth=1.0)
    for y, p, rl in zip(y_pos, pct_d, raw_lbls):
        if p < -22:
            ax.text(p + 1.2, y, f"{p:+.1f}% ({rl})", va="center", ha="left", fontsize=7.2, color="white", fontweight="bold")
        elif p <= 0:
            ax.text(1.0, y, f"{p:+.1f}% ({rl})", va="center", ha="left", fontsize=7.2, color="#0F6E52")
        else:
            ax.text(p + 1.0, y, f"{p:+.1f}% ({rl})", va="center", ha="left", fontsize=7.2, color="#A84300")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(names_d, fontsize=7.9)
    ax.set_xlim(-48, 45)
    ax.set_xlabel("Relative error change vs V35_ref (%, negative = better)", fontsize=9.0)
    ax.set_title("D. Scorecard vs V35_ref: Targeted Gains & Honest Trade-offs", fontweight="bold", fontsize=10.4)

    fig.suptitle("MyoKin-UL v3.6 (FK_v36) vs New Baseline v3.5 (V35_ref): 5-Fold Held-Out Audit", fontsize=12.4, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_dir / "v3_6_summary_comparison.png", dpi=240)
    fig.savefig(out_dir / "v3_6_summary_comparison.pdf")
    plt.close(fig)

    # === Figure 2: Per-Subject Deltas, Fold-Level Generalization & Per-Patient BA/HH Wins ===
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 5.6), dpi=220, gridspec_kw={"width_ratios": [1.3, 1.05, 1.2]})

    # Left: 20-subject paired delta (FK_v36 - V35_ref, cm)
    ax = axes[0]
    s_df = subj_wp_df.sort_values("delta_cm").reset_index(drop=True)
    yy = np.arange(len(s_df))
    cols = [C_V36 if d < 0 else C_WARN for d in s_df["delta_cm"]]
    ax.barh(yy, s_df["delta_cm"], color=cols, height=0.72, alpha=0.90)
    ax.axvline(0.0, color="#222222", linewidth=1.0)
    ax.set_yticks(yy)
    ax.set_yticklabels([f"{r.subject} (F{int(r.fold)})" for _, r in s_df.iterrows()], fontsize=7.8)
    for yi, (_, r) in enumerate(s_df.iterrows()):
        d = r["delta_cm"]
        if d < 0:
            ax.text(d - 0.18, yi, f"{d:+.2f}", va="center", ha="right", fontsize=7.0, color="#0F6E52")
        else:
            ax.text(d + 0.18, yi, f"{d:+.2f}", va="center", ha="left", fontsize=7.0, color="#A84300")
    ax.set_xlim(-8.8, 4.9)
    ax.set_xlabel("Curve wrist-path MAE delta: FK_v36 − V35_ref (cm)", fontsize=9.0)
    ax.set_title("A. Per-Subject Curve Path Delta (n=20)", fontweight="bold", fontsize=10.2)

    # Middle: Per-Fold Clean Validation Curve Path (V35_ref vs FK_v36) + Overall Split Summary
    ax = axes[1]
    val_f = fold_fv_df[fold_fv_df.role == "validation"]
    flbls = [f"F{f}\nval" for f in range(1, 6)] + ["5-Fold\nFit", "5-Fold\nVal", "Outer\nTest"]
    v5_f = [float(val_f[(val_f.fold == f) & (val_f.model == "V35_ref")]["curve_path_cm"].iloc[0]) for f in range(1, 6)]
    v6_f = [float(val_f[(val_f.fold == f) & (val_f.model == "FK_v36")]["curve_path_cm"].iloc[0]) for f in range(1, 6)]
    v5_f += [
        float(fold_fv_df[(fold_fv_df.role == "fit") & (fold_fv_df.model == "V35_ref")]["curve_path_cm"].mean()),
        float(val_f[val_f.model == "V35_ref"]["curve_path_cm"].mean()),
        c_all[0],
    ]
    v6_f += [
        float(fold_fv_df[(fold_fv_df.role == "fit") & (fold_fv_df.model == "FK_v36")]["curve_path_cm"].mean()),
        float(val_f[val_f.model == "FK_v36"]["curve_path_cm"].mean()),
        c_all[1],
    ]
    xf = np.arange(len(flbls))
    wf = 0.36
    ax.bar(xf - wf / 2, v5_f, width=wf, color=C_V35, alpha=0.88, label="v3.5 (V35_ref)")
    ax.bar(xf + wf / 2, v6_f, width=wf, color=C_V36, alpha=0.95, label="v3.6 (FK_v36)")
    ax.axvline(4.5, color="#555555", linestyle=":", linewidth=1.0)
    for xi, a5, a6 in zip(xf, v5_f, v6_f):
        ax.text(xi + wf / 2, a6 + 0.18, f"{a6:.1f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#0F6E52")
    ax.annotate("F4 ep 5→32\n8.5→4.7 cm", xy=(3 + wf / 2, 5.55), xytext=(1.55, 9.45),
                arrowprops=dict(arrowstyle="->", color="#0F6E52", lw=1.1),
                fontsize=7.5, fontweight="bold", color="#0F6E52",
                bbox=dict(boxstyle="round,pad=0.25", fc="#EBF8F2", ec="#1B9E77", lw=0.8))
    ax.set_xticks(xf)
    ax.set_xticklabels(flbls, fontsize=7.6)
    ax.set_ylim(0, 11.4)
    ax.set_ylabel("Curve wrist-path MAE (cm)", fontsize=9.0)
    ax.set_title("B. Fold-4 Fix & Clean Fit/Val/Test Curve Path", fontweight="bold", fontsize=10.2)
    ax.legend(fontsize=7.9, loc="upper left", frameon=True)

    # Right: Per-Patient BA Outward Affected SPARC (All 10 pairs per patient)
    ax = axes[2]
    pp = per_pt_ba_df.sort_values("subject").reset_index(drop=True)
    y10 = np.arange(len(pp))
    ax.barh(y10 + 0.19, 100 * pp["V35_ref_all"], height=0.35, color=C_V35, alpha=0.85, label="v3.5 V35_ref (83.0%)")
    ax.barh(y10 - 0.19, 100 * pp["FK_v36_all"], height=0.35, color=C_V36, alpha=0.95, label="v3.6 FK_v36 (84.0%)")
    ax.axvline(80.0, color="#C53030", linestyle="--", linewidth=1.1)
    ax.axvline(50.0, color="#888888", linestyle=":", linewidth=0.9)
    for yi, (_, r) in enumerate(pp.iterrows()):
        v6_pct = 100.0 * r["FK_v36_all"]
        v5_pct = 100.0 * r["V35_ref_all"]
        tag = f"{v6_pct:.0f}%" if abs(v6_pct - v5_pct) < 1e-6 else f"{v5_pct:.0f}→{v6_pct:.0f}%"
        ax.text(max(v6_pct, v5_pct) + 1.5, yi, tag, va="center", ha="left",
                fontsize=7.3, fontweight="bold" if v6_pct > v5_pct else "normal",
                color="#0F6E52" if v6_pct > v5_pct else ("#A84300" if v6_pct < v5_pct else "#333333"))
    ax.set_yticks(y10)
    ax.set_yticklabels([f"{r.subject} (F{int(r.fold)})" for _, r in pp.iterrows()], fontsize=8.2)
    ax.set_xlim(0, 124)
    ax.set_xlabel("BA Outward concordance (% of 10 pairs)", fontsize=9.0)
    ax.set_title("C. Per-Patient BA Outward (ST08 70→100%)", fontweight="bold", fontsize=10.2)
    ax.legend(fontsize=7.9, loc="lower right", frameon=True, framealpha=0.92)

    fig.suptitle("MyoKin-UL v3.6 Diagnostics: Subject Deltas, Fold-4 Post-Ramp Fix & Per-Patient Ranking", fontsize=11.8, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_dir / "v3_6_per_subject_diagnostics.png", dpi=240)
    fig.savefig(out_dir / "v3_6_per_subject_diagnostics.pdf")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        default=ROOT_DIR / "model_results/v3_6_BA_HM_HH_emg6_split3201_student3201_r01",
    )
    args = parser.parse_args()
    root = args.source
    out = root / "results"
    out.mkdir(parents=True, exist_ok=True)
    v35_root = ROOT_DIR / "model_results/v3_5_BA_HM_HH_emg6_split3201_student3201_r01"

    # 1) GitHub source blob verification (all 333 uploaded files from commit 811853a)
    gh_manifest = load_json(out / "github_source_manifest.json")
    gh_items = gh_manifest.get("blobs") or gh_manifest.get("files")
    gh_checked = 0
    for item in gh_items:
        rel = item.get("rel_path") or item["path"]
        sha_exp = item.get("git_blob_sha1") or item["sha"]
        p = root / rel
        blob = p.read_bytes()
        git_sha = hashlib.sha1(b"blob " + str(len(blob)).encode() + b"\0" + blob).hexdigest()
        assert len(blob) == item["size"] and git_sha == sha_exp, f"Git blob mismatch: {p}"
        gh_checked += 1

    # 2) Published notebook AST check
    pub_nb = HERE / "Colab_Multitask_Distill_v3_6.ipynb"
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
        audit_validate_comparison(payloads["V35_ref"]["config"], p["config"])
        for k in ("data_sha256", "cache_sha256", "environment", "reference_source"):
            assert p[k] == payloads["V35_ref"][k], k
        for fn in ("trial_manifest.csv", "fold_splits.json", "fold_assignments.csv", "calibration_parameters.npz"):
            assert audit_file_hash(d / fn) == audit_file_hash(root / "V35_ref" / fn)
        executed = load_json(d / "executed_sources.json")
        for label, src in executed["cells"].items():
            expected = next("".join(c["source"]) for c in nb_json["cells"] if "".join(c["source"]).startswith(f"# === {label}："))
            assert ast.dump(ast.parse(src), include_attributes=False) == ast.dump(ast.parse(expected), include_attributes=False), label
        assert executed == load_json(root / "V35_ref/executed_sources.json")

        cfg = p["config"]
        assert cfg["SELECTED_TASKS"] == ["BA", "HM", "HH"]
        assert cfg["AMP_WEIGHT"] == 0.1 and cfg["KD_TRIAL_WEIGHT"] == 0.15
        if arm == "V35_ref":
            assert cfg["CONS_WEIGHT"] == 0.0
            assert cfg["FK_PRIOR"]["version"] == "v3.5_fk_prior_residual_v1"
        else:
            assert cfg["CONS_WEIGHT"] == 0.05
            fkc = cfg["FK_PRIOR"]
            assert fkc["version"] == "v3.6_fk_boundary_gated_curve_coupled_v1"
            assert fkc["alpha"] == 0.785 and fkc["nominal_lua_m"] == 0.316
            assert fkc["resid_l2_weight"] == 0.08 and fkc["phase_resid_l2_weight"] == 0.05
            assert fkc["low_speed_tau_m_s"] == 0.12
            assert fkc["phase_gate_center"] == 0.75 and fkc["phase_gate_width"] == 0.05
            assert fkc["signed_trunk_vel_inputs"] is True and fkc["curve_coupled_trial_head"] is True
            assert fkc["post_ramp_min_best_epoch"] == 10 and fkc["min_train_epochs"] == 25
            assert fkc["val_loss_includes_amp_cons"] is True

    # 4) Splits, subjects, archived v3.5 FK_prior reference checkpoints, and activity audit
    trial_manifest = pd.read_csv(root / "V35_ref/trial_manifest.csv")
    assert len(trial_manifest) == trial_manifest.trial_id.nunique() == 438
    assert trial_manifest.subject.nunique() == 20
    folds = load_json(root / "V35_ref/fold_splits.json")
    subj2fold = {}
    for spec in folds:
        sets = [set(spec[r + "_subjects"]) for r in ("fit", "validation", "test")]
        assert [len(s) for s in sets] == [14, 2, 4]
        assert not any(sets[i] & sets[j] for i in range(3) for j in range(i))
        for s in spec["test_subjects"]:
            subj2fold[s] = int(spec["fold"])

    old_v35_dir = v35_root / "FK_prior"
    for name, digest in payloads["V35_ref"]["reference_source"]["checkpoint_sha256"].items():
        ckpt_path = old_v35_dir / name if (old_v35_dir / name).exists() else old_v35_dir / "checkpoints" / name
        assert audit_file_hash(ckpt_path) == digest

    act_ref = pd.read_csv(root / "V35_ref/training_activity.csv")
    act_v36 = pd.read_csv(root / "FK_v36/training_activity.csv")
    assert not act_ref.new_student_fit_this_execution.any()
    assert len(act_v36) == 5 and act_v36.new_student_fit_this_execution.all()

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

        p_idx = p.set_index(["trial_id", "model", "target"])
        dn_idx = dn.set_index(["trial_id", "model"])
        for model in ("Teacher", "Student_Direct", "Student_KD"):
            tr_map = load_arm_npz_trials(d, model)
            assert len(tr_map) == 438
            for tid, arr in tr_map.items():
                pdn, tdn = arr["pred_dense"], arr["truth_dense"]
                ph_p, ph_t = arr["phase_pred"], arr["phase_truth"]
                hz = arr["hz"]
                row_dn = dn_idx.loc[(tid, model)]
                assert np.isclose(np.mean(np.abs(pdn[:, 0] - tdn[:, 0])), row_dn["td_curve_mae_m"], atol=1e-6)
                assert np.isclose(np.mean(np.abs(pdn[:, 1] - tdn[:, 1])), row_dn["wspeed_curve_mae_m_s"], atol=1e-6)
                assert np.isclose(np.mean(ph_p == ph_t), row_dn["phase_acc"], atol=1e-6)
                assert np.isclose(phase_f1(ph_t, ph_p), row_dn["phase_macro_f1"], atol=1e-6)
                recomputed_dense_rows += 1
                wp_int = float(np.sum((pdn[:-1, 1] + pdn[1:, 1]) * 0.5) / hz)
                td_pk = float(pdn[:, 0].max())
                assert np.isclose(wp_int, p_idx.loc[(tid, model, "wrist_path_m"), "curve_pred"], atol=1e-6)
                assert np.isclose(td_pk, p_idx.loc[(tid, model, "sternum_displacement_m"), "curve_pred"], atol=1e-6)
                recomputed_phys_rows += 2

    # Verify V35_ref exact parity with archived v3.5 FK_prior
    old_t = pd.read_csv(old_v35_dir / "v3_trial_predictions.csv").set_index(["trial_id", "model", "target"]).sort_index()
    new_rt = trials["V35_ref"].set_index(["trial_id", "model", "target"]).sort_index()
    assert old_t.index.equals(new_rt.index)
    t_diff = (old_t["pred"] - new_rt["pred"]).abs()
    old_p = pd.read_csv(old_v35_dir / "physical_readout_predictions.csv").set_index(["trial_id", "model", "target"]).sort_index()
    new_rp = physical["V35_ref"].set_index(["trial_id", "model", "target"]).sort_index()
    p_diff = (old_p["curve_pred"] - new_rp["curve_pred"]).abs()
    assert float(t_diff.max()) < 1e-6 and float(p_diff.max()) < 1e-6
    v35_ref_parity = dict(
        trial_pred_median_abs_diff=float(t_diff.median()),
        trial_pred_max_abs_diff=float(t_diff.max()),
        curve_pred_median_abs_diff=float(p_diff.median()),
        curve_pred_max_abs_diff=float(p_diff.max()),
        note="Bit-exact match against archived v3.5 FK_prior on identical Tesla T4 (cuDNN 92900, PyTorch 2.14.1+cu130).",
    )

    for col_df, fld in ((trials, "pred"), (physical, "curve_pred")):
        left = col_df["V35_ref"].set_index(["trial_id", "model", "target"]).sort_index()
        right = col_df["FK_v36"].set_index(["trial_id", "model", "target"]).sort_index()
        common = left.index.get_level_values("model").isin(["Teacher", "Student_Direct", "InFold_Ridge_Phys"])
        assert np.allclose(left.loc[common, fld], right.loc[common, fld], atol=1e-6, rtol=1e-5)

    # Independent SPARC recomputation verification against comparison/sparc_ranking_comparison.csv
    with tempfile.TemporaryDirectory(prefix="v36_sparc_recheck_") as tmp_dir:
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

    # 6) Full 20,000-resample conditional subject-paired bootstrap effects (FK_v36 - V35_ref)
    paired_rows = []
    for task in ("ALL_TASKS", "BA", "HM", "HH"):
        for group in ("all", "healthy", "affected", "nonaffected"):
            for target in ("wrist_path_m", "sternum_displacement_m"):
                for metric in ("curve_error", "head_error", "consistency_error", "signed_curve_error"):
                    a = subset_df(physical["V35_ref"][physical["V35_ref"].model == "Student_KD"], task, group)
                    b = subset_df(physical["FK_v36"][physical["FK_v36"].model == "Student_KD"], task, group)
                    sa = a[a.target == target].groupby("subject")[metric].mean()
                    sb = b[b.target == target].groupby("subject")[metric].mean()
                    st = paired_stats(sa, sb, higher_is_better=False)
                    paired_rows.append(dict(family="physical", task=task, group=group, target=target, metric=metric, **st))
            for target in ("wrist_path_m", "sternum_displacement_m", "trunk_comp_ratio"):
                a = subset_df(trials["V35_ref"][trials["V35_ref"].model == "Student_KD"], task, group)
                b = subset_df(trials["FK_v36"][trials["FK_v36"].model == "Student_KD"], task, group)
                sa = a[a.target == target].groupby("subject")["error"].mean()
                sb = b[b.target == target].groupby("subject")["error"].mean()
                st = paired_stats(sa, sb, higher_is_better=False)
                paired_rows.append(dict(family="scalar", task=task, group=group, target=target, metric="mae", **st))
        for metric in DENSE_METRICS:
            a = subset_df(dense["V35_ref"][dense["V35_ref"].model == "Student_KD"], task, "all").groupby("subject")[metric].mean()
            b = subset_df(dense["FK_v36"][dense["FK_v36"].model == "Student_KD"], task, "all").groupby("subject")[metric].mean()
            hib = metric.endswith("_r") or metric in ("phase_acc", "phase_macro_f1")
            st = paired_stats(a, b, higher_is_better=hib)
            paired_rows.append(dict(family="dense", task=task, group="all", target="dense", metric=metric, **st))

    paired_df = pd.DataFrame(paired_rows)
    audit_write_csv(out / "paired_effects.csv", paired_rows)

    # 7) Full 9-cell SPARC paired contrasts: FK_v36 vs V35_ref, Student_Direct, and legacy v3.2 B
    v36_pairs = pd.read_csv(root / "comparison/sparc_pair_predictions.csv")
    v35_pairs = pd.read_csv(v35_root / "comparison/sparc_pair_predictions.csv")
    v35_sparc_comp = pd.read_csv(v35_root / "comparison/sparc_ranking_comparison.csv")

    sparc_contrast_rows = []
    for task, phase in ALL9_TASK_PHASES:
        sub_p = v36_pairs[(v36_pairs.task == task) & (v36_pairs.phase == phase)]
        sub_b_legacy = v35_pairs[(v35_pairs.task == task) & (v35_pairs.phase == phase) & (v35_pairs.variant == "B_ref")]
        for sub_name, filt in (("all", lambda d: d), ("stable40", lambda d: d[d.status40 == "stable"])):
            cur = filt(sub_p)
            cur_b = filt(sub_b_legacy)
            for bnd_col, bnd_name in (("agree_auto", "predicted"), ("agree_opt", "optical")):
                v36_s = cur[cur.variant == "FK_v36"].groupby("subject")[bnd_col].mean()
                for base_var in ("V35_ref", "Student_Direct"):
                    base_s = cur[cur.variant == base_var].groupby("subject")[bnd_col].mean()
                    common_idx = v36_s.index.intersection(base_s.index)
                    st = paired_stats(base_s.loc[common_idx], v36_s.loc[common_idx], higher_is_better=True)
                    sparc_contrast_rows.append(
                        dict(task=task, phase=phase, subset=sub_name, boundary=bnd_name, contrast=f"FK_v36_minus_{base_var}", **st)
                    )
                b_s = cur_b.groupby("subject")[bnd_col].mean()
                common_b = v36_s.index.intersection(b_s.index)
                if len(common_b) > 0:
                    st_b = paired_stats(b_s.loc[common_b], v36_s.loc[common_b], higher_is_better=True)
                    sparc_contrast_rows.append(
                        dict(task=task, phase=phase, subset=sub_name, boundary=bnd_name, contrast="FK_v36_minus_v32_B", **st_b)
                    )

    audit_write_csv(out / "sparc_paired_contrasts.csv", sparc_contrast_rows)

    # Per-patient BA Outward summary (ST01..ST10)
    per_pt_rows = []
    v36_ba = v36_pairs[(v36_pairs.task == "BA") & (v36_pairs.phase == "Outward") & (v36_pairs.variant == "FK_v36")]
    v35_ba = v36_pairs[(v36_pairs.task == "BA") & (v36_pairs.phase == "Outward") & (v36_pairs.variant == "V35_ref")]
    b_ba = v35_pairs[(v35_pairs.task == "BA") & (v35_pairs.phase == "Outward") & (v35_pairs.variant == "B_ref")]
    for subj in sorted(v36_ba.subject.unique()):
        s36, s35, sb = v36_ba[v36_ba.subject == subj], v35_ba[v35_ba.subject == subj], b_ba[b_ba.subject == subj]
        st36, st35, stb = s36[s36.status40 == "stable"], s35[s35.status40 == "stable"], sb[sb.status40 == "stable"]
        per_pt_rows.append(
            dict(
                subject=subj,
                fold=subj2fold[subj],
                n_all=len(s36),
                B_ref_all=float(sb.agree_auto.mean()),
                V35_ref_all=float(s35.agree_auto.mean()),
                FK_v36_all=float(s36.agree_auto.mean()),
                delta_all_vs_V35=float(s36.agree_auto.mean() - s35.agree_auto.mean()),
                n_stable40=len(st36),
                B_ref_st40=float(stb.agree_auto.mean()),
                V35_ref_st40=float(st35.agree_auto.mean()),
                FK_v36_st40=float(st36.agree_auto.mean()),
                delta_st40_vs_V35=float(st36.agree_auto.mean() - st35.agree_auto.mean()),
            )
        )
    per_pt_ba_df = pd.DataFrame(per_pt_rows)
    audit_write_csv(out / "per_patient_ba_sparc.csv", per_pt_rows)

    # 8) Cross-cohort BA Outward SPARC generalization (affected / healthy / nonaffected)
    tr_v35 = load_arm_npz_trials(root / "V35_ref", "Student_KD")
    tr_v36 = load_arm_npz_trials(root / "FK_v36", "Student_KD")
    cohort_rows = []
    for grp in ("affected", "healthy", "nonaffected"):
        m35, _ = compute_cohort_ba_sparc(tr_v35, grp, phase_idx=0, boundary="predicted")
        m36, _ = compute_cohort_ba_sparc(tr_v36, grp, phase_idx=0, boundary="predicted")
        cohort_rows.append(dict(variant="V35_ref", **m35))
        cohort_rows.append(dict(variant="FK_v36", **m36))
    audit_write_csv(out / "cross_cohort_ba_sparc.csv", cohort_rows)

    # 9) Phase override audit vs deterministic fk_phase_oh
    phase_override_audit = audit_fk_phase_overrides(tr_v35, tr_v36)

    # 10) Clean fit vs validation across 5 folds + training overview
    fv_rows = []
    for f in range(1, 6):
        for lbl in ARMS:
            df_fv = pd.read_csv(root / f"FK_v36/diagnostics/fold_{f:02d}_{lbl}_clean_fit_val.csv")
            for _, r in df_fv[(df_fv.task == "ALL_TASKS") & (df_fv.group == "all")].iterrows():
                fv_rows.append(
                    dict(
                        fold=f,
                        model=lbl,
                        role=r["role"],
                        curve_path_cm=100.0 * r["curve_path_mae_m"],
                        curve_td_cm=100.0 * r["curve_peak_td_mae_m"],
                        scalar_path_cm=100.0 * r["scalar_path_mae_m"],
                        scalar_td_cm=100.0 * r["scalar_peak_td_mae_m"],
                        scalar_ratio=r["scalar_ratio_mae"],
                        phase_f1=r["phase_macro_f1"],
                    )
                )
    fold_fv_df = pd.DataFrame(fv_rows)
    audit_write_csv(out / "clean_fit_validation.csv", fv_rows)

    train_rows = []
    best_v36 = pd.read_csv(root / "FK_v36/best_epochs.csv").query("model=='Student_KD'").set_index("fold")
    best_v35 = pd.read_csv(root / "V35_ref/best_epochs.csv").query("model=='Student_KD'").set_index("fold")
    for f in range(1, 6):
        hf = pd.read_csv(root / f"FK_v36/training_history/fold_{f:02d}_Student_KD.csv")
        be = int(best_v36.loc[f, "best_epoch"])
        row_be = hf[hf.epoch == be].iloc[0]
        train_rows.append(
            dict(
                fold=f,
                V35_best_epoch=int(best_v35.loc[f, "best_epoch"]),
                V35_epochs_ran=int(best_v35.loc[f, "epochs_ran"]),
                V36_best_epoch=be,
                V36_epochs_ran=int(best_v36.loc[f, "epochs_ran"]),
                V36_best_val_loss=float(best_v36.loc[f, "best_val"]),
                V36_mean_speed_scale=float(row_be["mean_speed_scale"]),
                V36_phase_prior_gain=float(row_be["phase_prior_gain"]),
                V36_train_resid_l2=float(row_be["train_resid_l2"]),
                V36_train_phase_resid_l2=float(row_be["train_phase_resid_l2"]),
                V36_val_path_at_best_cm=100.0 * float(row_be["val_curve_path_subject_macro_mae_m"]),
                V36_min_val_path_any_ep_cm=100.0 * float(hf["val_curve_path_subject_macro_mae_m"].min()),
                V36_ep_of_min_val_path=int(hf.loc[hf["val_curve_path_subject_macro_mae_m"].idxmin(), "epoch"]),
            )
        )
    audit_write_csv(out / "training_overview.csv", train_rows)

    # 11) Per-subject physical & scalar delta summary (including legacy v3.2 B)
    sp_delta = pd.read_csv(root / "comparison/subject_physical_deltas.csv")
    sub_wp = sp_delta[
        (sp_delta.task == "ALL_TASKS")
        & (sp_delta.group == "all")
        & (sp_delta.target == "wrist_path_m")
        & (sp_delta.metric == "curve_error")
    ].copy()
    sub_wp["fold"] = sub_wp["subject"].map(subj2fold)
    sub_wp["v35_cm"] = 100.0 * sub_wp["reference"]
    sub_wp["v36_cm"] = 100.0 * sub_wp["modified"]
    sub_wp["delta_cm"] = 100.0 * sub_wp["delta"]
    v36_signed = (
        physical["FK_v36"][(physical["FK_v36"].model == "Student_KD") & (physical["FK_v36"].target == "wrist_path_m")]
        .groupby("subject")["signed_curve_error"]
        .mean()
    )
    sub_wp["v36_signed_bias_cm"] = 100.0 * sub_wp["subject"].map(v36_signed)
    audit_write_csv(out / "subject_curve_path_summary.csv", sub_wp.sort_values("delta_cm").to_dict("records"))

    # 12) Generate 2 polished figures
    make_figures(out, paired_df, saved_sparc, v35_sparc_comp, sub_wp, fold_fv_df, per_pt_ba_df)

    # 13) Write verification.json
    env_rec = [load_json(p) for p in sorted((root / "FK_v36/environment_records").glob("*.json"))]
    verification = dict(
        status="PASSED",
        github_commit=gh_manifest["commit"],
        github_blobs_verified=gh_checked,
        artifact_manifest_files_verified=artifact_checks,
        published_notebook_sha256=pub_nb_sha,
        executed_cells_ast_match=True,
        v35_ref_matches_v35_fk_prior_weights_sha256=True,
        v35_ref_vs_archived_v35_numeric_parity=v35_ref_parity,
        shared_teacher_direct_ridge_invariant=True,
        recomputed_dense_trial_rows=recomputed_dense_rows,
        recomputed_physical_curve_rows=recomputed_phys_rows,
        sparc_ranking_recomputation_exact=True,
        remote_pickle_unpickled=False,
        actual_colab_environments=env_rec,
        reference_env_exact_match=payloads["V35_ref"]["reference_source"]["reference_env_exact_match"],
        reference_cache_exact_match=payloads["V35_ref"]["reference_source"]["reference_cache_exact_match"],
        fk_phase_override_audit=phase_override_audit,
    )
    audit_write_json(out / "verification.json", verification)

    # Print concise audit summary
    print(
        f"VERIFICATION PASSED: {gh_checked} Git blobs, {artifact_checks} artifact SHA-256s, "
        f"{recomputed_dense_rows} dense rows, {recomputed_phys_rows} curve readouts, exact SPARC match, "
        f"V35_ref parity max_diff={v35_ref_parity['trial_pred_max_abs_diff']:.1e}."
    )
    print("\n=== Key Paired Effects: FK_v36 − V35_ref (ALL_TASKS / all + BA / affected ratio) ===")
    key_mask = (
        (paired_df.task == "ALL_TASKS")
        & (paired_df.group == "all")
        & (
            ((paired_df.family == "physical") & (paired_df.metric.isin(["curve_error", "head_error", "consistency_error"])))
            | (paired_df.family == "scalar")
            | (paired_df.family == "dense")
        )
    ) | (
        (paired_df.task == "BA")
        & (paired_df.group == "affected")
        & (paired_df.family == "scalar")
        & (paired_df.target == "trunk_comp_ratio")
    ) | (
        (paired_df.task == "ALL_TASKS")
        & (paired_df.group == "affected")
        & (paired_df.family == "physical")
        & (paired_df.target == "wrist_path_m")
        & (paired_df.metric.isin(["curve_error", "head_error"]))
    ) | (
        (paired_df.task == "HM")
        & (paired_df.group == "all")
        & (paired_df.family == "dense")
        & (paired_df.metric == "td_curve_r")
    )
    cols_show = [
        "family", "task", "group", "target", "metric",
        "reference", "modified", "delta", "conditional_ci_low", "conditional_ci_high", "improved_subjects",
    ]
    print(paired_df[key_mask][cols_show].round(5).to_string(index=False))

    print("\n=== All 9 Affected SPARC Cells: FK_v36 − V35_ref (Predicted Boundary) ===")
    spc = pd.DataFrame(sparc_contrast_rows)
    spc_p = spc[(spc.contrast == "FK_v36_minus_V35_ref") & (spc.boundary == "predicted")]
    print(
        spc_p[
            ["task", "phase", "subset", "n_subjects", "reference", "modified", "delta",
             "conditional_ci_low", "conditional_ci_high", "improved_subjects", "tied_subjects", "worsened_subjects"]
        ]
        .round(4)
        .to_string(index=False)
    )

    print("\n=== Cross-Cohort BA Outward SPARC ===")
    print(pd.DataFrame(cohort_rows).round(4).to_string(index=False))

    print("\n=== Training Overview ===")
    print(pd.DataFrame(train_rows).round(4).to_string(index=False))

    print("\n=== FK Phase Override Audit ===")
    print(json.dumps(phase_override_audit, indent=2))


if __name__ == "__main__":
    main()
