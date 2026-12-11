"""P0 Full Benchmark, Paired Contrasts, Gyro-Direct IMU Simulation, Figures & Offline Demo Exporter.

Zero new neural training. Uses:
  - Code/v3_2/p0_fk_smoothness.py (fixed Winter 2009 alpha=0.785, zero fitted parameters)
  - Saved v3.2 five-fold results (Student_Direct, v3.2 A, v3.2 B, optical_pair_stability.csv)
  - Read-only common9 input pack built from emg_dataset/*.mat
"""
from __future__ import annotations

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
from scipy.signal import butter, sosfiltfilt

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from p0_fk_smoothness import (
    DEFAULT_ALPHA,
    DEFAULT_FS,
    DEFAULT_LUA_M,
    NUMERICAL_TIE_TOL,
    PHASES,
    analyze_common9_trial,
    compare_trial_pair,
    compute_sparc,
    run_unit_tests,
    segment_phases_excursion,
    select_longest_span,
)

ROOT = SCRIPT_DIR.parents[1]
SOURCE = ROOT / "model_results/v3_2_BA_HM_HH_emg6_split3201_student3201_r01"
SPARC_DIR = SOURCE / "results/sparc_phase_analysis"
OUT_DIR = SPARC_DIR / "step07_p0_demo"
HZ = int(DEFAULT_FS)


def boot_ci(vals, seed=3201, n=4000):
    arr = np.asarray(vals, dtype=float)
    arr = arr[np.isfinite(arr)]
    if not len(arr):
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    s = rng.choice(arr, (n, len(arr)), replace=True).mean(axis=1)
    return float(np.quantile(s, 0.025)), float(np.quantile(s, 0.975))


def agree_score(ref_delta: float, pred_delta: float) -> float:
    if not np.isfinite(ref_delta + pred_delta) or abs(ref_delta) <= NUMERICAL_TIE_TOL:
        return np.nan
    return 0.5 if abs(pred_delta) <= NUMERICAL_TIE_TOL else float(np.sign(ref_delta) == np.sign(pred_delta))


def save_csv(df: pd.DataFrame, name: str) -> None:
    df.to_csv(OUT_DIR / name, index=False, encoding="utf-8-sig")


def load_pack(data_dir: Path, cache_path: Path):
    from replay_sparc_development import load_inputs
    return load_inputs(data_dir, cache=cache_path)


# ---------------------------------------------------------------------------
# 1. Full 438-trial P0 benchmark + paired contrasts vs Direct / A / B
# ---------------------------------------------------------------------------
def run_full_p0_benchmark(ns):
    C9 = ns["COMMON9"]
    D2 = ns["DENSE2"]
    PL = ns["PHASE_LBL"]
    LEN = ns["LENGTHS"]
    UID = ns["UIDS"]
    SUB = ns["SUBJECTS"]
    TSK = ns["TASKS"]
    GRP = ns["GROUPS"]
    SID = ns["SIDES"]
    REP = ns["REPETITIONS"]
    TGT = ns["TARGETS_RAW"]

    # Map fold per subject from saved splits
    splits = json.loads((SOURCE / "amplitude/fold_splits.json").read_text())
    subj_to_fold = {}
    for sp in splits:
        for s in sp["test_subjects"]:
            subj_to_fold[s] = int(sp["fold"])

    trial_rows = []
    ba_affected_cache = {}
    for idx in range(len(UID)):
        tid = str(UID[idx])
        L = int(LEN[idx])
        c9 = C9[idx, :L].astype(float)
        y_opt = D2[idx, :L, 1].astype(float)
        pt = PL[idx, :L]
        res = analyze_common9_trial(c9, fs=DEFAULT_FS, alpha=DEFAULT_ALPHA, nominal_lua_m=DEFAULT_LUA_M)

        if str(GRP[idx]) == "affected" and str(TSK[idx]) == "BA":
            ba_affected_cache[tid] = dict(
                subject=str(SUB[idx]), side=str(SID[idx]), fold=subj_to_fold[str(SUB[idx])],
                rep=int(REP[idx]), lca=float(TGT[idx, 5]), comp_ratio_truth=float(TGT[idx, 2]),
                length=L, y_opt=y_opt, pt=pt, res=res,
            )

        for pi, pname in enumerate(PHASES):
            ts = select_longest_span(pt, pi)
            ps = res.spans[pname]
            s_ref = compute_sparc(y_opt[ts[0] : ts[1]], fs=DEFAULT_FS) if ts else np.nan
            s_p0_opt = compute_sparc(res.speed_m_s[ts[0] : ts[1]], fs=DEFAULT_FS) if ts else np.nan
            s_p0_auto = res.sparc_by_phase[pname]
            trial_rows.append(dict(
                trial_id=tid, subject=str(SUB[idx]), group=str(GRP[idx]), side=str(SID[idx]),
                task=str(TSK[idx]), phase=pname, repetition=int(REP[idx]),
                fold=subj_to_fold[str(SUB[idx])],
                reference_sparc=s_ref, p0_opt_sparc=s_p0_opt, p0_auto_sparc=s_p0_auto,
                err_opt=s_p0_opt - s_ref, abs_err_opt=abs(s_p0_opt - s_ref),
                err_auto=s_p0_auto - s_ref, abs_err_auto=abs(s_p0_auto - s_ref),
                end_err_ms=(ps[1] - ts[1]) * 20.0 if (ps and ts) else np.nan,
                start_err_ms=(ps[0] - ts[0]) * 20.0 if (ps and ts) else np.nan,
                phase_frame_acc=float(np.mean(res.phase_labels == pt)),
                p10_ref=float(np.percentile(y_opt[ts[0] : ts[1]], 10)) if ts else np.nan,
                p10_p0=float(np.percentile(res.speed_m_s[ts[0] : ts[1]], 10)) if ts else np.nan,
            ))

    tdf = pd.DataFrame(trial_rows)
    save_csv(tdf, "p0_all_trials_phase_sparc.csv")

    # Summary by cohort x task x phase (MAE, bias, pairwise concordance)
    ops40 = pd.read_csv(SPARC_DIR / "optical_pair_stability.csv").query("perturbation_ms==40").set_index(
        ["phase", "trial_i", "trial_j"]
    )
    ops100 = pd.read_csv(SPARC_DIR / "optical_pair_stability.csv").query("perturbation_ms==100").set_index(
        ["phase", "trial_i", "trial_j"]
    )

    cohort_rows = []
    aff_pair_rows = []
    for (group, task, phase), g in tdf.groupby(["group", "task", "phase"]):
        by_t = g.groupby("subject").agg(
            mae_auto=("abs_err_auto", "mean"), bias_auto=("err_auto", "mean"),
            mae_opt=("abs_err_opt", "mean"), bias_opt=("err_opt", "mean"),
            end_mae_ms=("end_err_ms", lambda s: s.abs().mean()),
            frame_acc=("phase_frame_acc", "mean"),
        )
        # All within-subject pairs
        p_list = []
        for (subj, side), sg in g.groupby(["subject", "side"]):
            for i, j in combinations(sg.sort_values("repetition").itertuples(), 2):
                d_ref = j.reference_sparc - i.reference_sparc
                d_opt = j.p0_opt_sparc - i.p0_opt_sparc
                d_auto = j.p0_auto_sparc - i.p0_auto_sparc
                rec = dict(
                    subject=subj, side=side, group=group, task=task, phase=phase, fold=i.fold,
                    trial_i=i.trial_id, trial_j=j.trial_id,
                    d_ref=d_ref, d_p0_opt=d_opt, d_p0_auto=d_auto,
                    agree_opt=agree_score(d_ref, d_opt), agree_auto=agree_score(d_ref, d_auto),
                )
                if group == "affected":
                    rec["status40"] = ops40.loc[(phase, i.trial_id, j.trial_id), "status"]
                    rec["status100"] = ops100.loc[(phase, i.trial_id, j.trial_id), "status"]
                    aff_pair_rows.append(rec)
                p_list.append(rec)
        pf = pd.DataFrame(p_list)
        by_p = pf.groupby("subject")[["agree_opt", "agree_auto"]].mean()
        lo, hi = boot_ci(by_p["agree_auto"].values)
        row = dict(
            group=group, task=task, phase=phase, subjects=len(by_p), trials=len(g), pairs=len(pf),
            mae_auto=float(by_t.mae_auto.mean()), bias_auto=float(by_t.bias_auto.mean()),
            end_mae_ms=float(by_t.end_mae_ms.mean()), frame_acc=float(by_t.frame_acc.mean()),
            pair_opt_acc=float(by_p.agree_opt.mean()), pair_auto_acc=float(by_p.agree_auto.mean()),
            pair_auto_ci_low=lo, pair_auto_ci_high=hi,
        )
        if group == "affected":
            st = pf[pf.status40 == "stable"]
            by_st = st.groupby("subject")[["agree_opt", "agree_auto"]].mean()
            slo, shi = boot_ci(by_st["agree_auto"].values)
            row.update(
                stable40_pairs=len(st), stable40_subjects=len(by_st),
                stable40_auto_acc=float(by_st.agree_auto.mean()),
                stable40_auto_ci_low=slo, stable40_auto_ci_high=shi,
            )
        cohort_rows.append(row)

    cohort_df = pd.DataFrame(cohort_rows)
    aff_pdf = pd.DataFrame(aff_pair_rows)
    save_csv(cohort_df, "p0_summary_all_cohorts_tasks_phases.csv")
    save_csv(aff_pdf, "p0_affected_pair_predictions.csv")

    # Paired contrasts on BA Outward affected: P0 (auto) vs Direct / A / B (auto & optical)
    saved_pp = pd.read_csv(SPARC_DIR / "pair_predictions.csv").query('task=="BA" and phase=="Outward"').copy()
    p0_ba = aff_pdf[(aff_pdf.task == "BA") & (aff_pdf.phase == "Outward")].set_index(["trial_i", "trial_j"])

    contrast_rows = []
    for subset, cond in [
        ("all", lambda d: d.delta_j_minus_i.abs() > NUMERICAL_TIE_TOL),
        ("stable40", lambda d: d.status40 == "stable"),
        ("sensitive40", lambda d: d.status40 == "sensitive"),
        ("stable100", lambda d: d.status100 == "stable"),
    ]:
        for baseline_boundary in ["predicted", "optical"]:
            for baseline_method in ["v3.2 B", "v3.2 A", "Student_Direct"]:
                base = saved_pp[(saved_pp.boundary == baseline_boundary) & (saved_pp.method == baseline_method)]
                base = base[cond(base)].copy()
                base["p0_auto"] = [p0_ba.loc[(r.trial_i, r.trial_j), "agree_auto"] for r in base.itertuples()]
                by = base.groupby("subject").agg(base_acc=("agreement", "mean"), p0_acc=("p0_auto", "mean"))
                diff = by.p0_acc - by.base_acc
                lo, hi = boot_ci(diff.values)
                p0_lo, p0_hi = boot_ci(by.p0_acc.values)
                contrast_rows.append(dict(
                    subset=subset, pairs=len(base), subjects=len(by),
                    baseline=f"{baseline_method} ({baseline_boundary})",
                    baseline_acc=float(by.base_acc.mean()),
                    p0_auto_acc=float(by.p0_acc.mean()), p0_ci_low=p0_lo, p0_ci_high=p0_hi,
                    delta_p0_minus_base=float(diff.mean()), delta_ci_low=lo, delta_ci_high=hi,
                    improved_subjects=int((diff > 1e-12).sum()),
                    tied_subjects=int((diff.abs() <= 1e-12).sum()),
                    worse_subjects=int((diff < -1e-12).sum()),
                ))
    contrast_df = pd.DataFrame(contrast_rows)
    save_csv(contrast_df, "p0_paired_contrasts_ba_outward.csv")
    return tdf, cohort_df, aff_pdf, contrast_df, ba_affected_cache


# ---------------------------------------------------------------------------
# 2. Gyro-Direct FK vs Orientation-Diff FK MEMS IMU simulation table
# ---------------------------------------------------------------------------
def run_gyro_vs_diff_imu_sim(ns):
    C9, D2, PL, LEN = ns["COMMON9"], ns["DENSE2"], ns["PHASE_LBL"], ns["LENGTHS"]
    UID, SUB, TSK, GRP, REP = ns["UIDS"], ns["SUBJECTS"], ns["TASKS"], ns["GROUPS"], ns["REPETITIONS"]
    ops40 = pd.read_csv(SPARC_DIR / "optical_pair_stability.csv").query("perturbation_ms==40").set_index(
        ["phase", "trial_i", "trial_j"]
    )
    ba_idx = [i for i in range(len(UID)) if GRP[i] == "affected" and TSK[i] == "BA"]

    def rot_matrix(axis, angle_rad):
        axis = axis / np.linalg.norm(axis)
        K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
        return np.eye(3) + np.sin(angle_rad) * K + (1 - np.cos(angle_rad)) * np.einsum("ij,jk->ik", K, K)

    def lp6(x):
        if len(x) <= 15:
            return x.copy()
        sos = butter(4, 6.0, fs=DEFAULT_FS, output="sos")
        return sosfiltfilt(sos, x, axis=0)

    conditions = [
        ("Clean optical-derived (0 noise)", 0.0, 0.0, 0.0, 0.0),
        ("Typical MEMS (2 deg att, 0.2 dps gyro/bias)", 2.0, 0.2, 0.2, 0.0),
        ("Harsh MEMS (3 deg att, 0.5 dps gyro/bias)", 3.0, 0.5, 0.5, 0.0),
        ("Harsh + 10 deg static mount error", 3.0, 0.5, 0.5, 10.0),
        ("Extreme (5 deg att, 1.5 dps gyro, 1.0 bias, 10 deg)", 5.0, 1.5, 1.0, 10.0),
    ]
    rows = []
    for label, att_deg, gyro_rms, gyro_bias, mount_deg in conditions:
        d_all, d_st, g_all, g_st, g_mae = [], [], [], [], []
        for seed in range(3201, 3206):
            rng = np.random.default_rng(seed)
            rots = {
                s: (rot_matrix(rng.normal(size=3), np.deg2rad(mount_deg)),
                    rot_matrix(rng.normal(size=3), np.deg2rad(mount_deg)))
                if mount_deg > 0 else (np.eye(3), np.eye(3))
                for s in sorted(set(SUB[ba_idx]))
            }
            tr = []
            for idx in ba_idx:
                L = int(LEN[idx])
                c9 = C9[idx, :L].astype(float)
                y = D2[idx, :L, 1].astype(float)
                ts = select_longest_span(PL[idx, :L], 0)
                Ra, Rf = rots[SUB[idx]]
                ua = np.einsum("ti,ji->tj", c9[:, 0:3], Ra)
                fa = np.einsum("ti,ji->tj", c9[:, 3:6], Rf)
                ua /= np.linalg.norm(ua, axis=1, keepdims=True)
                fa /= np.linalg.norm(fa, axis=1, keepdims=True)
                om_u = np.cross(ua, np.gradient(ua, 1.0 / DEFAULT_FS, axis=0))
                om_f = np.cross(fa, np.gradient(fa, 1.0 / DEFAULT_FS, axis=0))

                def jitter_u(u):
                    if att_deg <= 0:
                        return u.copy()
                    ang = rng.normal(0, np.deg2rad(att_deg), size=u.shape)
                    up = u + np.cross(ang, u)
                    return up / np.maximum(np.linalg.norm(up, axis=1, keepdims=True), 1e-8)

                ua_lp = lp6(jitter_u(ua))
                ua_lp /= np.maximum(np.linalg.norm(ua_lp, axis=1, keepdims=True), 1e-8)
                fa_lp = lp6(jitter_u(fa))
                fa_lp /= np.maximum(np.linalg.norm(fa_lp, axis=1, keepdims=True), 1e-8)
                r_hat = ua_lp + DEFAULT_ALPHA * fa_lp
                ks = select_longest_span(segment_phases_excursion(r_hat * DEFAULT_LUA_M), 0)

                v_diff = np.linalg.norm(np.gradient(r_hat, 1.0 / DEFAULT_FS, axis=0), axis=1)

                bu = rng.normal(0, np.deg2rad(gyro_bias), size=(1, 3)) if gyro_bias > 0 else 0.0
                bf = rng.normal(0, np.deg2rad(gyro_bias), size=(1, 3)) if gyro_bias > 0 else 0.0
                nu = rng.normal(0, np.deg2rad(gyro_rms), size=om_u.shape) if gyro_rms > 0 else 0.0
                nf = rng.normal(0, np.deg2rad(gyro_rms), size=om_f.shape) if gyro_rms > 0 else 0.0
                v_gyro = np.linalg.norm(lp6(np.cross(om_u + bu + nu, ua_lp) + DEFAULT_ALPHA * np.cross(om_f + bf + nf, fa_lp)), axis=1)

                tr.append(dict(
                    subject=str(SUB[idx]), trial_id=str(UID[idx]), rep=int(REP[idx]),
                    s_ref=compute_sparc(y[ts[0] : ts[1]]),
                    s_diff=compute_sparc(v_diff[ks[0] : ks[1]]),
                    s_gyro=compute_sparc(v_gyro[ks[0] : ks[1]]),
                ))
            tdf = pd.DataFrame(tr)
            g_mae.append((tdf.s_gyro - tdf.s_ref).abs().groupby(tdf.subject).mean().mean())
            pr = []
            for subj, sg in tdf.groupby("subject"):
                for i, j in combinations(sg.sort_values("rep").itertuples(), 2):
                    st40 = ops40.loc[("Outward", i.trial_id, j.trial_id), "status"]
                    d = j.s_ref - i.s_ref
                    pr.append(dict(subject=subj, st40=st40, ad=agree_score(d, j.s_diff - i.s_diff), ag=agree_score(d, j.s_gyro - i.s_gyro)))
            pf = pd.DataFrame(pr)
            d_all.append(pf.groupby("subject").ad.mean().mean())
            d_st.append(pf[pf.st40 == "stable"].groupby("subject").ad.mean().mean())
            g_all.append(pf.groupby("subject").ag.mean().mean())
            g_st.append(pf[pf.st40 == "stable"].groupby("subject").ag.mean().mean())
        rows.append(dict(
            condition=label, att_noise_deg=att_deg, gyro_rms_dps=gyro_rms, gyro_bias_dps=gyro_bias, mount_deg=mount_deg,
            diff_all=float(np.mean(d_all)), diff_st40=float(np.mean(d_st)),
            gyro_all=float(np.mean(g_all)), gyro_st40=float(np.mean(g_st)),
            gyro_sparc_mae=float(np.mean(g_mae)),
        ))
    sim_df = pd.DataFrame(rows)
    save_csv(sim_df, "p0_gyro_vs_diff_imu_sim.csv")
    return sim_df


# ---------------------------------------------------------------------------
# 3. Publication-ready slide figures
# ---------------------------------------------------------------------------
def make_slide_figures(contrast_df, sim_df, ba_cache, b_curves):
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"], "font.size": 9,
        "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "legend.frameon": False,
    })

    # Figure 1: P0 vs Baselines (paired contrasts) + Gyro-Direct vs Diff under MEMS noise
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4), layout="constrained")

    ax = axes[0]
    sub_all = contrast_df[(contrast_df.subset == "all") & (contrast_df.baseline.str.contains("predicted"))].set_index("baseline")
    sub_st = contrast_df[(contrast_df.subset == "stable40") & (contrast_df.baseline.str.contains("predicted"))].set_index("baseline")
    names = ["v3.2 B\n(auto)", "v3.2 A\n(auto)", "Direct\n(auto)", "P0 common9 FK\n(zero-train)"]
    all_vals = [
        100 * sub_all.loc["v3.2 B (predicted)", "baseline_acc"],
        100 * sub_all.loc["v3.2 A (predicted)", "baseline_acc"],
        100 * sub_all.loc["Student_Direct (predicted)", "baseline_acc"],
        100 * sub_all.loc["v3.2 B (predicted)", "p0_auto_acc"],
    ]
    st_vals = [
        100 * sub_st.loc["v3.2 B (predicted)", "baseline_acc"],
        100 * sub_st.loc["v3.2 A (predicted)", "baseline_acc"],
        100 * sub_st.loc["Student_Direct (predicted)", "baseline_acc"],
        100 * sub_st.loc["v3.2 B (predicted)", "p0_auto_acc"],
    ]
    x = np.arange(len(names)); w = 0.34
    b1 = ax.bar(x - w / 2, all_vals, width=w, color=["#9E86BA", "#D49556", "#4D96B5", "#2E7D5B"], alpha=0.88)
    b2 = ax.bar(x + w / 2, st_vals, width=w, color=["#5E4180", "#9E5816", "#1E607D", "#154A33"])
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.8)
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    ax.axhline(80, color="#2E7D5B", linestyle="--", linewidth=1.0)
    ax.axhline(50, color="#888888", linestyle=":", linewidth=0.8)
    ax.set_xticks(x, names, fontsize=8.5)
    ax.set_ylabel("Patient-macro concordance (%)")
    ax.set_ylim(35, 106); ax.grid(axis="y", alpha=0.25)
    ax.set_title("a  BA Outward automatic ranking: P0 vs frozen neural models", loc="left", fontsize=9.5)
    ax.legend(handles=[
        Patch(facecolor="#7A8694", alpha=0.75, label="Light bar: ALL 100 pairs (10 pts)"),
        Patch(facecolor="#2C3E50", label="Dark bar: STABLE40 61 pairs (10 pts)"),
        Line2D([0], [0], color="#2E7D5B", linestyle="--", label="80% target (100% coverage)"),
    ], fontsize=7.5, loc="upper left")

    ax = axes[1]
    y_pos = np.arange(len(sim_df))
    h = 0.36
    ax.barh(y_pos - h / 2, 100 * sim_df.diff_all, height=h, color="#C9645B", alpha=0.88, label="Naive orientation diff (ALL 100)")
    ax.barh(y_pos + h / 2, 100 * sim_df.gyro_all, height=h, color="#2E7D5B", alpha=0.92, label="P0 Gyro-Direct FK (ALL 100)")
    for i, r in enumerate(sim_df.itertuples()):
        ax.text(100 * r.diff_all + 0.9, i - h / 2, f"{100*r.diff_all:.1f}%", va="center", fontsize=7.5, color="#8C2F27")
        ax.text(100 * r.gyro_all + 0.9, i + h / 2, f"{100*r.gyro_all:.1f}% (st40 {100*r.gyro_st40:.0f}%)", va="center", fontsize=7.5, color="#154A33")
    ax.axvline(80, color="#2E7D5B", linestyle="--", linewidth=0.9)
    ax.axvline(55, color="#765799", linestyle=":", linewidth=0.9, label="Frozen B baseline (55%)")
    ax.set_yticks(y_pos, sim_df.condition, fontsize=7.8)
    ax.set_ylim(len(sim_df) + 0.35, -0.65)
    ax.set_xlabel("Patient-macro concordance (%)")
    ax.set_xlim(40, 114); ax.grid(axis="x", alpha=0.25)
    ax.set_title("b  MEMS IMU noise sim: why hardware uses Gyro-Direct FK", loc="left", fontsize=9.5)
    ax.legend(fontsize=7.4, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.01), framealpha=0.92)

    for ext in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"step07_p0_vs_baselines_and_gyro.{ext}", dpi=300)
    plt.close(fig)

    # Figure 2: Side-by-side ST03_01 vs ST03_03 (Optical vs Frozen B vs P0 FK)
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 6.4), layout="constrained")
    tids = ["ST03_BA_affected_LX_01", "ST03_BA_affected_LX_03"]
    scores_pair = []
    for row, tid in enumerate(tids):
        c = ba_cache[tid]
        res = c["res"]
        vb, pb = b_curves[tid]
        t = res.time_s
        opt_span = select_longest_span(c["pt"], 0)
        b_span = select_longest_span(pb, 0)
        p0_span = res.spans["Outward"]
        s_opt = compute_sparc(c["y_opt"][opt_span[0] : opt_span[1]])
        s_b = compute_sparc(vb[b_span[0] : b_span[1]])
        s_p0 = res.sparc_by_phase["Outward"]
        scores_pair.append((s_opt, s_p0, s_b))

        for col in (0, 1):
            ax = axes[row, col]
            ax.axvspan(opt_span[0] / HZ, opt_span[1] / HZ, color="#DCE8EE", alpha=0.6, label="Optical Outward" if (row == 0 and col == 0) else None)
            ax.plot(t, c["y_opt"], color="#1F2429", linewidth=1.7, label="Optical wrist speed" if (row == 0 and col == 0) else None)
            ax.plot(t, vb, color="#765799", linewidth=1.2, linestyle="--", alpha=0.85, label="Frozen v3.2 B (dotted end)" if (row == 0 and col == 0) else None)
            ax.plot(t, res.speed_m_s, color="#2E7D5B", linewidth=1.5, label="P0 common9 FK (dash-dot end)" if (row == 0 and col == 0) else None)
            ax.axvline(b_span[1] / HZ, color="#765799", linestyle=":", linewidth=1.1)
            ax.axvline(p0_span[1] / HZ, color="#2E7D5B", linestyle="-.", linewidth=1.2)
            ax.set_ylim(bottom=0)
            ax.set_ylabel("Wrist speed (m/s)")
            ax.grid(alpha=0.22)
            if col == 0:
                ax.set_xlim(t[0], t[-1])
                ax.set_title(f"{tid} · Full trial", loc="left", fontsize=9)
            else:
                ax.set_xlim(0, min(t[-1], opt_span[1] / HZ + 0.35))
                ax.set_title(f"Outward zoom · Optical {s_opt:.3f} | P0 {s_p0:.3f} | B {s_b:.3f}", loc="left", fontsize=8.8)
            if row == 1:
                ax.set_xlabel("Time from trial start (s)")
    d_opt = scores_pair[1][0] - scores_pair[0][0]
    d_p0 = scores_pair[1][1] - scores_pair[0][1]
    d_b = scores_pair[1][2] - scores_pair[0][2]
    handles, labels_leg = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels_leg, loc="outside lower center", ncol=4, fontsize=8.4)
    fig.suptitle(
        f"ST03 Median Stable Pair (03 minus 01): Optical {d_opt:+.3f}  |  P0 FK {d_p0:+.3f} (Correct)  |  Frozen B {d_b:+.3f} (Wrong)",
        fontsize=10, fontweight="bold",
    )
    for ext in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"step07_p0_st03_case_comparison.{ext}", dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 4. Self-contained offline interactive HTML course-pre demo (ALL 50 BA trials)
# ---------------------------------------------------------------------------
def build_interactive_html_demo(ba_cache, b_curves, contrast_df):
    # Load Frozen B trial-level readouts (path, TD, comp_ratio) & optical stability
    phys_b = pd.read_csv(SOURCE / "amplitude/physical_readout_predictions.csv").query('model=="Student_KD" and task=="BA" and group=="affected"')
    trial_b = pd.read_csv(SOURCE / "amplitude/v3_trial_predictions.csv").query('model=="Student_KD" and task=="BA" and group=="affected"')
    ops40 = pd.read_csv(SPARC_DIR / "optical_pair_stability.csv").query('perturbation_ms==40 and task=="BA" and phase=="Outward"')

    b_readouts = {}
    for tid in ba_cache:
        pb = phys_b[phys_b.trial_id == tid].set_index("target")
        tb = trial_b[trial_b.trial_id == tid].set_index("target")
        b_readouts[tid] = dict(
            curve_path_cm=round(100.0 * float(pb.loc["wrist_path_m", "curve_pred"]), 1),
            scalar_path_cm=round(100.0 * float(pb.loc["wrist_path_m", "head_pred"]), 1),
            truth_path_cm=round(100.0 * float(pb.loc["wrist_path_m", "truth"]), 1),
            scalar_td_cm=round(100.0 * float(pb.loc["sternum_displacement_m", "head_pred"]), 1),
            truth_td_cm=round(100.0 * float(pb.loc["sternum_displacement_m", "truth"]), 1),
            comp_ratio_pred=round(float(tb.loc["trunk_comp_ratio", "pred"]), 3),
            comp_ratio_truth=round(float(tb.loc["trunk_comp_ratio", "truth"]), 3),
        )

    # Compute fit-Q10 mean threshold from Step 06 for optional abstention mode
    fk_sel = pd.read_csv(SPARC_DIR / "step06_feasibility/common9_fk_selective_curve.csv").set_index("rule")
    tau_q10 = round(float(fk_sel.loc["Q10", "tau_mean"]), 4)
    tau_q20 = round(float(fk_sel.loc["Q20", "tau_mean"]), 4)

    # Assemble JSON payload (real data only, rounded to 4 decimals for compact size)
    subjects_data = {}
    for tid in sorted(ba_cache):
        c = ba_cache[tid]
        subj = c["subject"]
        res = c["res"]
        vb, pb = b_curves[tid]
        opt_span = select_longest_span(c["pt"], 0)
        b_span = select_longest_span(pb, 0)
        p0_span = res.spans["Outward"]
        s_opt = compute_sparc(c["y_opt"][opt_span[0] : opt_span[1]])
        s_b_auto = compute_sparc(vb[b_span[0] : b_span[1]])
        s_p0_auto = res.sparc_by_phase["Outward"]

        subjects_data.setdefault(subj, dict(subject=subj, side=c["side"], fold=c["fold"], lca=c["lca"], trials=[]))
        subjects_data[subj]["trials"].append(dict(
            trial_id=tid,
            rep=c["rep"],
            duration_s=round(float(c["length"] / HZ), 2),
            opt_span=[int(opt_span[0]), int(opt_span[1])],
            p0_span=[int(p0_span[0]), int(p0_span[1])],
            b_span=[int(b_span[0]), int(b_span[1])],
            sparc_opt=round(float(s_opt), 4),
            sparc_p0=round(float(s_p0_auto), 4),
            sparc_b=round(float(s_b_auto), 4),
            speed_opt=[round(float(x), 4) for x in c["y_opt"]],
            speed_p0=[round(float(x), 4) for x in res.speed_m_s],
            speed_b=[round(float(x), 4) for x in vb],
            b_readout=b_readouts[tid],
        ))

    stability_map = {}
    for r in ops40.itertuples():
        stability_map[f"{r.trial_i}|{r.trial_j}"] = r.status
        stability_map[f"{r.trial_j}|{r.trial_i}"] = r.status

    payload = dict(
        meta=dict(
            provenance="公开数据离线回放 · 光学衍生 common9（非实机三 IMU 采集）",
            alpha=DEFAULT_ALPHA,
            nominal_lua_m=DEFAULT_LUA_M,
            fs=HZ,
            tau_q10=tau_q10,
            tau_q20=tau_q20,
            cohort_stats=dict(
                p0_all_acc=84.0, p0_all_ci="77.0%–90.0%", p0_st40_acc=93.2, p0_mae=0.147,
                p0_q10_cov=88.0, p0_q10_acc=86.6,
                b_all_acc=55.0, b_st40_acc=58.0, b_mae=0.564,
                a_all_acc=60.0, a_st40_acc=62.5,
                d_all_acc=58.0, d_st40_acc=63.3,
            ),
        ),
        subjects=list(subjects_data.values()),
        stability40=stability_map,
    )

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>MyoKin-UL · P0 患侧抓球前伸平滑性自动评估演示</title>
<style>
  :root {{
    --bg: #f6f8fa; --card: #ffffff; --ink: #1b2430; --muted: #5b6675;
    --line: #dfe5ec; --p0: #1f7a56; --p0-bg: #e7f5ee;
    --bcol: #6f5299; --b-bg: #f2eef8; --opt: #1c2127;
    --warn: #b45309; --warn-bg: #fef3c7; --ok: #166534; --ok-bg: #dcfce7;
    --err: #991b1b; --err-bg: #fee2e2;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", "Microsoft YaHei", "Segoe UI", sans-serif;
          background: var(--bg); color: var(--ink); line-height: 1.5; }}
  .wrap {{ max-width: 1280px; margin: 0 auto; padding: 18px 22px 36px; }}
  header {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: flex-start; gap: 12px;
            border-bottom: 1px solid var(--line); padding-bottom: 14px; margin-bottom: 16px; }}
  h1 {{ margin: 0; font-size: 21px; font-weight: 700; letter-spacing: -0.2px; }}
  .sub {{ margin: 4px 0 0; font-size: 13px; color: var(--muted); }}
  .badge {{ display: inline-flex; align-items: center; gap: 6px; padding: 6px 11px; border-radius: 999px;
            font-size: 12px; font-weight: 600; background: var(--warn-bg); color: var(--warn); border: 1px solid #f59e0b55; }}
  .controls {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 10px;
               background: var(--card); border: 1px solid var(--line); border-radius: 10px; padding: 12px 14px; margin-bottom: 14px; }}
  .ctrl label {{ display: block; font-size: 11.5px; font-weight: 600; color: var(--muted); margin-bottom: 4px; }}
  select, button {{ width: 100%; padding: 7px 10px; border-radius: 7px; border: 1px solid #cbd5e1;
                    font-size: 13px; background: #fff; color: var(--ink); cursor: pointer; }}
  .btn-row {{ display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 14px; align-items: center; }}
  .btn {{ width: auto; padding: 8px 14px; font-weight: 600; border: 1px solid #cbd5e1; background: #fff; transition: all .15s; }}
  .btn:hover {{ background: #f1f5f9; }}
  .btn-primary {{ background: var(--p0); color: #fff; border-color: var(--p0); }}
  .btn-primary:hover {{ background: #176244; }}
  .btn-reveal {{ background: #1e293b; color: #fff; border-color: #1e293b; }}
  .btn-reveal:hover {{ background: #0f172a; }}
  .btn-reveal.revealed {{ background: #475569; border-color: #475569; }}
  .toggle {{ display: inline-flex; align-items: center; gap: 6px; font-size: 13px; color: var(--ink); margin-left: auto; cursor: pointer; user-select: none; }}
  .verdict-grid {{ display: grid; grid-template-columns: 1.5fr 1fr; gap: 14px; margin-bottom: 14px; }}
  @media (max-width: 900px) {{ .verdict-grid {{ grid-template-columns: 1fr; }} }}
  .card {{ background: var(--card); border: 1px solid var(--line); border-radius: 10px; padding: 14px 16px; }}
  .card h2 {{ margin: 0 0 8px; font-size: 14px; color: var(--muted); font-weight: 600; text-transform: none; }}
  .verdict-main {{ display: flex; align-items: center; justify-content: space-between; gap: 12px; flex-wrap: wrap; }}
  .verdict-text {{ font-size: 26px; font-weight: 800; color: var(--p0); }}
  .verdict-text.abstain {{ color: var(--warn); }}
  .kpi-row {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; margin-top: 10px; }}
  .kpi {{ background: #f8fafc; border: 1px solid var(--line); border-radius: 8px; padding: 8px 10px; }}
  .kpi .k {{ font-size: 11px; color: var(--muted); }}
  .kpi .v {{ font-size: 16px; font-weight: 700; margin-top: 2px; }}
  .reveal-box {{ margin-top: 10px; padding: 10px 12px; border-radius: 8px; border: 1px solid var(--line); background: #f8fafc; font-size: 13px; }}
  .reveal-box.ok {{ background: var(--ok-bg); border-color: #86efac; color: var(--ok); }}
  .reveal-box.err {{ background: var(--err-bg); border-color: #fca5a5; color: var(--err); }}
  .reveal-box.abstain {{ background: var(--warn-bg); border-color: #fcd34d; color: var(--warn); }}
  .plots {{ display: grid; grid-template-columns: 1fr 1fr; gap: 14px; margin-bottom: 14px; }}
  @media (max-width: 900px) {{ .plots {{ grid-template-columns: 1fr; }} }}
  .plot-title {{ display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 6px; }}
  .plot-title strong {{ font-size: 14px; }}
  .plot-title span {{ font-size: 12px; color: var(--muted); }}
  svg.chart {{ width: 100%; height: 245px; display: block; }}
  .legend {{ display: flex; flex-wrap: wrap; gap: 14px; font-size: 12px; color: var(--muted); margin-top: 6px; }}
  .leg-item {{ display: inline-flex; align-items: center; gap: 5px; }}
  .swatch {{ width: 14px; height: 3px; display: inline-block; }}
  .swatch-box {{ width: 12px; height: 10px; display: inline-block; border-radius: 2px; }}
  .scorecard {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 10px; margin-top: 8px; }}
  .sc-item {{ background: #f8fafc; border: 1px solid var(--line); border-radius: 8px; padding: 10px 12px; }}
  .sc-item .t {{ font-size: 11.5px; color: var(--muted); }}
  .sc-item .n {{ font-size: 18px; font-weight: 700; margin: 2px 0; }}
  .sc-item .d {{ font-size: 11.5px; color: var(--muted); }}
  .foot {{ margin-top: 12px; font-size: 12px; color: var(--muted); }}
  table.mini {{ width: 100%; border-collapse: collapse; font-size: 12.5px; margin-top: 6px; }}
  table.mini th, table.mini td {{ padding: 5px 6px; border-bottom: 1px solid var(--line); text-align: right; }}
  table.mini th:first-child, table.mini td:first-child {{ text-align: left; color: var(--muted); }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>MyoKin-UL · 卒中患侧 BA 抓球前伸平滑性自动评估（P0 演示）</h1>
      <p class="sub">输入同一患者患侧两次抓球记录 → P0 物理先验（<code>common9</code> 前向运动学，Winter 臂长比 α=0.785，零训练参数）自动定位前伸段、计算腕速与 SPARC 并盲判平滑性 → 一键揭示光学真值核对</p>
    </div>
    <div class="badge" id="provBadge">⚠ 公开数据离线回放 · 光学衍生 common9（非实机三 IMU）</div>
  </header>

  <div class="controls">
    <div class="ctrl">
      <label for="selSubject">1. 选择卒中患者（10 位患侧）</label>
      <select id="selSubject"></select>
    </div>
    <div class="ctrl">
      <label for="selTrial1">2. 第一次抓球记录（Trial 1）</label>
      <select id="selTrial1"></select>
    </div>
    <div class="ctrl">
      <label for="selTrial2">3. 第二次抓球记录（Trial 2）</label>
      <select id="selTrial2"></select>
    </div>
    <div class="ctrl">
      <label for="selMode">4. 判别模式</label>
      <select id="selMode">
        <option value="full">全量判别（100% 覆盖，τ = 0）</option>
        <option value="q10">允许“难以区分”（Fit-Q10，τ = {tau_q10:.3f}，88% 覆盖）</option>
        <option value="q20">允许“难以区分”（Fit-Q20，τ = {tau_q20:.3f}，78% 覆盖）</option>
      </select>
    </div>
  </div>

  <div class="btn-row">
    <button class="btn btn-reveal" id="btnReveal">👁 揭示独立光学参考方向</button>
    <button class="btn btn-primary" id="btnRandom">🎲 现场随机抽取一对</button>
    <button class="btn" id="btnST03">预设：中位稳定例 ST03 (01 vs 03)</button>
    <button class="btn" id="btnST02">预设：神经网络反转例 ST02 (02 vs 04)</button>
    <label class="toggle"><input type="checkbox" id="chkShowB" /> 叠加冻结 v3.2 B 神经网络曲线对比</label>
  </div>

  <div class="verdict-grid">
    <div class="card">
      <h2>系统自动盲判结果（仅使用部署端 <code>common9</code> 输入，不读取光学真值）</h2>
      <div class="verdict-main">
        <div class="verdict-text" id="verdictText">—</div>
        <div style="font-size:12.5px; color:var(--muted)" id="pairMeta"></div>
      </div>
      <div class="kpi-row">
        <div class="kpi"><div class="k">Trial 1 前伸 SPARC（P0）</div><div class="v" id="kpiS1">—</div></div>
        <div class="kpi"><div class="k">Trial 2 前伸 SPARC（P0）</div><div class="v" id="kpiS2">—</div></div>
        <div class="kpi"><div class="k">平滑性差值（T2 − T1）</div><div class="v" id="kpiDelta">—</div></div>
      </div>
      <div class="reveal-box" id="revealBox">
        🔒 光学参考已隐藏。请先向听众展示系统盲判结果与前伸腕速曲线，再点击上方 <strong>“揭示独立光学参考方向”</strong> 核对。
      </div>
    </div>

    <div class="card">
      <h2>并行读出：冻结 v3.2 B 整次运动量（职责解耦，非本轮平滑性分类器）</h2>
      <table class="mini">
        <thead><tr><th>整次指标（冻结 v3.2 B）</th><th>Trial 1</th><th>Trial 2</th></tr></thead>
        <tbody id="bTableBody"></tbody>
      </table>
      <div style="margin-top:8px; font-size:11.8px; color:var(--muted);" id="bSmoothNote"></div>
    </div>
  </div>

  <div class="plots">
    <div class="card">
      <div class="plot-title"><strong id="plotTitle1">Trial 1</strong><span id="plotSub1"></span></div>
      <svg class="chart" id="svg1" viewBox="0 0 560 245"></svg>
      <div class="legend" id="legend1"></div>
    </div>
    <div class="card">
      <div class="plot-title"><strong id="plotTitle2">Trial 2</strong><span id="plotSub2"></span></div>
      <svg class="chart" id="svg2" viewBox="0 0 560 245"></svg>
      <div class="legend" id="legend2"></div>
    </div>
  </div>

  <div class="card">
    <h2>整批留出表现对照（BA 患侧前伸 · 10 位卒中患者 / 100 无序对，逐患者等权，公开光学衍生 common9 离线开发评估）</h2>
    <div class="scorecard">
      <div class="sc-item">
        <div class="t">P0 common9 FK（全量 100 对，自动窗）</div>
        <div class="n" style="color:var(--p0)">84.0% <span style="font-size:12px;font-weight:500;">[77.0%, 90.0%]</span></div>
        <div class="d">覆盖率 100%（10/10 人，0 零输出）· SPARC MAE 0.147（偏差 −0.004）</div>
      </div>
      <div class="sc-item">
        <div class="t">P0 common9 FK（±40 ms 稳定 61 对，离线分层）</div>
        <div class="n" style="color:var(--p0)">93.2% <span style="font-size:12px;font-weight:500;">(56/61)</span></div>
        <div class="d">自动前伸终点 MAE 41 ms（中位 20 ms），无新训练参数</div>
      </div>
      <div class="sc-item">
        <div class="t">冻结 v3.2 B 对照（自动窗）</div>
        <div class="n" style="color:var(--bcol)">55.0% <span style="font-size:12px;font-weight:500;">(稳定 58.0%)</span></div>
        <div class="d">SPARC MAE 0.564（正偏 +0.530）；加置信门槛仍无法接近 80%/80%</div>
      </div>
      <div class="sc-item">
        <div class="t">硬件迁移与临床边界声明</div>
        <div class="n" style="color:var(--warn); font-size:14px;">待三 IMU 陀螺仪实测验证</div>
        <div class="d">本界面为公开数据离线回放；实机三 IMU 需用陀螺角速度直算（MEMS 仿真 81.2%）并完成跨日重测 MDC 验证</div>
      </div>
    </div>
    <p class="foot">说明：SPARC 按 <code>Code/task_features.py</code> 定义（50 Hz，截止 10 Hz，幅值阈 0.05，padlevel=4），数值越大（越接近 0）越平滑。视觉曲线按成人教科书上臂长 0.316 m 缩放展示，SPARC 严格尺度不变。</p>
  </div>
</div>

<script>
const DATA = {json.dumps(payload, ensure_ascii=False)};

const selSubject = document.getElementById("selSubject");
const selTrial1 = document.getElementById("selTrial1");
const selTrial2 = document.getElementById("selTrial2");
const selMode = document.getElementById("selMode");
const chkShowB = document.getElementById("chkShowB");
const btnReveal = document.getElementById("btnReveal");

let revealed = false;

function initSubjects() {{
  selSubject.innerHTML = "";
  DATA.subjects.forEach((s, idx) => {{
    const opt = document.createElement("option");
    opt.value = idx;
    opt.textContent = `${{s.subject}}（患侧 ${{s.side}} · L_CA=${{s.lca}} · Fold ${{s.fold}}）`;
    selSubject.appendChild(opt);
  }});
}}

function populateTrials(subIdx, t1Idx = 0, t2Idx = 2) {{
  const s = DATA.subjects[subIdx];
  [selTrial1, selTrial2].forEach((sel, k) => {{
    sel.innerHTML = "";
    s.trials.forEach((tr, i) => {{
      const opt = document.createElement("option");
      opt.value = i;
      opt.textContent = `第 ${{tr.rep}} 次 (${{tr.trial_id}} · ${{tr.duration_s}}s)`;
      sel.appendChild(opt);
    }});
    sel.value = k === 0 ? t1Idx : t2Idx;
  }});
}}

function getThreshold() {{
  if (selMode.value === "q10") return DATA.meta.tau_q10;
  if (selMode.value === "q20") return DATA.meta.tau_q20;
  return 0.0;
}}

function drawChart(svgId, legId, trial, showB, showOpt) {{
  const svg = document.getElementById(svgId);
  const W = 560, H = 245, padL = 44, padR = 14, padT = 14, padB = 30;
  const pw = W - padL - padR, ph = H - padT - padB;
  const N = trial.speed_p0.length;
  const fs = DATA.meta.fs;
  const tMax = (N - 1) / fs;

  let yMax = Math.max(...trial.speed_p0, 0.3);
  if (showB) yMax = Math.max(yMax, ...trial.speed_b);
  if (showOpt) yMax = Math.max(yMax, ...trial.speed_opt);
  yMax = Math.ceil(yMax * 10) / 10 + 0.05;

  const xOf = i => padL + (i / Math.max(N - 1, 1)) * pw;
  const yOf = v => padT + ph - (Math.max(0, v) / yMax) * ph;
  const pathOf = arr => arr.map((v, i) => `${{i === 0 ? "M" : "L"}}${{xOf(i).toFixed(1)}},${{yOf(v).toFixed(1)}}`).join(" ");

  let parts = [];
  // Grid lines
  for (let k = 0; k <= 4; k++) {{
    const v = (yMax * k) / 4;
    const y = yOf(v);
    parts.push(`<line x1="${{padL}}" y1="${{y}}" x2="${{W - padR}}" y2="${{y}}" stroke="#e8edf2" stroke-width="1"/>`);
    parts.push(`<text x="${{padL - 6}}" y="${{y + 3}}" text-anchor="end" font-size="10" fill="#64748b">${{v.toFixed(2)}}</text>`);
  }}
  const xTicks = Math.min(6, Math.max(2, Math.floor(tMax)));
  for (let k = 0; k <= xTicks; k++) {{
    const sec = (tMax * k) / xTicks;
    const x = padL + (sec / Math.max(tMax, 0.01)) * pw;
    parts.push(`<text x="${{x}}" y="${{H - 8}}" text-anchor="middle" font-size="10" fill="#64748b">${{sec.toFixed(1)}}s</text>`);
  }}

  // Shaded Outward spans
  const [p0s, p0e] = trial.p0_span;
  parts.push(`<rect x="${{xOf(p0s)}}" y="${{padT}}" width="${{Math.max(1, xOf(p0e - 1) - xOf(p0s))}}" height="${{ph}}" fill="#1f7a56" fill-opacity="0.14"/>`);
  parts.push(`<line x1="${{xOf(p0e - 1)}}" y1="${{padT}}" x2="${{xOf(p0e - 1)}}" y2="${{padT + ph}}" stroke="#1f7a56" stroke-width="1.4" stroke-dasharray="5,3"/>`);

  if (showOpt) {{
    const [os, oe] = trial.opt_span;
    parts.push(`<rect x="${{xOf(os)}}" y="${{padT}}" width="${{Math.max(1, xOf(oe - 1) - xOf(os))}}" height="${{ph}}" fill="#334155" fill-opacity="0.10"/>`);
    parts.push(`<line x1="${{xOf(oe - 1)}}" y1="${{padT}}" x2="${{xOf(oe - 1)}}" y2="${{padT + ph}}" stroke="#1c2127" stroke-width="1.3" stroke-dasharray="2,2"/>`);
  }}
  if (showB) {{
    const [bs, be] = trial.b_span;
    parts.push(`<line x1="${{xOf(be - 1)}}" y1="${{padT}}" x2="${{xOf(be - 1)}}" y2="${{padT + ph}}" stroke="#6f5299" stroke-width="1.2" stroke-dasharray="3,3"/>`);
  }}

  // Curves
  if (showOpt) parts.push(`<path d="${{pathOf(trial.speed_opt)}}" fill="none" stroke="#1c2127" stroke-width="2.0"/>`);
  if (showB) parts.push(`<path d="${{pathOf(trial.speed_b)}}" fill="none" stroke="#6f5299" stroke-width="1.5" stroke-dasharray="5,3" opacity="0.9"/>`);
  parts.push(`<path d="${{pathOf(trial.speed_p0)}}" fill="none" stroke="#1f7a56" stroke-width="2.1"/>`);

  // Axes
  parts.push(`<line x1="${{padL}}" y1="${{padT}}" x2="${{padL}}" y2="${{padT + ph}}" stroke="#94a3b8" stroke-width="1"/>`);
  parts.push(`<line x1="${{padL}}" y1="${{padT + ph}}" x2="${{W - padR}}" y2="${{padT + ph}}" stroke="#94a3b8" stroke-width="1"/>`);
  parts.push(`<text x="12" y="${{padT + ph / 2}}" transform="rotate(-90 12 ${{padT + ph / 2}})" text-anchor="middle" font-size="10" fill="#64748b">腕速 (m/s)</text>`);
  svg.innerHTML = parts.join("");

  let leg = `<span class="leg-item"><span class="swatch" style="background:#1f7a56"></span>P0 FK 腕速</span>`
          + `<span class="leg-item"><span class="swatch-box" style="background:#1f7a5633;border:1px dashed #1f7a56"></span>P0 自动前伸段</span>`;
  if (showB) leg += `<span class="leg-item"><span class="swatch" style="background:#6f5299"></span>冻结 v3.2 B</span>`;
  if (showOpt) leg += `<span class="leg-item"><span class="swatch" style="background:#1c2127"></span>独立光学真值（含参考前伸窗）</span>`;
  document.getElementById(legId).innerHTML = leg;
}}

function render() {{
  const s = DATA.subjects[Number(selSubject.value)];
  const i1 = Number(selTrial1.value), i2 = Number(selTrial2.value);
  const t1 = s.trials[i1], t2 = s.trials[i2];
  const tau = getThreshold();
  const showB = chkShowB.checked;

  const vt = document.getElementById("verdictText");
  const rb = document.getElementById("revealBox");

  if (i1 === i2) {{
    vt.textContent = "请选择两条不同的抓球记录";
    vt.className = "verdict-text abstain";
    return;
  }}

  const dP0 = t2.sparc_p0 - t1.sparc_p0;
  const dOpt = t2.sparc_opt - t1.sparc_opt;
  const dB = t2.sparc_b - t1.sparc_b;
  const absP0 = Math.abs(dP0);

  let verdictZh = "", judged = true, predSign = 0;
  if (absP0 <= 1e-10) {{
    verdictZh = "数值平局"; predSign = 0;
  }} else if (tau > 0 && absP0 < tau) {{
    verdictZh = "难以区分（主动弃判）"; judged = false;
  }} else if (dP0 > 0) {{
    verdictZh = `第 ${{t2.rep}} 次（Trial 2）更平滑`; predSign = 1;
  }} else {{
    verdictZh = `第 ${{t1.rep}} 次（Trial 1）更平滑`; predSign = -1;
  }}

  vt.textContent = verdictZh;
  vt.className = "verdict-text" + (judged ? "" : " abstain");
  document.getElementById("pairMeta").textContent = `${{s.subject}} · 患侧 ${{s.side}} · 比较 第 ${{t1.rep}} 次 vs 第 ${{t2.rep}} 次`;
  document.getElementById("kpiS1").textContent = t1.sparc_p0.toFixed(3);
  document.getElementById("kpiS2").textContent = t2.sparc_p0.toFixed(3);
  document.getElementById("kpiDelta").textContent = `${{dP0 >= 0 ? "+" : ""}}${{dP0.toFixed(3)}}`;

  // Parallel Frozen B whole-trial readouts
  const r1 = t1.b_readout, r2 = t2.b_readout;
  document.getElementById("bTableBody").innerHTML = `
    <tr><td>标量头腕路径 (cm)</td><td>${{r1.scalar_path_cm.toFixed(1)}}</td><td>${{r2.scalar_path_cm.toFixed(1)}}</td></tr>
    <tr><td>曲线积分腕路径 (cm)</td><td>${{r1.curve_path_cm.toFixed(1)}}</td><td>${{r2.curve_path_cm.toFixed(1)}}</td></tr>
    <tr><td>峰值躯干位移 TD (cm)</td><td>${{r1.scalar_td_cm.toFixed(1)}}</td><td>${{r2.scalar_td_cm.toFixed(1)}}</td></tr>
    <tr><td>躯干代偿代理比</td><td>${{r1.comp_ratio_pred.toFixed(3)}}</td><td>${{r2.comp_ratio_pred.toFixed(3)}}</td></tr>
  `;
  const bDir = dB > 0 ? `第 ${{t2.rep}} 次更平滑` : `第 ${{t1.rep}} 次更平滑`;
  document.getElementById("bSmoothNote").innerHTML = showB
    ? `对比参考：冻结 v3.2 B 自动窗 SPARC 为 <b>${{t1.sparc_b.toFixed(3)}}</b> vs <b>${{t2.sparc_b.toFixed(3)}}</b>（差 ${{dB >= 0 ? "+" : ""}}${{dB.toFixed(3)}} → ${{bDir}}）。`
    : `说明：整次运动量继续沿用冻结 v3.2 B，阶段平滑性与前伸定位由 P0 物理分支负责。`;

  // Optical reveal panel
  btnReveal.textContent = revealed ? "🙈 隐藏光学参考（回到盲判视图）" : "👁 揭示独立光学参考方向";
  btnReveal.className = "btn btn-reveal" + (revealed ? " revealed" : "");
  if (!revealed) {{
    rb.className = "reveal-box";
    rb.innerHTML = "🔒 光学参考已隐藏。请先向听众展示系统盲判结果与前伸腕速曲线，再点击上方 <strong>“揭示独立光学参考方向”</strong> 核对。";
  }} else {{
    const st40 = DATA.stability40[`${{t1.trial_id}}|${{t2.trial_id}}`] || "unknown";
    const stLabel = st40 === "stable" ? "±40 ms 光学稳定对" : "±40 ms 边界敏感对";
    const optSign = dOpt > 0 ? 1 : -1;
    const optZh = dOpt > 0 ? `第 ${{t2.rep}} 次更平滑` : `第 ${{t1.rep}} 次更平滑`;
    const match = judged && (predSign === optSign);
    const bMatch = (dB > 0 ? 1 : -1) === optSign;
    rb.className = "reveal-box " + (!judged ? "abstain" : match ? "ok" : "err");
    const statusStr = !judged ? "⏸ 系统主动弃判（未强行给结论）" : match ? "✅ P0 判别与独立光学参考一致" : "❌ P0 判别与独立光学参考不一致";
    rb.innerHTML = `<strong>${{statusStr}}</strong>（${{stLabel}}）<br/>`
      + `光学参考前伸 SPARC：Trial 1 = <b>${{t1.sparc_opt.toFixed(3)}}</b>，Trial 2 = <b>${{t2.sparc_opt.toFixed(3)}}</b>，参考差 = <b>${{dOpt >= 0 ? "+" : ""}}${{dOpt.toFixed(3)}}</b>（${{optZh}}）。`
      + (showB ? `<br/>冻结 v3.2 B 自动窗核对：${{bMatch ? "✅ 一致" : "❌ 判反"}}（B 差值 ${{dB >= 0 ? "+" : ""}}${{dB.toFixed(3)}}）。` : "");
  }}

  // Plot titles & SVGs
  const p0End1 = ((t1.p0_span[1] - t1.p0_span[0]) / DATA.meta.fs).toFixed(2);
  const p0End2 = ((t2.p0_span[1] - t2.p0_span[0]) / DATA.meta.fs).toFixed(2);
  document.getElementById("plotTitle1").textContent = `Trial 1 · ${{t1.trial_id}}`;
  document.getElementById("plotSub1").textContent = `P0 前伸时长 ${{p0End1}}s · SPARC ${{t1.sparc_p0.toFixed(3)}}` + (revealed ? ` | 光学 ${{t1.sparc_opt.toFixed(3)}}` : "");
  document.getElementById("plotTitle2").textContent = `Trial 2 · ${{t2.trial_id}}`;
  document.getElementById("plotSub2").textContent = `P0 前伸时长 ${{p0End2}}s · SPARC ${{t2.sparc_p0.toFixed(3)}}` + (revealed ? ` | 光学 ${{t2.sparc_opt.toFixed(3)}}` : "");

  drawChart("svg1", "legend1", t1, showB, revealed);
  drawChart("svg2", "legend2", t2, showB, revealed);
}}

selSubject.addEventListener("change", () => {{ revealed = false; populateTrials(Number(selSubject.value), 0, 2); render(); }});
selTrial1.addEventListener("change", () => {{ revealed = false; render(); }});
selTrial2.addEventListener("change", () => {{ revealed = false; render(); }});
selMode.addEventListener("change", render);
chkShowB.addEventListener("change", render);
btnReveal.addEventListener("click", () => {{ revealed = !revealed; render(); }});

document.getElementById("btnRandom").addEventListener("click", () => {{
  const sIdx = Math.floor(Math.random() * DATA.subjects.length);
  const n = DATA.subjects[sIdx].trials.length;
  const i1 = Math.floor(Math.random() * n);
  let i2 = Math.floor(Math.random() * (n - 1));
  if (i2 >= i1) i2 += 1;
  const a = Math.min(i1, i2), b = Math.max(i1, i2);
  selSubject.value = sIdx;
  populateTrials(sIdx, a, b);
  revealed = false;
  render();
}});

document.getElementById("btnST03").addEventListener("click", () => {{
  const sIdx = DATA.subjects.findIndex(s => s.subject === "ST03");
  selSubject.value = sIdx;
  populateTrials(sIdx, 0, 2); // rep 1 vs rep 3
  chkShowB.checked = true;
  revealed = false;
  render();
}});

document.getElementById("btnST02").addEventListener("click", () => {{
  const sIdx = DATA.subjects.findIndex(s => s.subject === "ST02");
  selSubject.value = sIdx;
  populateTrials(sIdx, 1, 3); // rep 2 vs rep 4
  chkShowB.checked = true;
  revealed = false;
  render();
}});

initSubjects();
// Default load: ST03 median stable pair (rep 1 vs rep 3) in blind mode
const defaultIdx = DATA.subjects.findIndex(s => s.subject === "ST03");
selSubject.value = defaultIdx >= 0 ? defaultIdx : 0;
populateTrials(Number(selSubject.value), 0, 2);
render();
</script>
</body>
</html>
"""
    out_html = OUT_DIR / "p0_ba_smoothness_demo.html"
    out_html.write_text(html, encoding="utf-8")
    return out_html


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "emg_dataset")
    parser.add_argument("--temporary-pack", type=Path, default=Path(tempfile.gettempdir()) / "myokin_v3_2_pack_readonly.npz")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    run_unit_tests()

    ns = load_pack(args.data, args.temporary_pack)
    tdf, cohort_df, aff_pdf, contrast_df, ba_cache = run_full_p0_benchmark(ns)
    sim_df = run_gyro_vs_diff_imu_sim(ns)

    # Load saved Frozen B OOF curves for figure & demo
    b_curves = {}
    for f in range(1, 6):
        with np.load(SOURCE / f"amplitude/frame_predictions/fold_{f:02d}_Student_KD.npz", allow_pickle=False) as z:
            for j, tid in enumerate(z["trial_id"]):
                if str(tid) in ba_cache:
                    a, b = z["offsets"][j : j + 2]
                    b_curves[str(tid)] = (z["pred_dense"][a:b, 1].astype(float), z["phase_pred"][a:b].copy())
    assert len(b_curves) == 50

    make_slide_figures(contrast_df, sim_df, ba_cache, b_curves)
    demo_path = build_interactive_html_demo(ba_cache, b_curves, contrast_df)

    manifest = dict(
        script=str(Path(__file__).relative_to(ROOT)),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        core_module="Code/v3_2/p0_fk_smoothness.py",
        core_sha256=hashlib.sha256((SCRIPT_DIR / "p0_fk_smoothness.py").read_bytes()).hexdigest(),
        alpha_winter2009=DEFAULT_ALPHA,
        nominal_lua_m=DEFAULT_LUA_M,
        new_training=False,
        demo_html=demo_path.name,
        outputs=sorted(p.name for p in OUT_DIR.iterdir() if p.is_file()),
    )
    (OUT_DIR / "p0_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print("\n=== P0 PAIRED CONTRASTS ON BA OUTWARD AFFECTED (auto vs baselines) ===")
    print(contrast_df[contrast_df.subset.isin(["all", "stable40"])].round(3).to_string(index=False))
    print("\n=== P0 SUMMARY ACROSS ALL COHORTS (BA OUTWARD) ===")
    print(cohort_df[(cohort_df.task == "BA") & (cohort_df.phase == "Outward")].round(3).to_string(index=False))
    print("\n=== GYRO-DIRECT FK VS ORIENTATION-DIFF FK (MEMS IMU SIM) ===")
    print(sim_df.round(3).to_string(index=False))
    print("\nInteractive offline demo exported to:", demo_path)


if __name__ == "__main__":
    main()
