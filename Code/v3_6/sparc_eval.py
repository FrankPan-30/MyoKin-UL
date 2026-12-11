"""V3.5 built-in phase SPARC MAE, optical stability and within-subject pairwise ranking evaluation.

Embedded in the standalone Colab notebook so Colab prints & exports the exact headline
smoothness metrics (BA Outward all 100 & +-40 ms stable 61 pairs; HM Apex all & stable)
immediately after training finishes.
"""

from itertools import combinations, product
from pathlib import Path
import numpy as np
import pandas as pd

SPARC_TOL = 1e-10
SPARC_PHASES = ("Outward", "Apex", "Return")


def sparc_score(speed, fs=50.0, cutoff=10.0, amplitude=0.05):
    v = np.asarray(speed, dtype=np.float64)
    if v.ndim != 1 or len(v) < 8 or not np.isfinite(v).all() or np.sum(v) <= SPARC_TOL:
        return np.nan
    nfft = 2 ** (int(np.ceil(np.log2(len(v)))) + 4)
    spec = np.abs(np.fft.rfft(v, n=nfft))
    peak = float(spec.max())
    if peak <= SPARC_TOL:
        return np.nan
    spec /= peak
    freq = np.fft.rfftfreq(nfft, 1.0 / fs)
    elig = np.flatnonzero((freq <= cutoff) & (spec >= amplitude))
    if not len(elig) or elig[-1] < 1:
        return np.nan
    end = int(elig[-1]) + 1
    f, mag = freq[:end], spec[:end]
    return -float(np.sqrt((np.diff(f) / f[-1]) ** 2 + np.diff(mag) ** 2).sum())


def _phase_span(labels, phase_id):
    edges = np.diff(np.r_[False, np.asarray(labels) == phase_id, False].astype(int))
    segs = list(zip(np.flatnonzero(edges == 1).tolist(), np.flatnonzero(edges == -1).tolist()))
    return max(segs, key=lambda s: s[1] - s[0]) if segs else None


def _optical_bounds(speed, span, shift=2, fs=50.0):
    s0, e0 = span
    wins = {(max(0, s0 + a), min(len(speed), e0 + b)) for a, b in product((-shift, 0, shift), repeat=2)}
    vals = np.array([sparc_score(speed[a:b], fs=fs) for a, b in sorted(wins)], dtype=float)
    fin = vals[np.isfinite(vals)]
    return (
        float(fin.min()) if fin.size else np.nan,
        float(fin.max()) if fin.size else np.nan,
        len(wins) - len(fin),
    )


def _boot_ci(values, seed=3201, n=4000):
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if not len(arr):
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    s = rng.choice(arr, (n, len(arr)), replace=True).mean(axis=1)
    return float(np.quantile(s, 0.025)), float(np.quantile(s, 0.975))


def _agree(ref, pred):
    if not np.isfinite(ref + pred) or abs(ref) <= SPARC_TOL:
        return np.nan
    return 0.5 if abs(pred) <= SPARC_TOL else float(np.sign(ref) == np.sign(pred))


def evaluate_variant_sparc_ranking(batch_dir, variants=("B_ref", "FK_prior")):
    """Compute affected-side BA/HM/HH phase SPARC MAE, bias & pairwise concordance from saved NPZs."""
    root = Path(batch_dir)
    trial_rows = []
    # Load Student_Direct from B_ref once + Student_KD from each variant
    sources = [("Student_Direct", root / variants[0], "Student_Direct")] + [
        (arm, root / arm, "Student_KD") for arm in variants
    ]
    for label, arm_dir, tag in sources:
        manifest = pd.read_csv(arm_dir / "trial_manifest.csv").set_index("trial_id")
        for fold in range(1, 6):
            npz_path = arm_dir / "frame_predictions" / f"fold_{fold:02d}_{tag}.npz"
            with np.load(npz_path, allow_pickle=False) as z:
                hz = float(z["sample_rate_hz"])
                for j, tid in enumerate(z["trial_id"]):
                    tid = str(tid)
                    if str(z["group"][j]) != "affected":
                        continue
                    a, b = int(z["offsets"][j]), int(z["offsets"][j + 1])
                    y = z["truth_dense"][a:b, 1].astype(float)
                    v = z["pred_dense"][a:b, 1].astype(float)
                    pt = z["phase_truth"][a:b]
                    pp = z["phase_pred"][a:b]
                    rep = int(manifest.loc[tid, "repetition"])
                    for pi, pname in enumerate(SPARC_PHASES):
                        ts = _phase_span(pt, pi)
                        ps = _phase_span(pp, pi)
                        s_ref = sparc_score(y[ts[0] : ts[1]], fs=hz) if ts else np.nan
                        s_opt = sparc_score(v[ts[0] : ts[1]], fs=hz) if ts else np.nan
                        s_auto = sparc_score(v[ps[0] : ps[1]], fs=hz) if ps else np.nan
                        lo40, hi40, inv40 = _optical_bounds(y, ts, shift=2, fs=hz) if ts else (np.nan, np.nan, 1)
                        p10_v = float(np.percentile(v[ts[0] : ts[1]], 10)) if ts else np.nan
                        p10_y = float(np.percentile(y[ts[0] : ts[1]], 10)) if ts else np.nan
                        end_err_ms = (ps[1] - ts[1]) * 1000.0 / hz if (ps and ts) else np.nan
                        trial_rows.append(dict(
                            variant=label, fold=fold, subject=str(z["subject"][j]), side=str(z["side"][j]),
                            task=str(z["task"][j]), phase=pname, trial_id=tid, repetition=rep,
                            ref_sparc=s_ref, opt_sparc=s_opt, auto_sparc=s_auto,
                            lo40=lo40, hi40=hi40, inv40=inv40,
                            p10_ref=p10_y, p10_pred=p10_v, end_err_ms=end_err_ms,
                        ))
    tdf = pd.DataFrame(trial_rows)
    pair_rows = []
    for (variant, subj, side, task, phase), g in tdf.groupby(["variant", "subject", "side", "task", "phase"]):
        for i, j in combinations(g.sort_values("repetition").itertuples(), 2):
            d_ref = j.ref_sparc - i.ref_sparc
            if not np.isfinite(d_ref) or abs(d_ref) <= SPARC_TOL:
                st40 = "invalid"
            elif i.inv40 or j.inv40:
                st40 = "incomplete"
            else:
                gap = (j.lo40 - i.hi40) if d_ref > 0 else (i.lo40 - j.hi40)
                st40 = "stable" if gap > SPARC_TOL else "sensitive"
            pair_rows.append(dict(
                variant=variant, subject=subj, task=task, phase=phase,
                trial_i=i.trial_id, trial_j=j.trial_id, status40=st40,
                d_ref=d_ref, d_opt=j.opt_sparc - i.opt_sparc, d_auto=j.auto_sparc - i.auto_sparc,
                agree_opt=_agree(d_ref, j.opt_sparc - i.opt_sparc),
                agree_auto=_agree(d_ref, j.auto_sparc - i.auto_sparc),
            ))
    pdf = pd.DataFrame(pair_rows)

    summary_rows = []
    for (task, phase), tg in tdf.groupby(["task", "phase"]):
        pg_tp = pdf[(pdf.task == task) & (pdf.phase == phase)]
        for variant in [s[0] for s in sources]:
            gt = tg[tg.variant == variant]
            gp = pg_tp[pg_tp.variant == variant]
            by_t = gt.groupby("subject").agg(
                mae_opt=("opt_sparc", lambda s: np.nanmean(np.abs(s - gt.loc[s.index, "ref_sparc"]))),
                mae_auto=("auto_sparc", lambda s: np.nanmean(np.abs(s - gt.loc[s.index, "ref_sparc"]))),
                bias_auto=("auto_sparc", lambda s: np.nanmean(s - gt.loc[s.index, "ref_sparc"])),
                p10_bias=("p10_pred", lambda s: np.nanmean(s - gt.loc[s.index, "p10_ref"])),
                end_mae_ms=("end_err_ms", lambda s: np.nanmean(np.abs(s))),
            )
            for subset_name, mask in [("all", gp.d_ref.abs() > SPARC_TOL), ("stable40", gp.status40 == "stable")]:
                sub = gp[mask]
                for bnd, col in [("optical", "agree_opt"), ("predicted", "agree_auto")]:
                    valid = sub[sub[col].notna()]
                    by_p = valid.groupby("subject")[col].mean()
                    lo, hi = _boot_ci(by_p.values)
                    summary_rows.append(dict(
                        task=task, phase=phase, subset=subset_name, boundary=bnd, variant=variant,
                        pairs=len(valid), subjects=len(by_p),
                        raw_correct=int(valid[col].sum()),
                        agreement=float(by_p.mean()) if len(by_p) else np.nan,
                        ci_low=lo, ci_high=hi,
                        sparc_mae=float(by_t.mae_opt.mean() if bnd == "optical" else by_t.mae_auto.mean()),
                        sparc_bias=float(by_t.bias_auto.mean()),
                        p10_bias_m_s=float(by_t.p10_bias.mean()),
                        end_mae_ms=float(by_t.end_mae_ms.mean()),
                    ))
    out_df = pd.DataFrame(summary_rows)
    out_dir = root / "comparison"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_dir / "sparc_ranking_comparison.csv", index=False, encoding="utf-8-sig")
    pdf.to_csv(out_dir / "sparc_pair_predictions.csv", index=False, encoding="utf-8-sig")
    return out_df
