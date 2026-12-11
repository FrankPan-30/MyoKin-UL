"""P0 Real 3-IMU Hardware Bench & Healthy-Human Verification CLI.

Evaluates recorded 3-IMU (torso, upper-arm, forearm) trials using the Gyro-Direct FK engine
in `p0_fk_smoothness.py` and checks the exact P0 acceptance & stop gates before live deployment:
  - Gate 1 (Discrimination): Within-subject Smooth vs Jerky Outward concordance >= 90% (stop if < 75%)
  - Gate 2 (Coverage):       100% evaluable pairs, 0 zero-output subjects
  - Gate 3 (Noise floor):    Low-speed P10 baseline <= 0.030 m/s (nominal 0.316 m upper arm)
  - Gate 4 (Re-donning):     If >=2 sessions per subject exist, cross-session same-condition
                             SPARC shift < 0.5 * within-session smooth-vs-jerky separation

Expected CSV format for each 3-IMU trial (and optional neutral-pose calibration file):
  Required columns (quaternion [w,x,y,z] + raw gyro [x,y,z] for each of 3 IMUs):
    timestamp_s,
    torso_qw, torso_qx, torso_qy, torso_qz, torso_gx, torso_gy, torso_gz,
    ua_qw,    ua_qx,    ua_qy,    ua_qz,    ua_gx,    ua_gy,    ua_gz,
    fa_qw,    fa_qx,    fa_qy,    fa_qz,    fa_gx,    fa_gy,    fa_gz

Expected manifest CSV (`manifest.csv`):
  subject, session, trial_id, condition, trial_csv, neutral_csv
  where `condition` is `smooth` or `jerky` (or `rest` for static noise-floor check),
  and `neutral_csv` is optional (leave blank if sensor -Z is already aligned to limb axis).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
from itertools import product
from pathlib import Path
from typing import Dict, Optional

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "myokin_mpl_cache"))

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from p0_fk_smoothness import (
    DEFAULT_ALPHA,
    DEFAULT_FS,
    DEFAULT_LOWPASS_HZ,
    DEFAULT_LUA_M,
    NeutralPoseCalibration,
    analyze_3imu_gyro_trial,
    calibrate_static_neutral,
    compare_trial_pair,
)

REQUIRED_IMU_COLS = [
    "timestamp_s",
    "torso_qw", "torso_qx", "torso_qy", "torso_qz", "torso_gx", "torso_gy", "torso_gz",
    "ua_qw", "ua_qx", "ua_qy", "ua_qz", "ua_gx", "ua_gy", "ua_gz",
    "fa_qw", "fa_qx", "fa_qy", "fa_qz", "fa_gx", "fa_gy", "fa_gz",
]


def load_imu_csv(path: Path):
    df = pd.read_csv(path)
    missing = [c for c in REQUIRED_IMU_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"{path} missing required columns: {missing}")
    t = df["timestamp_s"].to_numpy(dtype=np.float64)
    dt = np.diff(t)
    if len(dt) < 8 or np.any(dt <= 0):
        raise ValueError(f"{path}: timestamp_s must be strictly increasing with >=9 rows")
    fs = float(1.0 / np.median(dt))
    q_t = df[["torso_qw", "torso_qx", "torso_qy", "torso_qz"]].to_numpy(dtype=np.float64)
    q_u = df[["ua_qw", "ua_qx", "ua_qy", "ua_qz"]].to_numpy(dtype=np.float64)
    q_f = df[["fa_qw", "fa_qx", "fa_qy", "fa_qz"]].to_numpy(dtype=np.float64)
    w_t = df[["torso_gx", "torso_gy", "torso_gz"]].to_numpy(dtype=np.float64)
    w_u = df[["ua_gx", "ua_gy", "ua_gz"]].to_numpy(dtype=np.float64)
    w_f = df[["fa_gx", "fa_gy", "fa_gz"]].to_numpy(dtype=np.float64)
    return fs, q_t, q_u, q_f, w_t, w_u, w_f


def evaluate_hardware_manifest(
    manifest_path: Path,
    out_dir: Path,
    gyro_units: str = "rad_s",
    alpha: float = DEFAULT_ALPHA,
    nominal_lua_m: float = DEFAULT_LUA_M,
    lowpass_hz: float = DEFAULT_LOWPASS_HZ,
    target_fs: float = DEFAULT_FS,
    is_dry_run_synthetic: bool = False,
) -> Dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(manifest_path)
    for col in ("subject", "session", "trial_id", "condition", "trial_csv"):
        if col not in manifest.columns:
            raise ValueError(f"manifest missing column: {col}")

    cal_cache: Dict[str, NeutralPoseCalibration] = {}
    results = {}
    trial_rows = []
    base_dir = manifest_path.parent

    for r in manifest.itertuples():
        ncsv = getattr(r, "neutral_csv", "")
        cal: Optional[NeutralPoseCalibration] = None
        if isinstance(ncsv, str) and ncsv.strip():
            npath = (base_dir / ncsv).resolve()
            key = str(npath)
            if key not in cal_cache:
                _, qt, qu, qf, _, _, _ = load_imu_csv(npath)
                cal_cache[key] = calibrate_static_neutral(qt, qu, qf)
            cal = cal_cache[key]

        tpath = (base_dir / str(r.trial_csv)).resolve()
        fs, qt, qu, qf, wt, wu, wf = load_imu_csv(tpath)
        res = analyze_3imu_gyro_trial(
            qt, qu, qf, wt, wu, wf,
            fs=fs, target_fs=target_fs, lowpass_hz=lowpass_hz,
            alpha=alpha, nominal_lua_m=nominal_lua_m,
            neutral_cal=cal, gyro_units=gyro_units,
            metadata=dict(subject=str(r.subject), session=str(r.session), condition=str(r.condition)),
        )
        results[str(r.trial_id)] = res
        sp_out = res.spans["Outward"]
        trial_rows.append(dict(
            subject=str(r.subject), session=str(r.session), trial_id=str(r.trial_id),
            condition=str(r.condition), native_fs_hz=round(fs, 2),
            duration_s=round(float(res.time_s[-1] - res.time_s[0]), 3),
            outward_duration_s=round((sp_out[1] - sp_out[0]) / res.fs, 3) if sp_out else np.nan,
            outward_sparc=res.sparc_by_phase["Outward"],
            outward_p10_m_s=res.p10_speed_by_phase["Outward"],
            overall_p10_m_s=float(np.percentile(res.speed_m_s, 10)),
            provenance="synthetic_pipeline_selftest_NOT_HARDWARE" if is_dry_run_synthetic else res.provenance,
        ))

    tdf = pd.DataFrame(trial_rows)
    tdf.to_csv(out_dir / "imu_trial_metrics.csv", index=False, encoding="utf-8-sig")

    # Within-(subject, session) smooth vs jerky pair concordance (expected: smooth SPARC > jerky SPARC)
    pair_rows = []
    for (subj, sess), g in tdf.groupby(["subject", "session"]):
        sm = g[g.condition == "smooth"]
        jk = g[g.condition == "jerky"]
        for s_row, j_row in product(sm.itertuples(), jk.itertuples()):
            cmp_res = compare_trial_pair(results[j_row.trial_id], results[s_row.trial_id], phase="Outward", abstain_threshold=0.0)
            # Expect second (smooth) > first (jerky)
            correct = float(cmp_res["verdict"] == "second_smoother") if cmp_res["judged"] else np.nan
            pair_rows.append(dict(
                subject=subj, session=sess, jerky_trial=j_row.trial_id, smooth_trial=s_row.trial_id,
                sparc_jerky=cmp_res["sparc_first"], sparc_smooth=cmp_res["sparc_second"],
                delta_smooth_minus_jerky=cmp_res["delta_second_minus_first"],
                verdict=cmp_res["verdict"], correct=correct,
            ))

    pdf = pd.DataFrame(pair_rows)
    pdf.to_csv(out_dir / "imu_smooth_vs_jerky_pairs.csv", index=False, encoding="utf-8-sig")

    by_subj = pdf.groupby("subject").correct.agg(["mean", "sum", "count"]) if len(pdf) else pd.DataFrame()
    macro_acc = float(by_subj["mean"].mean()) if len(by_subj) else float("nan")
    covered_subj = int(by_subj["mean"].notna().sum()) if len(by_subj) else 0
    total_subj = int(tdf[tdf.condition.isin(["smooth", "jerky"])].subject.nunique())
    mean_outward_p10 = float(tdf[tdf.condition.isin(["smooth", "jerky"])]["outward_p10_m_s"].mean())

    # True static noise floor from `condition == "rest"` trials (preferred)
    rest_rows = tdf[tdf.condition == "rest"]
    if len(rest_rows):
        rest_speeds = np.concatenate([results[tid].speed_m_s for tid in rest_rows.trial_id])
        rest_p90 = float(np.percentile(rest_speeds, 90))
        rest_median = float(np.median(rest_speeds))
        noise_floor_ok = rest_p90 <= 0.030
    else:
        rest_p90 = float("nan")
        rest_median = float("nan")
        noise_floor_ok = True  # Not tested without rest trials; flagged explicitly in summary

    # Re-donning repeatability across sessions (if >=2 sessions exist for any subject)
    redon_deltas = []
    for (subj, cond), g in tdf[tdf.condition.isin(["smooth", "jerky"])].groupby(["subject", "condition"]):
        sess_meds = g.groupby("session").outward_sparc.median()
        if len(sess_meds) >= 2:
            redon_deltas.append(float(sess_meds.max() - sess_meds.min()))
    mean_sep = float(pdf["delta_smooth_minus_jerky"].mean()) if len(pdf) else float("nan")
    redon_max_shift = float(np.mean(redon_deltas)) if redon_deltas else float("nan")
    redon_ok = (not np.isfinite(redon_max_shift)) or (np.isfinite(mean_sep) and mean_sep > 0 and redon_max_shift < 0.5 * mean_sep)

    # Gate verdict
    if np.isnan(macro_acc) or macro_acc < 0.75:
        gate = "STOP_SWITCH_TO_P1"
    elif macro_acc >= 0.90 and covered_subj == total_subj and noise_floor_ok and redon_ok:
        gate = "PASS_READY_FOR_LIVE_DEMO" if len(rest_rows) else "PASS_PENDING_REST_NOISE_CHECK"
    else:
        gate = "MARGINAL_INSPECT_CALIBRATION_AND_NOISE"

    summary = dict(
        provenance="synthetic_pipeline_selftest_NOT_HARDWARE" if is_dry_run_synthetic else "real_3imu_gyro_fk",
        gate_decision=gate,
        subjects_total=total_subj,
        subjects_covered=covered_subj,
        smooth_vs_jerky_pairs=len(pdf),
        patient_macro_concordance=round(macro_acc, 4) if np.isfinite(macro_acc) else None,
        mean_smooth_minus_jerky_sparc=round(mean_sep, 4) if np.isfinite(mean_sep) else None,
        rest_trials_count=int(len(rest_rows)),
        rest_speed_median_m_s=round(rest_median, 5) if np.isfinite(rest_median) else None,
        rest_speed_p90_m_s=round(rest_p90, 5) if np.isfinite(rest_p90) else None,
        mean_outward_p10_m_s=round(mean_outward_p10, 5) if np.isfinite(mean_outward_p10) else None,
        redonning_mean_session_shift=round(redon_max_shift, 4) if np.isfinite(redon_max_shift) else None,
        criteria=dict(
            pass_concordance_min=0.90,
            stop_concordance_below=0.75,
            max_rest_p90_m_s=0.030,
            max_redonning_shift_ratio=0.50,
        ),
    )
    (out_dir / "imu_gate_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def run_dry_run_selftest() -> None:
    """Verify CSV ingestion, static neutral calibration, gyro-FK, and gate evaluator end-to-end."""
    rng = np.random.default_rng(3201)
    fs = 100.0
    T = 300
    ts = np.arange(T) / fs

    def q_roty(ang):
        return np.column_stack([np.cos(-0.5 * ang), np.zeros_like(ang), np.sin(-0.5 * ang), np.zeros_like(ang)])

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        q_id = np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (50, 1))
        z3 = np.zeros((50, 3))
        neut = pd.DataFrame(
            np.column_stack([np.arange(50) / fs, q_id, z3, q_id, z3, q_id, z3]),
            columns=REQUIRED_IMU_COLS,
        )
        neut.to_csv(root / "neutral.csv", index=False)

        m_rows = []
        # Add static rest trial with realistic 0.2 deg/s MEMS gyro noise
        qt_r = np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (T, 1))
        wt_r = rng.normal(0, math.radians(0.2), (T, 3))
        wu_r = rng.normal(0, math.radians(0.2), (T, 3))
        wf_r = rng.normal(0, math.radians(0.2), (T, 3))
        pd.DataFrame(np.column_stack([ts, qt_r, wt_r, qt_r, wu_r, qt_r, wf_r]), columns=REQUIRED_IMU_COLS).to_csv(
            root / "S01_D1_rest_01.csv", index=False
        )
        m_rows.append(dict(subject="S01", session="D1", trial_id="S01_D1_rest_01", condition="rest",
                           trial_csv="S01_D1_rest_01.csv", neutral_csv="neutral.csv"))

        for subj in ("S01", "S02", "S03"):
            for sess in ("D1", "D2"):
                for cond in ("smooth", "jerky"):
                    for rep in (1, 2):
                        theta = 0.95 * np.sin(np.pi * ts / 3.0) ** 2
                        if cond == "jerky":
                            theta = theta + 0.06 * np.sin(2 * np.pi * 3.2 * ts) * np.sin(np.pi * ts / 3.0)
                        phi = 0.55 * np.sin(np.pi * ts / 3.0) ** 2
                        td = np.gradient(theta, 1.0 / fs)
                        pd_dot = np.gradient(phi, 1.0 / fs)
                        qt = np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (T, 1))
                        qu = q_roty(theta)
                        qf = q_roty(theta + phi)
                        wt = rng.normal(0, math.radians(0.2), (T, 3))
                        wu = np.column_stack([np.zeros(T), -td, np.zeros(T)]) + rng.normal(0, math.radians(0.2), (T, 3))
                        wf = np.column_stack([np.zeros(T), -(td + pd_dot), np.zeros(T)]) + rng.normal(0, math.radians(0.2), (T, 3))
                        tid = f"{subj}_{sess}_{cond}_{rep:02d}"
                        pd.DataFrame(
                            np.column_stack([ts, qt, wt, qu, wu, qf, wf]),
                            columns=REQUIRED_IMU_COLS,
                        ).to_csv(root / f"{tid}.csv", index=False)
                        m_rows.append(dict(subject=subj, session=sess, trial_id=tid, condition=cond,
                                           trial_csv=f"{tid}.csv", neutral_csv="neutral.csv"))
        pd.DataFrame(m_rows).to_csv(root / "manifest.csv", index=False)
        res = evaluate_hardware_manifest(root / "manifest.csv", root / "out", is_dry_run_synthetic=True)
        assert res["gate_decision"] == "PASS_READY_FOR_LIVE_DEMO", res
        assert res["patient_macro_concordance"] == 1.0
        assert res["rest_speed_p90_m_s"] < 0.005
        print("p0_imu_hardware_eval dry-run pipeline self-test PASSED (synthetic check only, NOT real hardware):")
        print(json.dumps(res, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, help="Path to 3-IMU recording manifest.csv")
    parser.add_argument("--output", type=Path, help="Directory to write IMU evaluation outputs")
    parser.add_argument("--gyro-units", choices=("rad_s", "deg_s"), default="rad_s")
    parser.add_argument("--alpha", type=float, default=DEFAULT_ALPHA)
    parser.add_argument("--lua-m", type=float, default=DEFAULT_LUA_M)
    parser.add_argument("--lowpass-hz", type=float, default=DEFAULT_LOWPASS_HZ)
    parser.add_argument("--dry-run-selftest", action="store_true", help="Run synthetic CSV pipeline self-test")
    args = parser.parse_args()

    if args.dry_run_selftest:
        run_dry_run_selftest()
        return
    if not args.manifest or not args.output:
        parser.error("Provide --manifest and --output, or use --dry-run-selftest")
    summary = evaluate_hardware_manifest(
        args.manifest, args.output, gyro_units=args.gyro_units,
        alpha=args.alpha, nominal_lua_m=args.lua_m, lowpass_hz=args.lowpass_hz,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
