"""P0 Physics-Informed Upper-Limb Phase Segmentation & SPARC Smoothness Engine.

Two explicitly tagged data paths (zero neural training parameters):
  1. Path A (provenance='public_optical_common9_offline'):
     Uses the exact 9-channel student kinematic interface `common9`
     ([ua_x, ua_y, ua_z, fa_x, fa_y, fa_z, elbow_flex_rad, trunk_pitch_deg, trunk_roll_deg])
     with textbook Winter (2009) forearm/upper-arm length ratio alpha = 0.785.
  2. Path B (provenance='real_3imu_gyro_fk'):
     For real 3-IMU wearable hardware (torso, upper arm, forearm). Uses static neutral-pose
     calibration + hardware gyroscope angular velocity cross-product
       v_rel_torso = L_ua * (omega_ua_rel x u_ua) + L_fa * (omega_fa_rel x u_fa)
     followed by 6 Hz zero-phase Butterworth filtering, avoiding orientation differentiation noise.

References:
  - SPARC: Balasubramanian et al. (2015), J NeuroEng Rehabil, DOI 10.1186/s12984-015-0090-9
  - Anthropometry: Winter (2009), Biomechanics and Motor Control of Human Movement (4th ed.)
    Upper arm = 0.186 * H, Forearm = 0.146 * H -> alpha = 0.146 / 0.186 = 0.785.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt

DEFAULT_FS = 50.0
DEFAULT_ALPHA = 0.785       # Winter (2009) forearm / upper-arm length ratio (0.146 / 0.186)
DEFAULT_LUA_M = 0.316       # Nominal 1.70 m adult upper-arm length (display scale only; SPARC invariant)
DEFAULT_CUTOFF_HZ = 10.0
DEFAULT_AMP_THRESH = 0.05
DEFAULT_LOWPASS_HZ = 6.0    # Matches optical marker 4th-order 6 Hz low-pass preprocessing
NUMERICAL_TIE_TOL = 1e-10
PHASES = ("Outward", "Apex", "Return")


# ---------------------------------------------------------------------------
# Core SPARC & excursion phase segmentation (exact protocol parity)
# ---------------------------------------------------------------------------
def compute_sparc(
    speed: np.ndarray,
    fs: float = DEFAULT_FS,
    cutoff: float = DEFAULT_CUTOFF_HZ,
    amplitude: float = DEFAULT_AMP_THRESH,
) -> float:
    """Adaptive-cutoff spectral arc length (padlevel=4), matching Code/task_features.py."""
    v = np.asarray(speed, dtype=np.float64)
    if v.ndim != 1 or len(v) < 8 or not np.isfinite(v).all() or np.sum(v) <= NUMERICAL_TIE_TOL:
        return float("nan")
    nfft = 2 ** (int(np.ceil(np.log2(len(v)))) + 4)
    spectrum = np.abs(np.fft.rfft(v, n=nfft))
    peak = float(spectrum.max())
    if peak <= NUMERICAL_TIE_TOL:
        return float("nan")
    spectrum /= peak
    freq = np.fft.rfftfreq(nfft, 1.0 / fs)
    eligible = np.flatnonzero((freq <= cutoff) & (spectrum >= amplitude))
    if not len(eligible) or eligible[-1] < 1:
        return float("nan")
    end = int(eligible[-1]) + 1
    f, mag = freq[:end], spectrum[:end]
    return -float(np.sqrt((np.diff(f) / f[-1]) ** 2 + np.diff(mag) ** 2).sum())


def find_phase_runs(labels: np.ndarray, phase_id: int) -> list[Tuple[int, int]]:
    mask = np.asarray(labels) == phase_id
    edges = np.diff(np.r_[False, mask, False].astype(np.int8))
    return list(zip(np.flatnonzero(edges == 1).tolist(), np.flatnonzero(edges == -1).tolist()))


def select_longest_span(labels: np.ndarray, phase_id: int) -> Optional[Tuple[int, int]]:
    segs = find_phase_runs(labels, phase_id)
    return max(segs, key=lambda s: s[1] - s[0]) if segs else None


def segment_phases_excursion(rel_wrist_xyz: np.ndarray, threshold_frac: float = 0.90) -> np.ndarray:
    """Outward (0) / Apex (1) / Return (2) by 90%-peak torso-relative excursion.

    Exact algebraic match to v3.2 `_make_phase_labels`, scale-invariant in upper-arm length.
    """
    r = np.asarray(rel_wrist_xyz, dtype=np.float64)
    if r.ndim != 2 or r.shape[1] != 3:
        raise ValueError("rel_wrist_xyz must have shape (T, 3)")
    exc = np.linalg.norm(r - r[0], axis=1)
    L = len(exc)
    labels = np.zeros(L, dtype=np.int64)
    pk = float(exc.max()) if L else 0.0
    if pk < 0.02 or L < 9:
        c1, c2 = L // 3, (2 * L) // 3
        labels[c1:c2] = 1
        labels[c2:] = 2
        return labels
    high = np.flatnonzero(exc >= threshold_frac * pk)
    i_enter = max(1, int(high[0]))
    i_exit = min(L - 2, max(i_enter + 1, int(high[-1])))
    labels[:i_enter] = 0
    labels[i_enter : i_exit + 1] = 1
    labels[i_exit + 1 :] = 2
    return labels


def _unit_rows(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-9)


def _zero_phase_lowpass(x: np.ndarray, cutoff_hz: float, fs: float, order: int = 4) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    if cutoff_hz <= 0 or cutoff_hz >= 0.49 * fs or len(arr) <= 3 * (order + 1):
        return arr.copy()
    sos = butter(order, cutoff_hz, fs=fs, output="sos")
    return sosfiltfilt(sos, arr, axis=0)


# ---------------------------------------------------------------------------
# Quaternion & rigid-body helpers for 3-IMU hardware (Path B)
# ---------------------------------------------------------------------------
def quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    """Convert unit quaternion(s) [w, x, y, z] of shape (..., 4) to rotation matrix (..., 3, 3)."""
    q = _unit_rows(np.asarray(q, dtype=np.float64))
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    R = np.empty(q.shape[:-1] + (3, 3), dtype=np.float64)
    R[..., 0, 0] = 1 - 2 * (y * y + z * z)
    R[..., 0, 1] = 2 * (x * y - z * w)
    R[..., 0, 2] = 2 * (x * z + y * w)
    R[..., 1, 0] = 2 * (x * y + z * w)
    R[..., 1, 1] = 1 - 2 * (x * x + z * z)
    R[..., 1, 2] = 2 * (y * z - x * w)
    R[..., 2, 0] = 2 * (x * z - y * w)
    R[..., 2, 1] = 2 * (y * z + x * w)
    R[..., 2, 2] = 1 - 2 * (x * x + y * y)
    return R


@dataclass
class NeutralPoseCalibration:
    """Static anatomical neutral-pose calibration for 3-IMU setup.

    During a 1-2 s neutral pose (upright seated/standing, arm relaxed straight down),
    stores the fixed anatomical segment-axis vector in each IMU's local sensor frame,
    plus the torso sensor-to-anatomical alignment matrix (optional).
    """
    ua_axis_in_sensor: np.ndarray      # (3,) unit vector pointing shoulder->elbow in upper-arm IMU local frame
    fa_axis_in_sensor: np.ndarray      # (3,) unit vector pointing elbow->wrist in forearm IMU local frame
    R_torso_align: np.ndarray          # (3, 3) maps torso sensor frame -> anatomical torso frame (if calibrated)
    note: str = "static_neutral_arm_down"


def calibrate_static_neutral(
    q_torso: np.ndarray,
    q_ua: np.ndarray,
    q_fa: np.ndarray,
    gravity_down_world: Sequence[float] = (0.0, 0.0, -1.0),
) -> NeutralPoseCalibration:
    """Estimate fixed sensor-to-segment axes from a static neutral recording (arm hanging downward).

    Parameters
    ----------
    q_torso, q_ua, q_fa : array-like of shape (N, 4) or (4,)
        Unit quaternions [w, x, y, z] mapping sensor-local vectors to world frame: v_world = R @ v_sensor.
    gravity_down_world : 3-vector
        Direction of downward vertical in the IMU world frame (default (0, 0, -1) for ENU/Z-up).
    """
    R_t = quat_to_rotmat(np.atleast_2d(q_torso))
    R_u = quat_to_rotmat(np.atleast_2d(q_ua))
    R_f = quat_to_rotmat(np.atleast_2d(q_fa))

    down_w = _unit_rows(np.asarray(gravity_down_world, dtype=np.float64))
    # In anatomical neutral, upper arm and forearm point along gravity_down_world:
    # v_sensor = R_sensor^T @ down_world
    ua_local = _unit_rows(np.mean(np.einsum("tji,j->ti", R_u, down_w), axis=0))
    fa_local = _unit_rows(np.mean(np.einsum("tji,j->ti", R_f, down_w), axis=0))
    # Align torso sensor frame so its Z-up matches -down_world (keep heading arbitrary; norm is yaw-invariant)
    R_t_mean = np.mean(R_t, axis=0)
    u_svd, _, vt_svd = np.linalg.svd(R_t_mean)
    R_t0 = u_svd @ vt_svd
    if np.linalg.det(R_t0) < 0:
        u_svd[:, -1] *= -1
        R_t0 = u_svd @ vt_svd
    return NeutralPoseCalibration(
        ua_axis_in_sensor=ua_local,
        fa_axis_in_sensor=fa_local,
        R_torso_align=R_t0.T,
    )


# ---------------------------------------------------------------------------
# Unified Trial Result & Pairwise Verdict
# ---------------------------------------------------------------------------
@dataclass
class TrialSmoothnessResult:
    provenance: str
    fs: float
    alpha: float
    nominal_lua_m: float
    time_s: np.ndarray
    speed_unit_per_s: np.ndarray       # Scale-free FK speed (upper-arm lengths / s)
    speed_m_s: np.ndarray              # Scaled by nominal_lua_m for visual m/s display (SPARC invariant)
    excursion_unit: np.ndarray         # Relative wrist excursion (upper-arm lengths)
    phase_labels: np.ndarray           # 0=Outward, 1=Apex, 2=Return
    spans: Dict[str, Optional[Tuple[int, int]]]
    sparc_by_phase: Dict[str, float]
    p10_speed_by_phase: Dict[str, float]
    metadata: Dict[str, object] = field(default_factory=dict)


def analyze_common9_trial(
    common9: np.ndarray,
    fs: float = DEFAULT_FS,
    alpha: float = DEFAULT_ALPHA,
    nominal_lua_m: float = DEFAULT_LUA_M,
    lowpass_hz: Optional[float] = None,
    metadata: Optional[Dict[str, object]] = None,
) -> TrialSmoothnessResult:
    """Path A: Zero-training FK smoothness & auto-segmentation from student `common9` input."""
    c9 = np.asarray(common9, dtype=np.float64)
    if c9.ndim != 2 or c9.shape[1] < 6:
        raise ValueError("common9 must have shape (T, >=6) with [ua_xyz, fa_xyz, ...]")
    ua = _unit_rows(c9[:, 0:3])
    fa = _unit_rows(c9[:, 3:6])
    if lowpass_hz is not None and lowpass_hz > 0:
        ua = _unit_rows(_zero_phase_lowpass(ua, lowpass_hz, fs))
        fa = _unit_rows(_zero_phase_lowpass(fa, lowpass_hz, fs))

    r_unit = ua + alpha * fa
    exc_unit = np.linalg.norm(r_unit - r_unit[0], axis=1)
    # Note: segment_phases_excursion checks pk < 0.02 in physical meters; scale by nominal_lua_m for threshold parity
    labels = segment_phases_excursion(r_unit * nominal_lua_m)
    v_unit = np.linalg.norm(np.gradient(r_unit, 1.0 / fs, axis=0), axis=1)
    v_ms = v_unit * nominal_lua_m

    spans: Dict[str, Optional[Tuple[int, int]]] = {}
    sparc_map: Dict[str, float] = {}
    p10_map: Dict[str, float] = {}
    for pi, pname in enumerate(PHASES):
        sp = select_longest_span(labels, pi)
        spans[pname] = sp
        if sp is not None:
            seg = v_ms[sp[0] : sp[1]]
            sparc_map[pname] = compute_sparc(seg, fs=fs)
            p10_map[pname] = float(np.percentile(seg, 10))
        else:
            sparc_map[pname] = float("nan")
            p10_map[pname] = float("nan")

    return TrialSmoothnessResult(
        provenance="public_optical_common9_offline",
        fs=float(fs),
        alpha=float(alpha),
        nominal_lua_m=float(nominal_lua_m),
        time_s=np.arange(len(c9), dtype=np.float64) / fs,
        speed_unit_per_s=v_unit,
        speed_m_s=v_ms,
        excursion_unit=exc_unit,
        phase_labels=labels,
        spans=spans,
        sparc_by_phase=sparc_map,
        p10_speed_by_phase=p10_map,
        metadata=dict(metadata or {}),
    )


def analyze_3imu_gyro_trial(
    q_torso: np.ndarray,
    q_ua: np.ndarray,
    q_fa: np.ndarray,
    omega_torso: np.ndarray,
    omega_ua: np.ndarray,
    omega_fa: np.ndarray,
    fs: float = 100.0,
    target_fs: Optional[float] = DEFAULT_FS,
    lowpass_hz: float = DEFAULT_LOWPASS_HZ,
    alpha: float = DEFAULT_ALPHA,
    nominal_lua_m: float = DEFAULT_LUA_M,
    neutral_cal: Optional[NeutralPoseCalibration] = None,
    gyro_units: str = "rad_s",
    omega_in_sensor_frame: bool = True,
    metadata: Optional[Dict[str, object]] = None,
) -> TrialSmoothnessResult:
    """Path B: Real 3-IMU gyro-direct FK smoothness & excursion segmentation.

    Computes torso-relative wrist velocity directly from hardware gyroscopes:
      omega_seg_rel_torso = R_torso^T @ (R_seg @ omega_seg - R_torso @ omega_torso)
      v_rel_torso = L_ua * (omega_ua_rel x u_ua_torso) + L_fa * (omega_fa_rel x u_fa_torso)
    and applies a 6 Hz zero-phase Butterworth filter, avoiding numerical differentiation of noisy orientations.
    """
    R_t = quat_to_rotmat(q_torso)
    R_u = quat_to_rotmat(q_ua)
    R_f = quat_to_rotmat(q_fa)
    scale = math.pi / 180.0 if gyro_units == "deg_s" else 1.0
    w_t = np.asarray(omega_torso, dtype=np.float64) * scale
    w_u = np.asarray(omega_ua, dtype=np.float64) * scale
    w_f = np.asarray(omega_fa, dtype=np.float64) * scale

    if neutral_cal is None:
        # Assume segment axis is sensor -Z if no neutral calibration was provided
        ua_axis = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        fa_axis = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    else:
        ua_axis = _unit_rows(neutral_cal.ua_axis_in_sensor)
        fa_axis = _unit_rows(neutral_cal.fa_axis_in_sensor)

    # World-frame unit segment vectors -> torso sensor frame
    ua_world = np.einsum("tij,j->ti", R_u, ua_axis)
    fa_world = np.einsum("tij,j->ti", R_f, fa_axis)
    ua_torso = _unit_rows(np.einsum("tji,tj->ti", R_t, ua_world))
    fa_torso = _unit_rows(np.einsum("tji,tj->ti", R_t, fa_world))

    # Low-pass orientations slightly for clean excursion & cross-product arm vectors
    ua_torso_lp = _unit_rows(_zero_phase_lowpass(ua_torso, lowpass_hz, fs))
    fa_torso_lp = _unit_rows(_zero_phase_lowpass(fa_torso, lowpass_hz, fs))

    # Angular velocities in world frame -> relative to torso -> expressed in torso frame
    if omega_in_sensor_frame:
        wt_world = np.einsum("tij,tj->ti", R_t, w_t)
        wu_world = np.einsum("tij,tj->ti", R_u, w_u)
        wf_world = np.einsum("tij,tj->ti", R_f, w_f)
    else:
        wt_world, wu_world, wf_world = w_t, w_u, w_f

    w_ua_rel_torso = np.einsum("tji,tj->ti", R_t, wu_world - wt_world)
    w_fa_rel_torso = np.einsum("tji,tj->ti", R_t, wf_world - wt_world)

    # Gyro-direct relative wrist velocity vector (unit-upper-arm scale), then 6 Hz zero-phase lowpass
    v_vec_unit = np.cross(w_ua_rel_torso, ua_torso_lp) + alpha * np.cross(w_fa_rel_torso, fa_torso_lp)
    v_vec_unit = _zero_phase_lowpass(v_vec_unit, lowpass_hz, fs)
    r_unit = ua_torso_lp + alpha * fa_torso_lp

    out_fs = float(fs)
    if target_fs is not None and abs(target_fs - fs) > 1e-6:
        # Clean integer/rational resampling to match 50 Hz protocol
        up = int(round(target_fs * 10))
        down = int(round(fs * 10))
        g = math.gcd(up, down)
        v_vec_unit = resample_poly(v_vec_unit, up // g, down // g, axis=0)
        r_unit = resample_poly(r_unit, up // g, down // g, axis=0)
        out_fs = float(target_fs)

    v_unit = np.linalg.norm(v_vec_unit, axis=1)
    v_ms = v_unit * nominal_lua_m
    exc_unit = np.linalg.norm(r_unit - r_unit[0], axis=1)
    labels = segment_phases_excursion(r_unit * nominal_lua_m)

    spans: Dict[str, Optional[Tuple[int, int]]] = {}
    sparc_map: Dict[str, float] = {}
    p10_map: Dict[str, float] = {}
    for pi, pname in enumerate(PHASES):
        sp = select_longest_span(labels, pi)
        spans[pname] = sp
        if sp is not None:
            seg = v_ms[sp[0] : sp[1]]
            sparc_map[pname] = compute_sparc(seg, fs=out_fs)
            p10_map[pname] = float(np.percentile(seg, 10))
        else:
            sparc_map[pname] = float("nan")
            p10_map[pname] = float("nan")

    return TrialSmoothnessResult(
        provenance="real_3imu_gyro_fk",
        fs=out_fs,
        alpha=float(alpha),
        nominal_lua_m=float(nominal_lua_m),
        time_s=np.arange(len(v_ms), dtype=np.float64) / out_fs,
        speed_unit_per_s=v_unit,
        speed_m_s=v_ms,
        excursion_unit=exc_unit,
        phase_labels=labels,
        spans=spans,
        sparc_by_phase=sparc_map,
        p10_speed_by_phase=p10_map,
        metadata=dict(metadata or {}),
    )


def compare_trial_pair(
    res_first: TrialSmoothnessResult,
    res_second: TrialSmoothnessResult,
    phase: str = "Outward",
    abstain_threshold: float = 0.0,
) -> Dict[str, object]:
    """Compare two trials from the same subject (second minus first).

    Higher (less negative) SPARC means smoother. Separates numerical ties (<=1e-10)
    from active abstention ('indistinguishable' when |delta| < abstain_threshold).
    """
    s1 = res_first.sparc_by_phase.get(phase, float("nan"))
    s2 = res_second.sparc_by_phase.get(phase, float("nan"))
    if not np.isfinite(s1) or not np.isfinite(s2):
        return dict(
            phase=phase, sparc_first=s1, sparc_second=s2, delta_second_minus_first=float("nan"),
            abs_delta=float("nan"), threshold=abstain_threshold,
            verdict="unavailable", verdict_zh="无法评估", judged=False,
        )
    delta = float(s2 - s1)
    abs_d = abs(delta)
    if abs_d <= NUMERICAL_TIE_TOL:
        verdict, verdict_zh, judged = "tie", "数值平局", True
    elif abstain_threshold > 0.0 and abs_d < abstain_threshold:
        verdict, verdict_zh, judged = "indistinguishable", "难以区分", False
    elif delta > 0:
        verdict, verdict_zh, judged = "second_smoother", "第二次更平滑", True
    else:
        verdict, verdict_zh, judged = "first_smoother", "第一次更平滑", True
    return dict(
        phase=phase,
        sparc_first=float(s1),
        sparc_second=float(s2),
        delta_second_minus_first=delta,
        abs_delta=abs_d,
        threshold=float(abstain_threshold),
        verdict=verdict,
        verdict_zh=verdict_zh,
        judged=judged,
        provenance_first=res_first.provenance,
        provenance_second=res_second.provenance,
    )


# ---------------------------------------------------------------------------
# Built-in self-verification unit tests (analytic signals only)
# ---------------------------------------------------------------------------
def run_unit_tests() -> None:
    # 1. SPARC scale invariance & edge cases
    t = np.linspace(0, 2.0, 100)
    bell = np.exp(-((t - 1.0) / 0.35) ** 2)
    assert np.isclose(compute_sparc(bell), compute_sparc(2.7 * bell), atol=1e-12)
    assert np.isnan(compute_sparc(np.zeros(100)))
    assert np.isnan(compute_sparc(np.ones(7)))

    # 2. Analytic synthetic arm reach: verify common9 Path A vs 3-IMU Gyro-Direct Path B identity
    fs = 50.0
    T = 150
    ts = np.arange(T) / fs
    theta = 0.9 * np.sin(np.pi * ts / 3.0) ** 2       # smooth shoulder elevation (rad)
    theta_dot = np.gradient(theta, 1.0 / fs)
    phi = 0.6 * np.sin(np.pi * ts / 3.0) ** 2         # smooth elbow flexion (rad)
    phi_dot = np.gradient(phi, 1.0 / fs)

    # Upper arm rotates in X-Z plane around +Y axis from -Z toward +X:
    # u_ua = [sin(theta), 0, -cos(theta)], omega_ua = [0, -theta_dot, 0] (check: omega x u = [cos*theta_dot, 0, sin*theta_dot])
    ua = np.column_stack([np.sin(theta), np.zeros(T), -np.cos(theta)])
    fa = np.column_stack([np.sin(theta + phi), np.zeros(T), -np.cos(theta + phi)])
    c9 = np.column_stack([ua, fa, phi, np.zeros(T), np.zeros(T)])

    # Exact quaternions for rotation about Y by -angle: q = [cos(-a/2), 0, sin(-a/2), 0]
    def q_roty(ang):
        return np.column_stack([np.cos(-0.5 * ang), np.zeros_like(ang), np.sin(-0.5 * ang), np.zeros_like(ang)])

    q_torso = np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (T, 1))
    q_ua = q_roty(theta)
    q_fa = q_roty(theta + phi)
    w_torso = np.zeros((T, 3))
    w_ua = np.column_stack([np.zeros(T), -theta_dot, np.zeros(T)])
    w_fa = np.column_stack([np.zeros(T), -(theta_dot + phi_dot), np.zeros(T)])

    cal = calibrate_static_neutral(q_torso[:5], q_ua[:5], q_fa[:5])
    res_a1 = analyze_common9_trial(c9, fs=fs, nominal_lua_m=0.30)
    res_a2 = analyze_common9_trial(c9, fs=fs, nominal_lua_m=0.42)
    res_b = analyze_3imu_gyro_trial(
        q_torso, q_ua, q_fa, w_torso, w_ua, w_fa,
        fs=fs, target_fs=fs, lowpass_hz=0.0, neutral_cal=cal, nominal_lua_m=0.30,
    )
    # Scale invariance in L_ua for SPARC
    assert np.isclose(res_a1.sparc_by_phase["Outward"], res_a2.sparc_by_phase["Outward"], atol=1e-12)
    # Path A vs Path B speed & SPARC exact match on clean analytic motion
    assert np.max(np.abs(res_a1.speed_m_s - res_b.speed_m_s)) < 1e-3
    assert np.isclose(res_a1.sparc_by_phase["Outward"], res_b.sparc_by_phase["Outward"], atol=1e-3)

    # 3. Pair comparison: swap symmetry + abstention separation
    # Make a rougher second trial by adding a 3 Hz submovement ripple
    theta2 = theta + 0.08 * np.sin(2 * np.pi * 3.0 * ts) * np.sin(np.pi * ts / 3.0)
    ua2 = np.column_stack([np.sin(theta2), np.zeros(T), -np.cos(theta2)])
    fa2 = np.column_stack([np.sin(theta2 + phi), np.zeros(T), -np.cos(theta2 + phi)])
    res_rough = analyze_common9_trial(np.column_stack([ua2, fa2, phi, np.zeros(T), np.zeros(T)]), fs=fs)

    cmp_12 = compare_trial_pair(res_a1, res_rough, phase="Outward", abstain_threshold=0.0)
    cmp_21 = compare_trial_pair(res_rough, res_a1, phase="Outward", abstain_threshold=0.0)
    assert cmp_12["verdict"] == "first_smoother" and cmp_21["verdict"] == "second_smoother"
    assert np.isclose(cmp_12["delta_second_minus_first"], -cmp_21["delta_second_minus_first"], atol=1e-12)
    cmp_abst = compare_trial_pair(res_a1, res_rough, phase="Outward", abstain_threshold=abs(cmp_12["delta_second_minus_first"]) + 0.5)
    assert cmp_abst["verdict"] == "indistinguishable" and not cmp_abst["judged"]
    cmp_tie = compare_trial_pair(res_a1, res_a2, phase="Outward", abstain_threshold=0.0)
    assert cmp_tie["verdict"] == "tie" and cmp_tie["judged"]
    print("p0_fk_smoothness unit tests PASSED (scale invariance, Path A==Path B gyro identity, swap & abstention checks).")


if __name__ == "__main__":
    run_unit_tests()
