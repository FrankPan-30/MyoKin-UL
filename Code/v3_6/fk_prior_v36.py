"""V3.6 physics-prior student inputs, architecture, and frozen V3.5 reference loader.

All kinematic priors are deterministic transforms of the student's existing `common9`
input only (zero optical wrist coordinates, zero arm-length labels, zero test leakage).

Key targeted fixes over the new V3.5 (FK_prior) baseline:
  1. Boundary-gated, zero-init, L2-regularized phase residual: prevents unconstrained neural
     phase logits from hijacking frames deep inside Outward/Return (eliminating the ST08 800 ms
     early cutoff & ST02 38-frame flips), while allowing fine boundary refinement near 90% excursion.
  2. Physics-coupled trial scalar head: feeds deterministic `fk_exc_max_z` alongside `fk_path_z`
     PLUS the student's own forward-curve physical priors (`curve_td_peak`, `curve_wrist_path`,
     `curve_td_peak / (s_trial * fk_exc_max + curve_td_peak)`) into `trial_head`, coupled with
     mild consistency (`CONS_WEIGHT = 0.05`) to protect BA affected `trunk_comp_ratio` and
     shrink the curve/scalar gap.
  3. Speed-aware residual L2 regularization + signed trunk pitch/roll velocity (`dp_dt, dr_dt`):
     keeps near-zero speed frames strictly zero-floor (protecting SPARC & HM Apex) while letting
     moving trunk-lean frames compensate sternum translation more freely.
  4. Post-ramp checkpoint selection (in workflow.py): prevents Fold-4-style early stopping at
     epoch 5 before the curve-amplitude loss warmup finishes.
"""

import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

FK_ALPHA = 0.785          # Winter (2009) forearm / upper-arm length ratio (0.146 / 0.186)
FK_LUA_M = 0.316          # Nominal 1.70 m adult upper-arm length (scaling absorbed by learned s_trial)

# Frozen V3.5 constants (strictly for V35_ref baseline verification & inference)
V35_W_RESID_L2 = 0.15
V35_FK_CONT_DIM = 4       # [v_fk_ms, exc_norm, dexc_dt, trunk_ang_spd]
V35_FK_MOTION_DIM = 13    # common9 (9) + fk_cont (4)

# New V3.6 constants
V36_W_RESID_L2 = 0.08     # Base speed-residual L2 (boosted 3x near zero speed via low-speed gate)
V36_LOW_SPEED_TAU = 0.12  # m/s scale for low-speed zero-floor protection
V36_W_PHASE_RESID_L2 = 0.05  # Regularizes boundary-gated phase logits
V36_PHASE_GATE_CENTER = 0.75 # Normalized excursion center for boundary-refinement gate
V36_PHASE_GATE_WIDTH = 0.05  # Smooth transition width (~0 below 0.65, ~1 above 0.85)
V36_FK_CONT_DIM = 6       # [v_fk_ms, exc_norm, dexc_dt, trunk_ang_spd, dp_dt, dr_dt]
V36_FK_MOTION_DIM = 15    # common9 (9) + fk_cont_v36 (6)


def _fk_phase_labels(rel_xyz):
    exc = np.linalg.norm(rel_xyz - rel_xyz[0], axis=1)
    L = len(exc)
    labels = np.zeros(L, dtype=np.int64)
    pk = float(exc.max()) if L else 0.0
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


# ---------------------------------------------------------------------------
# Frozen V3.5 priors & architecture (strictly for loading V35_ref unchanged)
# ---------------------------------------------------------------------------

def compute_v35_fk_priors(common9_pad, lengths, hz=50, alpha=FK_ALPHA, lua_m=FK_LUA_M):
    """Exact frozen V3.5 deterministic priors from common9 (for V35_ref reuse)."""
    n, max_t, ch = common9_pad.shape
    if ch != 9:
        raise ValueError(f"Expected common9 with 9 channels, got {ch}")
    fk_cont = np.zeros((n, max_t, V35_FK_CONT_DIM), dtype=np.float32)
    fk_speed_raw = np.zeros((n, max_t), dtype=np.float32)
    fk_phase_oh = np.zeros((n, max_t, 3), dtype=np.float32)
    fk_path_m = np.zeros((n, 1), dtype=np.float32)
    dt = 1.0 / float(hz)
    for i in range(n):
        L = int(lengths[i])
        c9 = np.asarray(common9_pad[i, :L], dtype=np.float64)
        ua = c9[:, 0:3] / np.maximum(np.linalg.norm(c9[:, 0:3], axis=1, keepdims=True), 1e-8)
        fa = c9[:, 3:6] / np.maximum(np.linalg.norm(c9[:, 3:6], axis=1, keepdims=True), 1e-8)
        rel = lua_m * (ua + alpha * fa)
        v_fk = np.linalg.norm(np.gradient(rel, dt, axis=0), axis=1)
        exc = np.linalg.norm(rel - rel[0], axis=1)
        exc_norm = exc / max(float(exc.max()), 1e-4)
        dexc = np.gradient(exc_norm, dt)
        dp = np.gradient(c9[:, 7], dt)
        dr = np.gradient(c9[:, 8], dt)
        w_trunk = np.sqrt(dp * dp + dr * dr)
        lbl = _fk_phase_labels(rel)
        fk_speed_raw[i, :L] = v_fk.astype(np.float32)
        fk_cont[i, :L, 0] = v_fk
        fk_cont[i, :L, 1] = exc_norm
        fk_cont[i, :L, 2] = dexc
        fk_cont[i, :L, 3] = w_trunk
        for c in range(3):
            fk_phase_oh[i, :L, c] = (lbl == c).astype(np.float32)
        fk_path_m[i, 0] = float(np.sum((v_fk[:-1] + v_fk[1:]) * 0.5 * dt)) if L >= 2 else 0.0
    return dict(fk_cont=fk_cont, fk_speed_raw=fk_speed_raw, fk_phase_oh=fk_phase_oh, fk_path_m=fk_path_m)


def fit_v35_fk_scalers(fk_priors, lengths, tr_idx):
    cat = np.concatenate([fk_priors["fk_cont"][i, : int(lengths[i])] for i in tr_idx], axis=0)
    cont_mu = cat.mean(axis=0).astype(np.float32)
    cont_sd = np.maximum(cat.std(axis=0), 1e-6).astype(np.float32)
    p_tr = fk_priors["fk_path_m"][tr_idx]
    path_mu = p_tr.mean(axis=0).astype(np.float32)
    path_sd = np.maximum(p_tr.std(axis=0), 1e-6).astype(np.float32)
    return dict(fk_cont=(cont_mu, cont_sd), fk_path=(path_mu, path_sd))


def augment_batch_v35(batch, indices, lengths, fk_priors, scalers, device):
    out = dict(batch)
    bsz, max_t = batch["valid"].shape
    cont_mu, cont_sd = scalers["fk_cont"]
    path_mu, path_sd = scalers["fk_path"]
    speed_sd = float(scalers["dense_sd"][1])
    fk_z = np.zeros((bsz, max_t, V35_FK_CONT_DIM), dtype=np.float32)
    fk_spd_s = np.zeros((bsz, max_t), dtype=np.float32)
    fk_ph = np.zeros((bsz, max_t, 3), dtype=np.float32)
    fk_pz = ((fk_priors["fk_path_m"][indices] - path_mu) / path_sd).astype(np.float32)
    for bi, idx in enumerate(indices):
        L = int(lengths[idx])
        fk_z[bi, :L] = (fk_priors["fk_cont"][idx, :L] - cont_mu) / cont_sd
        fk_spd_s[bi, :L] = fk_priors["fk_speed_raw"][idx, :L] / speed_sd
        fk_ph[bi, :L] = fk_priors["fk_phase_oh"][idx, :L]
    out["common13"] = torch.cat([batch["common9"], torch.from_numpy(fk_z).to(device)], dim=-1)
    out["fk_speed_scaled"] = torch.from_numpy(fk_spd_s).to(device)
    out["fk_phase_oh"] = torch.from_numpy(fk_ph).to(device)
    out["fk_path_z"] = torch.from_numpy(fk_pz).to(device)
    return out


class FKPriorStudentNet(nn.Module):
    """Exact frozen V3.5 architecture retained solely to load & evaluate V35_ref checkpoints."""

    def __init__(self, motion_ch=V35_FK_MOTION_DIM, emg_ch=6, n_tasks=3, width=20, latent=24,
                 n_trial_targets=3, phys_dim=0, use_emg=True, dropout=0.25, seq_encoder_cls=None):
        super().__init__()
        if seq_encoder_cls is None:
            seq_encoder_cls = SeqBranchEncoder
        self.use_emg = use_emg
        self.phys_dim = phys_dim
        self.motion_enc = seq_encoder_cls(motion_ch, width, dropout)
        self.emg_enc = seq_encoder_cls(emg_ch, width, dropout) if use_emg else None
        self.task_emb = nn.Embedding(n_tasks, 8)
        fuse_in = (4 * width if use_emg else 2 * width) + 8
        self.frame_fuse = nn.Sequential(nn.Linear(fuse_in, latent), nn.LayerNorm(latent), nn.GELU())
        self.motion_recon = nn.Linear(latent, 9)
        self.emg_recon = nn.Linear(latent, emg_ch) if use_emg else None
        self.td_head = nn.Sequential(nn.Dropout(dropout), nn.Linear(latent, latent // 2), nn.GELU(), nn.Linear(latent // 2, 1))
        self.speed_resid_head = nn.Sequential(nn.Dropout(dropout), nn.Linear(latent, latent // 2), nn.GELU(), nn.Linear(latent // 2, 1))
        nn.init.zeros_(self.speed_resid_head[-1].weight)
        nn.init.zeros_(self.speed_resid_head[-1].bias)
        self.phase_head = nn.Sequential(nn.Dropout(dropout), nn.Linear(latent, latent // 2), nn.GELU(), nn.Linear(latent // 2, 3))
        self.phase_prior_gain = nn.Parameter(torch.tensor(3.0))
        head_in = 3 * latent + 8 + phys_dim + 1
        self.trial_head = nn.Sequential(nn.Dropout(dropout), nn.Linear(head_in, latent), nn.GELU(), nn.Linear(latent, n_trial_targets))
        self.speed_scale_head = nn.Sequential(nn.Dropout(dropout), nn.Linear(head_in, latent // 2), nn.GELU(), nn.Linear(latent // 2, 1))
        nn.init.zeros_(self.speed_scale_head[-1].weight)
        nn.init.constant_(self.speed_scale_head[-1].bias, math.log(math.e - 1.0))

    def pool3(self, seq, lengths_cpu):
        pooled = []
        for i, L in enumerate(lengths_cpu.tolist()):
            seg = seq[i, :L]
            c1, c2 = max(1, L // 3), max(max(1, L // 3) + 1, (2 * L) // 3)
            pooled.append(torch.cat([seg[:c1].mean(0), seg[c1:c2].mean(0), seg[c2:].mean(0) if c2 < L else seg[-1]], 0))
        return torch.stack(pooled, dim=0)

    def forward(self, batch, motion_key="common13", emg_key="emg6", masks=None):
        valid, lengths_cpu = batch["valid"], batch["lengths"]
        max_t = valid.shape[1]
        if masks is None:
            z = torch.zeros_like(valid)
            masks = (z, z)
        hm = self.motion_enc(batch[motion_key], masks[0], lengths_cpu, max_t)
        t_emb = self.task_emb(batch["task_id"])
        t_seq = t_emb[:, None, :].expand(-1, max_t, -1)
        if self.use_emg and emg_key is not None:
            he = self.emg_enc(batch[emg_key], masks[1], lengths_cpu, max_t)
            fused = torch.cat([hm, he, t_seq], dim=-1)
        else:
            fused = torch.cat([hm, t_seq], dim=-1)
        h_frame = self.frame_fuse(fused).masked_fill(~valid[..., None], 0.0)
        trial_feat = self.pool3(h_frame, lengths_cpu)
        head_parts = [trial_feat, t_emb] + ([batch["phys"]] if self.phys_dim > 0 else []) + [batch["fk_path_z"]]
        head_in = torch.cat(head_parts, dim=-1)
        pred_td = F.softplus(self.td_head(h_frame))
        s_trial = F.softplus(self.speed_scale_head(head_in)).clamp(0.4, 2.5)
        delta_v = self.speed_resid_head(h_frame).squeeze(-1)
        pred_speed = F.relu(s_trial * batch["fk_speed_scaled"] + delta_v)
        pred_dense = torch.cat([pred_td, pred_speed[..., None]], dim=-1)
        phase_logits = self.phase_head(h_frame) + self.phase_prior_gain * batch["fk_phase_oh"]
        pred_trial_z = self.trial_head(head_in)
        return {
            "h_frame": h_frame, "trial_feat": trial_feat, "pred_dense": pred_dense,
            "phase_logits": phase_logits, "pred_trial_z": pred_trial_z,
            "recon_m": self.motion_recon(h_frame),
            "recon_e": self.emg_recon(h_frame) if (self.use_emg and emg_key is not None) else None,
            "speed_scale": s_trial, "speed_resid": delta_v,
        }


def v35_fk_prior_protocol(alpha=FK_ALPHA, lua_m=FK_LUA_M, resid_l2=V35_W_RESID_L2):
    return dict(
        version="v3.5_fk_prior_residual_v1",
        alpha=float(alpha),
        nominal_lua_m=float(lua_m),
        resid_l2_weight=float(resid_l2),
        kd_on_wrist_speed=False,
        kd_on_phase=False,
        kd_on_td_curve=True,
        kd_on_features=True,
        kd_on_trial_scalars=True,
        fk_path_in_trial_head=True,
    )


# ---------------------------------------------------------------------------
# New V3.6 priors & architecture (FK_v36)
# ---------------------------------------------------------------------------

def compute_v36_fk_priors(common9_pad, lengths, hz=50, alpha=FK_ALPHA, lua_m=FK_LUA_M):
    """Deterministic common9-only V3.6 priors: 6 continuous channels + 2 scalar priors [path, exc_max]."""
    n, max_t, ch = common9_pad.shape
    if ch != 9:
        raise ValueError(f"Expected common9 with 9 channels, got {ch}")
    fk_cont = np.zeros((n, max_t, V36_FK_CONT_DIM), dtype=np.float32)
    fk_speed_raw = np.zeros((n, max_t), dtype=np.float32)
    fk_exc_norm = np.zeros((n, max_t), dtype=np.float32)
    fk_phase_oh = np.zeros((n, max_t, 3), dtype=np.float32)
    fk_scalars = np.zeros((n, 2), dtype=np.float32)  # [fk_path_m, fk_exc_max_m]
    dt = 1.0 / float(hz)
    for i in range(n):
        L = int(lengths[i])
        c9 = np.asarray(common9_pad[i, :L], dtype=np.float64)
        ua = c9[:, 0:3] / np.maximum(np.linalg.norm(c9[:, 0:3], axis=1, keepdims=True), 1e-8)
        fa = c9[:, 3:6] / np.maximum(np.linalg.norm(c9[:, 3:6], axis=1, keepdims=True), 1e-8)
        rel = lua_m * (ua + alpha * fa)
        v_fk = np.linalg.norm(np.gradient(rel, dt, axis=0), axis=1)
        exc = np.linalg.norm(rel - rel[0], axis=1)
        exc_max = max(float(exc.max()), 1e-4)
        exc_norm = exc / exc_max
        dexc = np.gradient(exc_norm, dt)
        dp = np.gradient(c9[:, 7], dt)
        dr = np.gradient(c9[:, 8], dt)
        w_trunk = np.sqrt(dp * dp + dr * dr)
        lbl = _fk_phase_labels(rel)

        fk_speed_raw[i, :L] = v_fk.astype(np.float32)
        fk_exc_norm[i, :L] = exc_norm.astype(np.float32)
        fk_cont[i, :L, 0] = v_fk
        fk_cont[i, :L, 1] = exc_norm
        fk_cont[i, :L, 2] = dexc
        fk_cont[i, :L, 3] = w_trunk
        fk_cont[i, :L, 4] = dp
        fk_cont[i, :L, 5] = dr
        for c in range(3):
            fk_phase_oh[i, :L, c] = (lbl == c).astype(np.float32)
        fk_scalars[i, 0] = float(np.sum((v_fk[:-1] + v_fk[1:]) * 0.5 * dt)) if L >= 2 else 0.0
        fk_scalars[i, 1] = exc_max
    return dict(
        fk_cont=fk_cont,
        fk_speed_raw=fk_speed_raw,
        fk_exc_norm=fk_exc_norm,
        fk_phase_oh=fk_phase_oh,
        fk_scalars=fk_scalars,
    )


def fit_v36_fk_scalers(fk_priors, lengths, tr_idx):
    """Fit-only standardization stats for the 6 V3.6 FK channels and 2 FK scalar priors."""
    cat = np.concatenate([fk_priors["fk_cont"][i, : int(lengths[i])] for i in tr_idx], axis=0)
    cont_mu = cat.mean(axis=0).astype(np.float32)
    cont_sd = np.maximum(cat.std(axis=0), 1e-6).astype(np.float32)
    sc = fk_priors["fk_scalars"][tr_idx]
    sc_mu = sc.mean(axis=0).astype(np.float32)
    sc_sd = np.maximum(sc.std(axis=0), 1e-6).astype(np.float32)
    return dict(fk_cont_v36=(cont_mu, cont_sd), fk_scalars_v36=(sc_mu, sc_sd))


def augment_batch_v36(batch, indices, lengths, fk_priors, scalers, device):
    """Attach common15, boundary-gate exc_norm, speed priors, FK scalars and fit-only target stats."""
    out = dict(batch)
    bsz, max_t = batch["valid"].shape
    c_mu, c_sd = scalers["fk_cont_v36"]
    s_mu, s_sd = scalers["fk_scalars_v36"]
    speed_sd = float(scalers["dense_sd"][1])

    fk_z = np.zeros((bsz, max_t, V36_FK_CONT_DIM), dtype=np.float32)
    fk_spd_raw = np.zeros((bsz, max_t), dtype=np.float32)
    fk_spd_s = np.zeros((bsz, max_t), dtype=np.float32)
    fk_en = np.zeros((bsz, max_t), dtype=np.float32)
    fk_ph = np.zeros((bsz, max_t, 3), dtype=np.float32)
    for bi, idx in enumerate(indices):
        L = int(lengths[idx])
        fk_z[bi, :L] = (fk_priors["fk_cont"][idx, :L] - c_mu) / c_sd
        fk_spd_raw[bi, :L] = fk_priors["fk_speed_raw"][idx, :L]
        fk_spd_s[bi, :L] = fk_priors["fk_speed_raw"][idx, :L] / speed_sd
        fk_en[bi, :L] = fk_priors["fk_exc_norm"][idx, :L]
        fk_ph[bi, :L] = fk_priors["fk_phase_oh"][idx, :L]

    fk_sc_raw = fk_priors["fk_scalars"][indices].astype(np.float32)
    fk_sc_z = ((fk_sc_raw - s_mu) / s_sd).astype(np.float32)

    out["common15"] = torch.cat([batch["common9"], torch.from_numpy(fk_z).to(device)], dim=-1)
    out["fk_speed_raw"] = torch.from_numpy(fk_spd_raw).to(device)
    out["fk_speed_scaled"] = torch.from_numpy(fk_spd_s).to(device)
    out["fk_exc_norm"] = torch.from_numpy(fk_en).to(device)
    out["fk_phase_oh"] = torch.from_numpy(fk_ph).to(device)
    out["fk_scalars_raw"] = torch.from_numpy(fk_sc_raw).to(device)
    out["fk_scalars_z"] = torch.from_numpy(fk_sc_z).to(device)
    out["y_mu"] = torch.as_tensor(scalers["y_trial"][0], dtype=torch.float32, device=device)
    out["y_sd"] = torch.as_tensor(scalers["y_trial"][1], dtype=torch.float32, device=device)
    out["dense_sd"] = torch.as_tensor(scalers["dense_sd"], dtype=torch.float32, device=device)
    return out


class V36StudentNet(nn.Module):
    """V3.6 physics-prior residual student with boundary-gated phase & curve-coupled scalar head."""

    def __init__(
        self,
        motion_ch=V36_FK_MOTION_DIM,
        emg_ch=6,
        n_tasks=3,
        width=20,
        latent=24,
        n_trial_targets=3,
        phys_dim=0,
        use_emg=True,
        dropout=0.25,
        hz=50,
        seq_encoder_cls=None,
    ):
        super().__init__()
        if seq_encoder_cls is None:
            seq_encoder_cls = SeqBranchEncoder
        self.use_emg = use_emg
        self.phys_dim = phys_dim
        self.hz = float(hz)
        self.motion_enc = seq_encoder_cls(motion_ch, width, dropout)
        self.emg_enc = seq_encoder_cls(emg_ch, width, dropout) if use_emg else None
        self.task_emb = nn.Embedding(n_tasks, 8)

        fuse_in = (4 * width if use_emg else 2 * width) + 8
        self.frame_fuse = nn.Sequential(nn.Linear(fuse_in, latent), nn.LayerNorm(latent), nn.GELU())
        self.motion_recon = nn.Linear(latent, 9)  # Reconstructs original common9 channels
        self.emg_recon = nn.Linear(latent, emg_ch) if use_emg else None

        self.td_head = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(latent, latent // 2), nn.GELU(), nn.Linear(latent // 2, 1),
        )
        self.speed_resid_head = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(latent, latent // 2), nn.GELU(), nn.Linear(latent // 2, 1),
        )
        nn.init.zeros_(self.speed_resid_head[-1].weight)
        nn.init.zeros_(self.speed_resid_head[-1].bias)

        # Boundary-gated, zero-initialized phase residual head (eliminates mid-Outward false flips)
        self.phase_head = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(latent, latent // 2), nn.GELU(), nn.Linear(latent // 2, 3),
        )
        nn.init.zeros_(self.phase_head[-1].weight)
        nn.init.zeros_(self.phase_head[-1].bias)
        self.phase_prior_gain = nn.Parameter(torch.tensor(3.5))

        base_in = 3 * latent + 8 + phys_dim + 2  # +2 for fk_scalars_z [fk_path_z, fk_exc_max_z]
        self.speed_scale_head = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(base_in, latent // 2), nn.GELU(), nn.Linear(latent // 2, 1),
        )
        nn.init.zeros_(self.speed_scale_head[-1].weight)
        nn.init.constant_(self.speed_scale_head[-1].bias, math.log(math.e - 1.0))  # softplus -> 1.0

        # Physics-coupled trial head: receives base_in + 3 own-curve scalar priors [td_pk_z, path_z, ratio_prior_z]
        self.trial_head = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(base_in + 3, latent), nn.GELU(), nn.Linear(latent, n_trial_targets),
        )

    def pool3(self, seq, lengths_cpu):
        pooled = []
        for i, L in enumerate(lengths_cpu.tolist()):
            seg = seq[i, :L]
            c1, c2 = max(1, L // 3), max(max(1, L // 3) + 1, (2 * L) // 3)
            pooled.append(
                torch.cat([seg[:c1].mean(0), seg[c1:c2].mean(0), seg[c2:].mean(0) if c2 < L else seg[-1]], 0)
            )
        return torch.stack(pooled, dim=0)

    def forward(self, batch, motion_key="common15", emg_key="emg6", masks=None):
        valid, lengths_cpu = batch["valid"], batch["lengths"]
        max_t = valid.shape[1]
        if masks is None:
            z = torch.zeros_like(valid)
            masks = (z, z)
        hm = self.motion_enc(batch[motion_key], masks[0], lengths_cpu, max_t)
        t_emb = self.task_emb(batch["task_id"])
        t_seq = t_emb[:, None, :].expand(-1, max_t, -1)
        if self.use_emg and emg_key is not None:
            he = self.emg_enc(batch[emg_key], masks[1], lengths_cpu, max_t)
            fused = torch.cat([hm, he, t_seq], dim=-1)
        else:
            fused = torch.cat([hm, t_seq], dim=-1)
        h_frame = self.frame_fuse(fused).masked_fill(~valid[..., None], 0.0)

        trial_feat = self.pool3(h_frame, lengths_cpu)
        base_parts = [trial_feat, t_emb] + ([batch["phys"]] if self.phys_dim > 0 else []) + [batch["fk_scalars_z"]]
        base_in = torch.cat(base_parts, dim=-1)

        pred_td = F.softplus(self.td_head(h_frame))
        s_trial = F.softplus(self.speed_scale_head(base_in)).clamp(0.4, 2.5)
        delta_v = self.speed_resid_head(h_frame).squeeze(-1)
        pred_speed = F.relu(s_trial * batch["fk_speed_scaled"] + delta_v)
        pred_dense = torch.cat([pred_td, pred_speed[..., None]], dim=-1)

        # Boundary-zone gate: ~0 deep inside Outward/Return, ~1 near the 90% transition zone
        bnd_gate = torch.sigmoid((batch["fk_exc_norm"] - V36_PHASE_GATE_CENTER) / V36_PHASE_GATE_WIDTH)[..., None]
        phase_resid = bnd_gate * self.phase_head(h_frame)
        phase_logits = phase_resid + self.phase_prior_gain * batch["fk_phase_oh"]

        # Own-curve physical scalar priors (strictly from student's own forward curves & common9 exc_max)
        td_phys = pred_td.squeeze(-1) * batch["dense_sd"][0]
        sp_phys = pred_speed * batch["dense_sd"][1]
        c_td_peak = td_phys.masked_fill(~valid, -1e9).max(dim=1).values.clamp_min(0.0)
        pair_valid = valid[:, :-1] & valid[:, 1:]
        c_path = (0.5 * (sp_phys[:, :-1] + sp_phys[:, 1:]) * pair_valid.float()).sum(dim=1) / self.hz
        est_exc = (s_trial.squeeze(-1) * batch["fk_scalars_raw"][:, 1] + c_td_peak).clamp_min(0.05)
        c_ratio_prior = (c_td_peak / est_exc).clamp(0.0, 1.5)
        curve_priors_raw = torch.stack([c_td_peak, c_path, c_ratio_prior], dim=-1)
        curve_priors_z = (curve_priors_raw - batch["y_mu"][None, :]) / batch["y_sd"][None, :]

        pred_trial_z = self.trial_head(torch.cat([base_in, curve_priors_z], dim=-1))
        return {
            "h_frame": h_frame,
            "trial_feat": trial_feat,
            "pred_dense": pred_dense,
            "phase_logits": phase_logits,
            "phase_resid": phase_resid,
            "pred_trial_z": pred_trial_z,
            "recon_m": self.motion_recon(h_frame),
            "recon_e": self.emg_recon(h_frame) if (self.use_emg and emg_key is not None) else None,
            "speed_scale": s_trial,
            "speed_resid": delta_v,
            "curve_priors_raw": curve_priors_raw,
        }


def v36_fk_prior_protocol(
    alpha=FK_ALPHA,
    lua_m=FK_LUA_M,
    resid_l2=V36_W_RESID_L2,
    phase_resid_l2=V36_W_PHASE_RESID_L2,
    min_best_epoch=10,
    min_train_epochs=25,
):
    return dict(
        version="v3.6_fk_boundary_gated_curve_coupled_v1",
        alpha=float(alpha),
        nominal_lua_m=float(lua_m),
        resid_l2_weight=float(resid_l2),
        low_speed_tau_m_s=float(V36_LOW_SPEED_TAU),
        phase_resid_l2_weight=float(phase_resid_l2),
        phase_gate_center=float(V36_PHASE_GATE_CENTER),
        phase_gate_width=float(V36_PHASE_GATE_WIDTH),
        signed_trunk_vel_inputs=True,
        curve_coupled_trial_head=True,
        post_ramp_min_best_epoch=int(min_best_epoch),
        min_train_epochs=int(min_train_epochs),
        val_loss_includes_amp_cons=True,
        kd_on_wrist_speed=False,
        kd_on_phase=False,
        kd_on_td_curve=True,
        kd_on_features=True,
        kd_on_trial_scalars=True,
    )
