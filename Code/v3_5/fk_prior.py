"""V3.5 physics-prior student inputs, architecture and selective Teacher KD.

All kinematic priors are deterministic transforms of the student's existing `common9`
input only (zero optical wrist coordinates, zero arm-length labels, zero test leakage).
"""

import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

FK_ALPHA = 0.785       # Winter (2009) forearm / upper-arm length ratio (0.146 / 0.186)
FK_LUA_M = 0.316       # Nominal 1.70 m adult upper-arm length (scaling absorbed by learned s_trial)
W_RESID_L2 = 0.15      # L2 penalty keeping frame-wise speed residual small and zero-floor
FK_CONT_DIM = 4        # [v_fk_ms, exc_norm, dexc_dt, trunk_ang_spd]
FK_MOTION_DIM = 13     # common9 (9) + fk_cont (4)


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


def compute_common9_fk_priors(common9_pad, lengths, hz=50, alpha=FK_ALPHA, lua_m=FK_LUA_M):
    """Derive deterministic analytical speed, excursion, trunk rate and phase prior from common9."""
    n, max_t, ch = common9_pad.shape
    if ch != 9:
        raise ValueError(f"Expected common9 with 9 channels, got {ch}")
    fk_cont = np.zeros((n, max_t, FK_CONT_DIM), dtype=np.float32)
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
        path_val = float(np.sum((v_fk[:-1] + v_fk[1:]) * 0.5 * dt)) if L >= 2 else 0.0
        fk_path_m[i, 0] = path_val

    return dict(
        fk_cont=fk_cont,
        fk_speed_raw=fk_speed_raw,
        fk_phase_oh=fk_phase_oh,
        fk_path_m=fk_path_m,
    )


def fit_fk_scalers(fk_priors, lengths, tr_idx):
    """Fit-only standardization stats for the 4 FK channels and 1 FK path scalar."""
    cat = np.concatenate([fk_priors["fk_cont"][i, : int(lengths[i])] for i in tr_idx], axis=0)
    cont_mu = cat.mean(axis=0).astype(np.float32)
    cont_sd = np.maximum(cat.std(axis=0), 1e-6).astype(np.float32)
    p_tr = fk_priors["fk_path_m"][tr_idx]
    path_mu = p_tr.mean(axis=0).astype(np.float32)
    path_sd = np.maximum(p_tr.std(axis=0), 1e-6).astype(np.float32)
    return dict(fk_cont=(cont_mu, cont_sd), fk_path=(path_mu, path_sd))


def augment_batch_with_fk(batch, indices, lengths, fk_priors, scalers, device):
    """Attach common13, fk_speed_scaled, fk_phase_oh and fk_path_z to a batch dict."""
    out = dict(batch)
    bsz, max_t = batch["valid"].shape
    cont_mu, cont_sd = scalers["fk_cont"]
    path_mu, path_sd = scalers["fk_path"]
    speed_sd = float(scalers["dense_sd"][1])

    fk_z = np.zeros((bsz, max_t, FK_CONT_DIM), dtype=np.float32)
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
    """Physics-residual multimodal student preserving high-frequency speed shape & sharp phases.

    Key design choices directly motivated by Step 06 bottleneck discrimination:
      - Input: common9 + 4 deterministic common9-derived FK channels (13 motion ch) + 6 sEMG ch.
      - Wrist speed head: ReLU(s_trial * v_fk_scaled + delta_v), where s_trial is a per-trial
        positive scalar (SPARC-invariant arm-length scaling) and delta_v is a zero-initialized,
        L2-regularized frame residual (captures trunk-translation contribution without low-speed floor).
      - Phase head: neural logits + learnable gain * common9 90%-excursion phase prior.
      - Trial head: receives [3-bin pooled h_frame, task_emb, phys, fk_path_z] so scalar path
        benefits directly from the analytical integral alongside curve-integrated path.
    """

    def __init__(
        self,
        motion_ch=FK_MOTION_DIM,
        emg_ch=6,
        n_tasks=3,
        width=20,
        latent=24,
        n_trial_targets=3,
        phys_dim=0,
        use_emg=True,
        dropout=0.25,
        seq_encoder_cls=None,
    ):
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

        self.phase_head = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(latent, latent // 2), nn.GELU(), nn.Linear(latent // 2, 3),
        )
        self.phase_prior_gain = nn.Parameter(torch.tensor(3.0))

        # +1 for deterministic fk_path_z scalar derived strictly from common9
        head_in = 3 * latent + 8 + phys_dim + 1
        self.trial_head = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(head_in, latent), nn.GELU(), nn.Linear(latent, n_trial_targets),
        )
        self.speed_scale_head = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(head_in, latent // 2), nn.GELU(), nn.Linear(latent // 2, 1),
        )
        nn.init.zeros_(self.speed_scale_head[-1].weight)
        nn.init.constant_(self.speed_scale_head[-1].bias, math.log(math.e - 1.0))  # softplus -> 1.0

    def pool3(self, seq, lengths_cpu):
        pooled = []
        for i, L in enumerate(lengths_cpu.tolist()):
            seg = seq[i, :L]
            c1, c2 = max(1, L // 3), max(max(1, L // 3) + 1, (2 * L) // 3)
            pooled.append(
                torch.cat([seg[:c1].mean(0), seg[c1:c2].mean(0), seg[c2:].mean(0) if c2 < L else seg[-1]], 0)
            )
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
            "h_frame": h_frame,
            "trial_feat": trial_feat,
            "pred_dense": pred_dense,
            "phase_logits": phase_logits,
            "pred_trial_z": pred_trial_z,
            "recon_m": self.motion_recon(h_frame),
            "recon_e": self.emg_recon(h_frame) if (self.use_emg and emg_key is not None) else None,
            "speed_scale": s_trial,
            "speed_resid": delta_v,
        }


def fk_prior_protocol(alpha=FK_ALPHA, lua_m=FK_LUA_M, resid_l2=W_RESID_L2):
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
