"""V3.2 differentiable physical readouts and student-only auxiliary losses."""

import torch
from torch.nn import functional as F


def physics_ramp(epoch, warmup_epochs=5, ramp_epochs=5):
    if epoch < 1 or warmup_epochs < 0 or ramp_epochs < 1:
        raise ValueError("Invalid physical-loss schedule")
    return min(1.0, max(0.0, (epoch - warmup_epochs) / ramp_epochs))


def curve_readouts(pred_dense, valid, dense_sd, hz=50):
    """Return [wrist path (m), peak TD (m)] from scaled [TD, speed] curves."""
    if pred_dense.ndim != 3 or pred_dense.shape[-1] != 2 or valid.shape != pred_dense.shape[:2]:
        raise ValueError("Expected B,T,2 curves and B,T validity mask")
    if valid.dtype != torch.bool or hz <= 0 or (valid.sum(1) < 2).any():
        raise ValueError("Need a Boolean mask, positive sample rate and at least two valid frames")
    # Dataset sequences are valid prefixes. Reject holes instead of integrating across gaps.
    if ((~valid[:, :-1]) & valid[:, 1:]).any():
        raise ValueError("Valid frames must be a contiguous prefix")
    scale = torch.as_tensor(dense_sd, device=pred_dense.device, dtype=pred_dense.dtype)
    if scale.shape != (2,) or not torch.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError("Invalid fold-only dense scale")
    raw = pred_dense * scale
    speed = torch.where(valid, raw[..., 1], torch.zeros_like(raw[..., 1]))
    intervals = valid[:, :-1] & valid[:, 1:]
    path = (((speed[:, :-1] + speed[:, 1:]) * .5 / hz) * intervals).sum(1)
    peak_td = raw[..., 0].masked_fill(~valid, -torch.inf).amax(1)
    return torch.stack((path, peak_td), dim=1)


def physical_terms(out, batch, scalers, hz=50):
    """Normalize both physical errors by fit-participant target SD, no test fitting.

    Head/label order is [peak TD, wrist path, compensation ratio]. The ratio does
    not enter these losses. detach stops only the reference path of consistency.
    """
    curve = curve_readouts(out["pred_dense"], batch["valid"], scalers["dense_sd"], hz)
    device, dtype = curve.device, curve.dtype
    mu, sd = (torch.as_tensor(x, device=device, dtype=dtype) for x in scalers["y_trial"])
    if mu.shape != (3,) or sd.shape != (3,) or not torch.isfinite(sd).all() or (sd <= 0).any():
        raise ValueError("Expected three finite positive trial-target scales")
    head = (out["pred_trial_z"] * sd + mu)[:, [1, 0]]
    truth = torch.as_tensor(batch["y_trial_raw"], device=device, dtype=dtype)[:, [1, 0]]
    target_sd = sd[[1, 0]]
    amp_error = (curve - truth) / target_sd
    cons_error = (curve - head.detach()) / target_sd
    amp = F.smooth_l1_loss(amp_error, torch.zeros_like(amp_error))
    cons = F.smooth_l1_loss(cons_error, torch.zeros_like(cons_error))
    return dict(amp=amp, cons=cons, curve=curve, head=head, truth=truth,
                curve_mae_m=(curve-truth).abs().mean(0),
                head_mae_m=(head-truth).abs().mean(0),
                gap_m=(curve-head).abs().mean(0))


def add_physical_loss(original_loss, terms, epoch, amp_weight, cons_weight,
                      enabled, warmup_epochs=5, ramp_epochs=5):
    """Zero-weight/disabled arms return the original tensor, preserving baseline gradients."""
    if amp_weight < 0 or cons_weight < 0:
        raise ValueError("Physical-loss weights must be nonnegative")
    factor = physics_ramp(epoch, warmup_epochs, ramp_epochs) if enabled else 0.0
    a, c = factor * amp_weight, factor * cons_weight
    total = original_loss
    if a:
        total = total + a * terms["amp"]
    if c:
        total = total + c * terms["cons"]
    return total, a, c
