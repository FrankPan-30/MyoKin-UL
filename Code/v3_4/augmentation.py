"""Fit-only observation-gain perturbation. No global RNG draws or in-place changes."""

import copy
import hashlib
import json

import numpy as np
import torch

GAIN_CHANNELS = ("BB", "TB", "AD", "MD", "FCR", "ECR")
GAIN_PHYS_COLS = ("emg_bb_tb_ratio", "emg_prox_dist_ratio", "emg_coact_bb_tb", "emg_vaf_k1_6ch")


def gain_protocol(probability=.5, low=.9, high=1.1):
    if not 0 <= probability <= 1 or not 0 < low <= 1 <= high:
        raise ValueError("Invalid gain limits/probability")
    return dict(operator="post_p95_trial_channel_gain_v1", probability=float(probability),
        low=float(low), high=float(high), clip=2.5, channels=list(GAIN_CHANNELS),
        role="fit_student_primary_only", teacher="clean", masked_reconstruction="clean",
        validation_test_readout="clean", compact_features="recompute_four_trial_emg_features",
        reference_features="fixed_P95_and_cross_task_VAF", time_alignment="unchanged")


def gain_parameters(run_id, fold, seed, epoch, trial_id, config):
    """Counter-based draw: independent of chunk order, dropout, masks, global RNG."""
    payload=[config["operator"],str(run_id),int(fold),int(seed),int(epoch),str(trial_id)]
    digest=hashlib.sha256(json.dumps(payload,separators=(",", ":")).encode()).digest()
    rng_seed=int.from_bytes(digest[:8],"little")
    rng=np.random.default_rng(rng_seed)
    applied=bool(rng.random()<config["probability"])
    gain=rng.uniform(config["low"],config["high"],6) if applied else np.ones(6)
    return applied,gain,rng_seed


def trial_emg_features(envelope):
    """Exact cached v3.2 formulas, including per-trial P95 in rank-one VAF."""
    x=np.asarray(envelope,dtype=np.float32)
    if x.ndim!=2 or x.shape[1]!=6 or len(x)<1 or not np.isfinite(x).all() or (x<0).any():
        raise ValueError("Expected finite nonnegative valid-frame EMG [T,6]")
    bb,tb,ad,md,fcr,ecr=x.mean(axis=0)
    mat=np.maximum(np.asarray(x.T,dtype=np.float64),0.)
    if mat.shape[1]<5:
        vaf=float("nan")
    else:
        normed=np.clip(mat/np.maximum(np.percentile(mat,95,axis=1,keepdims=True),1e-8),0.,2.5)
        energy=float(np.sum(normed*normed))
        vaf=float(np.linalg.svd(normed,full_matrices=False,compute_uv=False)[0]**2/energy) if energy>1e-12 else float("nan")
    return dict(zip(GAIN_PHYS_COLS,(
        float(bb/(bb+tb+1e-8)),float((ad+md)/(ad+md+fcr+ecr+1e-8)),
        float(2.*np.mean(np.minimum(x[:,0],x[:,1]))/(np.mean(x[:,0]+x[:,1])+1e-8)),vaf)))


def make_student_gain_view(clean, trial_ids, fit_trial_ids, scalers, phys_columns,
                           run_id, fold, seed, epoch, config, role="fit"):
    """Clone the complete batch; only EMG6 and four normalized skip inputs can change."""
    if role!="fit" or not set(map(str,trial_ids)) <= set(map(str,fit_trial_ids)):
        raise ValueError("Augmentation is restricted to this fold's fit trials")
    if len(set(map(str,trial_ids)))!=len(trial_ids) or len(trial_ids)!=len(clean["lengths"]):
        raise ValueError("Unique parent trial IDs required")
    if config!=gain_protocol(config["probability"],config["low"],config["high"]):
        raise ValueError("Unknown augmentation protocol")
    if clean["emg6"].shape[-1]!=6 or any(c not in phys_columns for c in GAIN_PHYS_COLS):
        raise ValueError("v3.4 requires six EMG channels and the four EMG skip features")
    student={k:(v.clone() if torch.is_tensor(v) else copy.deepcopy(v)) for k,v in clean.items()}
    med,mu,sd=(np.asarray(v) for v in scalers["phys"])
    if len(mu)!=len(phys_columns) or np.any(sd<=0):raise ValueError("Invalid frozen physical scalers")
    rows=[]
    for i,trial_id in enumerate(trial_ids):
        applied,gains,rng_seed=gain_parameters(run_id,fold,seed,epoch,trial_id,config)
        length=int(clean["lengths"][i])
        valid=clean["valid"][i].detach().cpu().numpy()
        if not np.array_equal(valid,np.arange(len(valid))<length):raise ValueError("Invalid valid-frame mask")
        x=clean["emg6"][i,:length].detach().cpu().numpy()
        if not np.isfinite(x).all() or np.any(x<0) or np.any(x>config["clip"]):raise ValueError("EMG outside original P95 clip range")
        multiplied=x*gains.astype(x.dtype)[None,:]
        clipped=multiplied>config["clip"]
        transformed=np.clip(multiplied,0.,config["clip"]).astype(x.dtype)
        # Exact identity bypass also keeps original finite-imputation rounding unchanged.
        if not np.array_equal(gains,np.ones(6)):
            student["emg6"][i,:length]=torch.as_tensor(transformed,device=student["emg6"].device)
            features=trial_emg_features(transformed)
            for name,value in features.items():
                col=phys_columns.index(name)
                value=value if np.isfinite(value) else med[col]
                student["phys"][i,col]=float((value-mu[col])/sd[col])
        row=dict(run_id=run_id,variant="EMG_gain",fold=int(fold),seed=int(seed),epoch=int(epoch),
            parent_trial_id=str(trial_id),applied=applied,rng_seed=str(rng_seed),role="fit_student_primary_only",operator=config["operator"],
            probability=config["probability"],gain_low=config["low"],gain_high=config["high"],
            label_policy="all_labels_clean_unchanged",valid_frames=length,clip_count=int(clipped.sum()),clip_fraction=float(clipped.mean()),
            feature_policy="four_trial_EMG_recomputed;P95_cross_task_VAF_fixed")
        row.update({f"gain_{name}":float(g) for name,g in zip(GAIN_CHANNELS,gains)})
        row.update({f"peak_before_{name}":float(v) for name,v in zip(GAIN_CHANNELS,x.max(axis=0))})
        row.update({f"peak_after_{name}":float(v) for name,v in zip(GAIN_CHANNELS,transformed.max(axis=0))})
        row.update({f"clip_{name}":int(n) for name,n in zip(GAIN_CHANNELS,clipped.sum(axis=0))})
        rows.append(row)
    return student,rows
