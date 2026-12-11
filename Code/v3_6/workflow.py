"""V3.6 orchestration: strictly reuse V35_ref (v3.5 FK_prior) as new baseline; train only FK_v36."""


def v36_environment():
    return dict(
        python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
        scipy=scipy.__version__, sklearn=sklearn.__version__, pandas=pd.__version__,
        device=str(DEVICE), cuda=torch.version.cuda,
        cudnn_deterministic=torch.backends.cudnn.deterministic,
        cudnn_benchmark=torch.backends.cudnn.benchmark,
        deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
        cudnn=torch.backends.cudnn.version(),
        gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    )


def v36_legacy_config():
    result = {name: globals()[name] for name in (
        "SELECTED_TASKS", "TEACHER_EMG_MODE", "USE_EMG_IN_STUDENT", "USE_PHYS_SKIP", "N_FOLDS",
        "SPLIT_SEED", "STUDENT_SEED", "REFERENCE_SEED", "TEACHER_EPOCHS", "STUDENT_EPOCHS", "BATCH_SIZE",
        "LR", "WEIGHT_DECAY", "DROPOUT", "W_DENSE_CURVE", "W_PHASE_SEG", "W_TRIAL_NONLIN", "W_RECON",
        "KD_FEAT_WEIGHT", "KD_DENSE_WEIGHT", "KD_TRIAL_WEIGHT", "EARLY_STOP_PATIENCE",
        "PHYS_WARMUP_EPOCHS", "PHYS_RAMP_EPOCHS")}
    result.update(
        AMP_WEIGHT=0.1, CONS_WEIGHT=0.0, AMP_TARGET_WEIGHT=0.1, CONS_TARGET_WEIGHT=0.05,
        active_phys_cols=ACTIVE_PHYS_COLS, nonlin_targets=NONLIN_TARGETS,
        teacher_initialization="seed+101*fold before constructor", cache_tasks=ALL_TASKS_4, sample_rate_hz=HZ,
    )
    return result


def make_v35_student(student_seed):
    set_seed(student_seed + 1)
    student = FKPriorStudentNet(
        V35_FK_MOTION_DIM, 6, len(SELECTED_TASKS), 20, 24, len(NONLIN_TARGETS),
        phys_dim, USE_EMG_IN_STUDENT, DROPOUT, seq_encoder_cls=SeqBranchEncoder,
    ).to(DEVICE)
    projector = nn.Linear(24, 32).to(DEVICE)
    return student, projector


def make_v36_student(student_seed):
    set_seed(student_seed + 1)
    student = V36StudentNet(
        V36_FK_MOTION_DIM, 6, len(SELECTED_TASKS), 20, 24, len(NONLIN_TARGETS),
        phys_dim, USE_EMG_IN_STUDENT, DROPOUT, hz=HZ, seq_encoder_cls=SeqBranchEncoder,
    ).to(DEVICE)
    projector = nn.Linear(24, 32).to(DEVICE)
    return student, projector


def clean_diagnostic(model, spec, scalers, label, motion_key="common13"):
    """Same eval-mode participant-macro metrics on clean fit and validation data."""
    model.eval()
    rows = []
    for role in ("fit", "validation"):
        idx = np.flatnonzero(np.isin(SUBJECTS, spec[f"{role}_subjects"]))
        batch = build_batch(idx, scalers)
        if motion_key == "common13":
            batch = augment_batch_v35(batch, idx, LENGTHS, FK_PRIORS_V35, scalers, DEVICE)
        elif motion_key == "common15":
            batch = augment_batch_v36(batch, idx, LENGTHS, FK_PRIORS_V36, scalers, DEVICE)
        with torch.no_grad():
            out = model(batch, motion_key, s_emg_key, masks=None)
            terms = physical_terms(out, batch, scalers, HZ)
        for task in ("ALL_TASKS", "BA", "HM", "HH"):
            for group in ("all", "healthy", "affected", "nonaffected"):
                selected = np.ones(len(idx), dtype=bool)
                if task != "ALL_TASKS":
                    selected &= TASKS[idx] == task
                if group != "all":
                    selected &= GROUPS[idx] == group
                loc = np.flatnonzero(selected)
                if not len(loc):
                    continue
                take = torch.as_tensor(loc, device=out["pred_trial_z"].device)
                sub_out = {k: out[k][take] for k in ("pred_trial_z", "phase_logits")}
                sub_batch = {k: (batch[k][take] if torch.is_tensor(batch[k]) else batch[k][loc])
                             for k in ("y_trial_raw", "valid", "phase_lbl")}
                sub_subjects = SUBJECTS[idx][loc]
                score = validation_metrics(sub_out, sub_batch, scalers, sub_subjects, sorted(set(sub_subjects)), terms["curve"][take])
                peak_error = abs(terms["curve"][take, 1].detach().cpu().numpy() - sub_batch["y_trial_raw"][:, 0])
                peak_mae = float(np.mean([peak_error[sub_subjects == s].mean() for s in sorted(set(sub_subjects))]))
                rows.append(dict(
                    fold=spec["fold"], model=label, role=role, task=task, group=group, view="clean_eval",
                    n_subjects=len(score["subjects"]), n_trials=score["n_trials"],
                    scalar_peak_td_mae_m=score["scalar_mae"][0], scalar_path_mae_m=score["scalar_mae"][1],
                    scalar_ratio_mae=score["scalar_mae"][2], curve_path_mae_m=score["curve_path_mae"],
                    curve_peak_td_mae_m=peak_mae, phase_macro_f1=score["phase_f1"],
                ))
    audit_write_csv(OUT_DIR / "diagnostics" / f"fold_{spec['fold']:02d}_{label}_clean_fit_val.csv", rows)
    return rows


def train_v36_student(model, tr_idx, val_idx, scalers, epochs, seed, teacher, projector,
                      fold_label="", fold_number=None, fold_spec=None):
    """Train V36StudentNet with boundary-gated phase residual, curve-coupled scalar head & post-ramp selection."""
    if fold_number is None or fold_spec is None:
        raise ValueError("Training requires explicit fold_number and fold_spec")
    if set(UIDS[tr_idx]) != set(fold_spec["fit_trial_ids"]) or set(UIDS[val_idx]) != set(fold_spec["validation_trial_ids"]):
        raise ValueError("Fit/validation indices differ from registered fold")

    set_seed(seed)
    rng = np.random.default_rng(seed)
    params = list(model.parameters()) + list(projector.parameters())
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    huber = nn.SmoothL1Loss()
    ce_phase = nn.CrossEntropyLoss(ignore_index=-100)

    min_best_ep = min(epochs, MIN_BEST_EPOCH)
    min_train_ep = min(epochs, MIN_TRAIN_EPOCHS)
    best_val, best_state, best_projector_state, wait = float("inf"), None, None, 0
    val_batch = augment_batch_v36(build_batch(val_idx, scalers), val_idx, LENGTHS, FK_PRIORS_V36, scalers, DEVICE)
    t_start = time.time()
    n_ran, best_epoch = 0, 0
    history = []

    for ep in range(1, epochs + 1):
        n_ran = ep
        t_ep = time.time()
        model.train()
        projector.train()
        ep_tot, ep_dns, ep_ph, ep_tr, ep_kd, ep_res, ep_phres, ep_amp, ep_cons = [], [], [], [], [], [], [], [], []
        effective_amp, effective_cons = 0.0, 0.0
        perm = rng.permutation(tr_idx)

        for chunk in np.array_split(perm, max(1, int(np.ceil(len(perm) / BATCH_SIZE)))):
            batch = augment_batch_v36(build_batch(chunk, scalers), chunk, LENGTHS, FK_PRIORS_V36, scalers, DEVICE)
            valid = batch["valid"]
            m_mask = make_span_mask(batch["lengths"], rng, 0.25).to(DEVICE)
            e_mask = make_span_mask(batch["lengths"], rng, 0.25).to(DEVICE)

            out = model(batch, "common15", s_emg_key, masks=None)
            l_dense = masked_huber(out["pred_dense"], batch["dense_scaled"], valid)
            l_phase = ce_phase(out["phase_logits"].reshape(-1, 3), batch["phase_lbl"].reshape(-1))
            l_trial = huber(out["pred_trial_z"], batch["y_trial_z"])

            # Speed-aware residual L2: 3x stronger at near-zero speed (preserves SPARC/HM Apex zero floor),
            # lighter during active reaching to accommodate trunk forward translation.
            low_w = 1.0 + 2.0 * torch.exp(-((batch["fk_speed_raw"] / V36_LOW_SPEED_TAU) ** 2))
            l_resid = ((out["speed_resid"].square() * low_w * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1)).mean()
            l_ph_res = ((out["phase_resid"].square().mean(dim=-1) * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1)).mean()

            loss = (
                W_DENSE_CURVE * l_dense
                + W_PHASE_SEG * l_phase
                + W_TRIAL_NONLIN * l_trial
                + V36_W_RESID_L2 * l_resid
                + V36_W_PHASE_RESID_L2 * l_ph_res
            )

            if W_RECON > 0:
                out_m = model(batch, "common15", s_emg_key, masks=(m_mask, e_mask))
                l_rec = masked_mse(out_m["recon_m"], batch["common9"], m_mask)
                if model.use_emg and s_emg_key is not None and out_m["recon_e"] is not None:
                    l_rec = 0.5 * (l_rec + masked_mse(out_m["recon_e"], batch[s_emg_key], e_mask))
                loss = loss + W_RECON * l_rec

            # Selective Teacher KD: features + TD curve (ch 0) + trial scalars;
            # keep blurred Teacher wrist speed (ch 1) and Teacher phase logits disabled.
            with torch.no_grad():
                t_out = teacher(batch, "optical15", t_emg_key, masks=None)
            l_kf = masked_mse(projector(out["h_frame"]), t_out["h_frame"], valid)
            l_kd_td = masked_huber(out["pred_dense"][..., 0:1], t_out["pred_dense"][..., 0:1], valid)
            l_kd_trial = huber(out["pred_trial_z"], t_out["pred_trial_z"])
            l_kd_tot = KD_FEAT_WEIGHT * l_kf + KD_DENSE_WEIGHT * l_kd_td + KD_TRIAL_WEIGHT * l_kd_trial
            loss = loss + l_kd_tot

            terms = physical_terms(out, batch, scalers, HZ)
            loss, effective_amp, effective_cons = add_physical_loss(
                loss, terms, ep, AMP_WEIGHT, CONS_WEIGHT, True, PHYS_WARMUP_EPOCHS, PHYS_RAMP_EPOCHS
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()

            ep_tot.append(float(loss.item()))
            ep_dns.append(float(l_dense.item()))
            ep_ph.append(float(l_phase.item()))
            ep_tr.append(float(l_trial.item()))
            ep_kd.append(float(l_kd_tot.item()))
            ep_res.append(float(l_resid.item()))
            ep_phres.append(float(l_ph_res.item()))
            ep_amp.append(float(terms["amp"].detach()))
            ep_cons.append(float(terms["cons"].detach()))
        sched.step()

        model.eval()
        with torch.no_grad():
            vo = model(val_batch, "common15", s_emg_key, masks=None)
            v_dns = masked_huber(vo["pred_dense"], val_batch["dense_scaled"], val_batch["valid"])
            v_ph = ce_phase(vo["phase_logits"].reshape(-1, 3), val_batch["phase_lbl"].reshape(-1))
            v_tr = huber(vo["pred_trial_z"], val_batch["y_trial_z"])
            v_phys = physical_terms(vo, val_batch, scalers, HZ)
            val_loss = float((
                W_DENSE_CURVE * v_dns
                + W_PHASE_SEG * v_ph
                + W_TRIAL_NONLIN * v_tr
                + AMP_WEIGHT * v_phys["amp"]
                + CONS_WEIGHT * v_phys["cons"]
            ).item())
            v_macro = validation_metrics(
                vo, val_batch, scalers, SUBJECTS[val_idx], fold_spec["validation_subjects"], v_phys["curve"]
            )

        eligible = (ep >= min_best_ep)
        is_best = bool(eligible and (val_loss < best_val - 1e-4))
        if is_best:
            best_val = val_loss
            best_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_projector_state = {k: v.detach().cpu().clone() for k, v in projector.state_dict().items()}
            wait = 0
        elif eligible:
            wait += 1

        history.append(dict(
            epoch=ep, train_loss=float(np.mean(ep_tot)),
            train_dense_loss=float(np.mean(ep_dns)), train_phase_loss=float(np.mean(ep_ph)),
            train_trial_loss=float(np.mean(ep_tr)), train_kd_loss=float(np.mean(ep_kd)),
            train_resid_l2=float(np.mean(ep_res)), train_phase_resid_l2=float(np.mean(ep_phres)),
            train_amp_loss=float(np.mean(ep_amp)), train_cons_loss=float(np.mean(ep_cons)),
            amp_weight_effective=effective_amp, cons_weight_effective=effective_cons,
            val_loss=val_loss, val_dense_loss=float(v_dns), val_phase_loss=float(v_ph),
            val_trial_loss=float(v_tr), val_amp_loss=float(v_phys["amp"]), val_cons_loss=float(v_phys["cons"]),
            val_curve_path_subject_macro_mae_m=v_macro["curve_path_mae"],
            val_scalar_peak_td_subject_macro_mae_m=v_macro["scalar_mae"][0],
            val_scalar_path_subject_macro_mae_m=v_macro["scalar_mae"][1],
            val_scalar_ratio_subject_macro_mae=v_macro["scalar_mae"][2],
            val_phase_subject_macro_f1=v_macro["phase_f1"],
            mean_speed_scale=float(vo["speed_scale"].mean().item()),
            phase_prior_gain=float(model.phase_prior_gain.detach().item()),
            lr_after_step=float(opt.param_groups[0]["lr"]),
            seconds=float(time.time() - t_ep), is_best=bool(is_best),
        ))
        audit_write_csv(OUT_DIR / "training_history" / f"fold_{fold_number:02d}_Student_KD.csv", history)
        early_stop_now = (eligible and wait >= EARLY_STOP_PATIENCE and ep >= min_train_ep)
        if ep == 1 or ep % LOG_EVERY == 0 or is_best or ep == epochs or early_stop_now:
            mark = " *best*" if is_best else (" (warmup)" if not eligible else "")
            print(
                f"  [{fold_label} | FK_v36        ] ep {ep:02d}/{epochs:02d} | "
                f"loss={np.mean(ep_tot):.3f} (dns={np.mean(ep_dns):.3f} ph={np.mean(ep_ph):.3f} tr={np.mean(ep_tr):.3f} res={np.mean(ep_res):.3f}) | "
                f"val={val_loss:.3f} path={100*v_macro['curve_path_mae']:.1f}cm rat={v_macro['scalar_mae'][2]:.4f} F1={v_macro['phase_f1']:.3f}{mark}",
                flush=True,
            )
        if early_stop_now:
            print(f"  [{fold_label} | FK_v36        ] 早停 (连续 {wait} 轮无改善) | best_val={best_val:.3f}@{best_epoch} | 耗时 {time.time()-t_start:.1f}s", flush=True)
            break

    if best_state is not None:
        model.load_state_dict(best_state)
        projector.load_state_dict(best_projector_state)
    model.eval()
    projector.eval()
    model.audit_training = dict(
        best_epoch=best_epoch, epochs_ran=n_ran, best_val=best_val,
        selection=f"minimum post-ramp (ep>={min_best_ep}) joint+amp+cons validation loss", history=history,
    )
    return model


def v36_load_fold(variant, spec, v35_scalers, scalers, identity):
    fold = spec["fold"]
    reference = load_v35_reference(REFERENCE_INFO, spec, v35_scalers)
    teacher, direct, _, _ = make_models(REFERENCE_SEED + 101 * fold, STUDENT_SEED + 101 * fold)
    teacher.load_state_dict(reference["teacher"])
    direct.load_state_dict(reference["student_direct"])
    teacher.eval(); teacher.requires_grad_(False); direct.eval()

    student_v35, projector_v35 = make_v35_student(STUDENT_SEED + 101 * fold)
    if variant == "V35_ref":
        student, projector = student_v35, projector_v35
        motion_key = "common13"
    else:
        student, projector = make_v36_student(STUDENT_SEED + 101 * fold)
        motion_key = "common15"

    path = OUT_DIR / f"fold_{fold:02d}.pt"
    created = False
    if path.exists():
        if not RESUME_FROM_CHECKPOINT:
            raise ValueError("Completed fold exists; enable RESUME_FROM_CHECKPOINT or choose a new RUN_ID")
        saved = audit_load_checkpoint(path, identity, scalers)
        for key, model in (("teacher", teacher), ("student_direct", direct)):
            if not states_equal(saved[key], reference[key]):
                raise ValueError("Frozen reference weights changed")
        student.load_state_dict(saved["student_kd"])
        projector.load_state_dict(saved["projector"])
        training = saved["training"]
        if variant == "V35_ref":
            if not states_equal(saved["student_kd"], reference["student_kd"]) or not states_equal(saved["projector"], reference["projector"]):
                raise ValueError("V35_ref must contain the exact archived v3.5 FK_prior weights")
    elif variant == "V35_ref":
        student.load_state_dict(reference["student_kd"])
        projector.load_state_dict(reference["projector"])
        training = reference["training"]
        audit_save_checkpoint(path, dict(
            schema=AUDIT_SCHEMA, identity=identity, teacher=cpu_state(teacher),
            student_direct=cpu_state(direct), student_kd=cpu_state(student),
            projector=cpu_state(projector), scalers=scalers, training=training,
        ))
    else:
        student_v35.load_state_dict(reference["student_kd"])
        clean_diagnostic(student_v35, spec, v35_scalers, "V35_ref", motion_key="common13")
        del student_v35, projector_v35
        fit_idx = np.flatnonzero(np.isin(SUBJECTS, spec["fit_subjects"]))
        val_idx = np.flatnonzero(np.isin(SUBJECTS, spec["validation_subjects"]))
        student = train_v36_student(
            student, fit_idx, val_idx, scalers, STUDENT_EPOCHS,
            STUDENT_SEED + 101 * fold + 2, teacher=teacher, projector=projector,
            fold_label=f"F{fold}/{N_FOLDS}", fold_number=fold, fold_spec=spec,
        )
        training = dict(reference["training"], Student_KD=student.audit_training)
        audit_save_checkpoint(path, dict(
            schema=AUDIT_SCHEMA, identity=identity, teacher=cpu_state(teacher),
            student_direct=cpu_state(direct), student_kd=cpu_state(student),
            projector=cpu_state(projector), scalers=scalers, training=training,
        ))
        created = True

    student.eval()
    projector.eval()
    clean_diagnostic(student, spec, scalers, variant, motion_key=motion_key)
    return teacher, direct, student, projector, training, created


def run_variant(variant):
    global OUT_DIR, AMP_WEIGHT, CONS_WEIGHT
    if variant not in V36_VARIANTS:
        raise ValueError("Unknown v3.6 variant")
    OUT_DIR = BATCH_DIR / variant
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    AMP_WEIGHT = 0.1
    CONS_WEIGHT = 0.0 if variant == "V35_ref" else V36_CONS_WEIGHT
    fk_cfg = (
        v35_fk_prior_protocol() if variant == "V35_ref"
        else v36_fk_prior_protocol(
            FK_ALPHA, FK_LUA_M, V36_W_RESID_L2, V36_W_PHASE_RESID_L2, MIN_BEST_EPOCH, MIN_TRAIN_EPOCHS
        )
    )
    config = dict(v36_legacy_config(), CONS_WEIGHT=CONS_WEIGHT, FK_PRIOR=fk_cfg)
    actual_environment = v36_environment()
    audit_write_json(OUT_DIR / "environment_records" / f"{audit_hash(actual_environment)}.json", actual_environment)
    identity_environment = audit_environment_identity(actual_environment)
    logic_hash = audit_code_hash(globals(), LOGIC_NAMES)
    executed = audit_executed_sources(globals().get("_ih", globals().get("In")))
    protocol = dict(
        config=v36_legacy_config(),
        v35_baseline=v35_fk_prior_protocol(),
        v36_candidate=v36_fk_prior_protocol(
            FK_ALPHA, FK_LUA_M, V36_W_RESID_L2, V36_W_PHASE_RESID_L2, MIN_BEST_EPOCH, MIN_TRAIN_EPOCHS
        ),
        v36_cons_weight=float(V36_CONS_WEIGHT),
        folds=FOLD_PLAN, trial_manifest=TRIAL_MANIFEST, reference=REFERENCE_INFO,
        data_sha256=RAW_DATA_HASH, cache_sha256=CACHE_HASH, environment=identity_environment,
        logic_sha256=logic_hash, cells_sha256=executed["sha256"], contrasts=["FK_v36_minus_V35_ref"],
        primary_metrics=[
            "ALL_TASKS/curve_integrated_wrist_path/participant_macro_MAE",
            "BA/HM/HH 3-phase affected predicted-boundary SPARC concordance & boundary MAE",
            "BA/affected scalar trunk_comp_ratio & ALL_TASKS 3 scalar safeguards",
        ],
        stopping=f"post-ramp (ep>={MIN_BEST_EPOCH}) joint+amp+cons validation loss; patience {EARLY_STOP_PATIENCE}, min {MIN_TRAIN_EPOCHS} epochs",
        reference_policy="V35_ref (v3.5 FK_prior) strictly imported; teacher/direct frozen; FK_v36 newly trained per fold from common9+emg6 only",
    )
    protocol_hash = audit_freeze(BATCH_DIR / "comparison_protocol.json", protocol)
    payload = dict(
        experiment_id=EXPERIMENT_ID, run_id=RUN_ID, arm=variant, config=config,
        protocol_sha256=protocol_hash, data_sha256=RAW_DATA_HASH, cache_sha256=CACHE_HASH,
        environment=identity_environment, reference_source=REFERENCE_INFO,
    )
    EXPERIMENT_HASH = audit_freeze(OUT_DIR / "experiment_manifest.json", payload)
    audit_freeze(OUT_DIR / "comparison_protocol.json", protocol)
    audit_write_json(OUT_DIR / "executed_sources.json", executed)
    audit_write_json(OUT_DIR / "raw_source_manifest.json", RAW_SOURCE_MANIFEST)
    audit_write_json(OUT_DIR / "fold_splits.json", FOLD_PLAN)
    audit_write_csv(OUT_DIR / "trial_manifest.csv", TRIAL_MANIFEST)
    audit_atomic(OUT_DIR / "calibration_parameters.npz", lambda tmp: tmp.write_bytes(calibration_npz_bytes(pack)))
    (OUT_DIR / "COMPLETED.json").unlink(missing_ok=True)
    assignments = []
    for spec in FOLD_PLAN:
        for role in ("fit", "validation", "test"):
            assignments.extend(dict(fold=spec["fold"], trial_id=uid, role=role) for uid in spec[f"{role}_trial_ids"])
    audit_write_csv(OUT_DIR / "fold_assignments.csv", assignments)
    trial_rows, dense_rows, hybrid_lca_rows, cohort_rows, best_epoch_rows = [], [], [], [], []
    activities = []
    t0 = time.time()
    trained_folds = 0
    t_train_only = 0.0
    s_kd_motion_key = "common15" if variant == "FK_v36" else "common13"

    for fold_spec in FOLD_PLAN:
        fold = fold_spec["fold"]
        fit_idx = np.flatnonzero(np.isin(SUBJECTS, fold_spec["fit_subjects"]))
        val_idx = np.flatnonzero(np.isin(SUBJECTS, fold_spec["validation_subjects"]))
        tr_all_idx = np.flatnonzero(np.isin(SUBJECTS, fold_spec["fit_subjects"] + fold_spec["validation_subjects"]))
        te_idx = np.flatnonzero(np.isin(SUBJECTS, fold_spec["test_subjects"]))
        base_scalers = fit_fold_scalers(fit_idx)
        v35_scalers = dict(base_scalers, **fit_v35_fk_scalers(FK_PRIORS_V35, LENGTHS, fit_idx))
        scalers = dict(base_scalers, **fit_v36_fk_scalers(FK_PRIORS_V36, LENGTHS, fit_idx)) if variant == "FK_v36" else v35_scalers
        checkpoint_identity = dict(
            experiment_sha256=EXPERIMENT_HASH, protocol_sha256=protocol_hash,
            fold_sha256=audit_hash(fold_spec), fold=fold, data_sha256=RAW_DATA_HASH, cache_sha256=CACHE_HASH,
            reference_checkpoint_sha256=REFERENCE_INFO["checkpoint_sha256"][f"fold_{fold:02d}.pt"],
            executed_logic_sha256=logic_hash, executed_cells_sha256=executed["sha256"],
        )
        start = time.time()
        teacher, student_direct, student_kd, projector, training, created = v36_load_fold(
            variant, fold_spec, v35_scalers, scalers, checkpoint_identity
        )
        if created:
            trained_folds += 1
            t_train_only += time.time() - start
        activities.append(dict(
            fold=fold, variant=variant, new_student_fit_this_execution=created,
            source_reference_checkpoint_sha256=REFERENCE_INFO["checkpoint_sha256"][f"fold_{fold:02d}.pt"],
            selected_source="fk_v36_post_ramp_validation" if variant == "FK_v36" else "archived_v35_FK_prior",
        ))
        audit_write_csv(OUT_DIR / "training_activity.csv", activities)
        audit_save_scalers(OUT_DIR / "scalers" / f"fold_{fold:02d}.npz", scalers)
        for name, stats in training.items():
            audit_write_csv(OUT_DIR / "training_history" / f"fold_{fold:02d}_{name}.csv", stats["history"])
            audit_write_json(OUT_DIR / "training_history" / f"fold_{fold:02d}_{name}.json", stats)
            best_epoch_rows.append(dict(
                fold=fold, model=name, best_epoch=stats["best_epoch"],
                epochs_ran=stats["epochs_ran"], best_val=stats["best_val"],
                selected_source=variant if name == "Student_KD" else "V35_ref",
            ))
        audit_write_csv(OUT_DIR / "best_epochs.csv", best_epoch_rows)
        # __V36_EXPORT_TAIL__


def print_v36_headline_report(batch_dir):
    root = Path(batch_dir) / "comparison"
    phys = pd.read_csv(root / "physical_comparison.csv")
    scal = pd.read_csv(root / "scalar_safeguards.csv")
    cph = pd.read_csv(root / "curve_phase_comparison.csv")
    sp = pd.read_csv(root / "sparc_ranking_comparison.csv")

    print("\n" + "=" * 82)
    print("V3.6 核心结果对比（新基线 V35_ref vs FK_v36，五折留出逐受试者等权）")
    print("=" * 82)

    p_path = phys[(phys.task == "ALL_TASKS") & (phys.group == "all") & (phys.target == "wrist_path_m") & (phys.metric == "curve_error")].iloc[0]
    p_gap = phys[(phys.task == "ALL_TASKS") & (phys.group == "all") & (phys.target == "wrist_path_m") & (phys.metric == "consistency_error")].iloc[0]
    s_path = scal[(scal.task == "ALL_TASKS") & (scal.group == "all") & (scal.target == "wrist_path_m")].iloc[0]
    s_td = scal[(scal.task == "ALL_TASKS") & (scal.group == "all") & (scal.target == "sternum_displacement_m")].iloc[0]
    s_rat = scal[(scal.task == "ALL_TASKS") & (scal.group == "all") & (scal.target == "trunk_comp_ratio")].iloc[0]
    ba_rat = scal[(scal.task == "BA") & (scal.group == "affected") & (scal.target == "trunk_comp_ratio")].iloc[0]
    f1_row = cph[(cph.task == "ALL_TASKS") & (cph.model == "Student_KD") & (cph.metric == "phase_macro_f1")].iloc[0]
    print(f"曲线积分腕路径 MAE   : {100*p_path.reference:.2f} cm -> {100*p_path.modified:.2f} cm (delta {100*p_path.delta:+.2f} cm, {int(p_path.improved_subjects)}/20 人改善)")
    print(f"曲线/标量路径差距    : {100*p_gap.reference:.2f} cm -> {100*p_gap.modified:.2f} cm (delta {100*p_gap.delta:+.2f} cm)")
    print(f"标量头腕路径 MAE     : {100*s_path.reference:.2f} cm -> {100*s_path.modified:.2f} cm (delta {100*s_path.delta:+.2f} cm)")
    print(f"标量峰值 TD MAE      : {100*s_td.reference:.2f} cm -> {100*s_td.modified:.2f} cm (delta {100*s_td.delta:+.2f} cm)")
    print(f"标量代偿比 MAE (全)  : {s_rat.reference:.4f} -> {s_rat.modified:.4f} (delta {s_rat.delta:+.4f})")
    print(f"标量代偿比 MAE (BA患): {ba_rat.reference:.4f} -> {ba_rat.modified:.4f} (delta {ba_rat.delta:+.4f})")
    print(f"阶段 Macro-F1        : {f1_row.reference:.4f} -> {f1_row.modified:.4f} (delta {f1_row.delta:+.4f})")

    print("\n--- 三任务 × 三阶段患侧 SPARC 自动边界一致率与终点误差（V35_ref vs FK_v36）---")
    sub = sp[(sp.boundary == "predicted") & (sp.variant.isin(["V35_ref", "FK_v36"]))].copy()
    sub["acc_pct"] = (100 * sub["agreement"]).round(1)
    piv = sub.pivot_table(index=["task", "phase", "subset"], columns="variant", values=["acc_pct", "sparc_mae", "end_mae_ms"])
    print(piv.round(3).to_string())
    print("=" * 82, flush=True)


def run_v36_experiment():
    global REFERENCE_INFO, FK_PRIORS_V35, FK_PRIORS_V36
    FK_PRIORS_V35 = compute_v35_fk_priors(COMMON9, LENGTHS, hz=HZ, alpha=FK_ALPHA, lua_m=FK_LUA_M)
    FK_PRIORS_V36 = compute_v36_fk_priors(COMMON9, LENGTHS, hz=HZ, alpha=FK_ALPHA, lua_m=FK_LUA_M)
    cells = audit_executed_sources(globals().get("_ih", globals().get("In")))
    REFERENCE_INFO = resolve_v35_reference(
        REFERENCE_DIR, v36_legacy_config(), v35_fk_prior_protocol(), v36_environment(),
        RAW_DATA_HASH, CACHE_HASH, FOLD_PLAN, cells["cells"]["Cell 2"], cells["cells"]["Cell 3"],
        strict_env_match=STRICT_ENV_MATCH,
    )
    audit_freeze(BATCH_DIR / "batch_manifest.json", dict(
        experiment_id=EXPERIMENT_ID, run_id=RUN_ID, variants=EXPERIMENT_VARIANTS,
        reference=REFERENCE_INFO,
        v36_protocol=v36_fk_prior_protocol(
            FK_ALPHA, FK_LUA_M, V36_W_RESID_L2, V36_W_PHASE_RESID_L2, MIN_BEST_EPOCH, MIN_TRAIN_EPOCHS
        ),
        logic_sha256=audit_code_hash(globals(), LOGIC_NAMES),
    ))
    (BATCH_DIR / "TWO_VARIANTS_COMPLETED.json").unlink(missing_ok=True)
    result = audit_run_groups(EXPERIMENT_VARIANTS, run_variant, release_arm_memory)
    primary = audit_compare_groups(BATCH_DIR)
    print_v36_headline_report(BATCH_DIR)
    return result, primary
