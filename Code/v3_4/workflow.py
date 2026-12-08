"""V3.4 orchestration: reuse completed B; fit only the gain-augmented KD student."""

def v34_environment():
    return dict(python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,
        scipy=scipy.__version__,sklearn=sklearn.__version__,pandas=pd.__version__,device=str(DEVICE),
        cuda=torch.version.cuda,cudnn_deterministic=torch.backends.cudnn.deterministic,
        cudnn_benchmark=torch.backends.cudnn.benchmark,
        deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),cudnn=torch.backends.cudnn.version(),
        gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)


def v34_legacy_config():
    result={name:globals()[name] for name in (
        "SELECTED_TASKS","TEACHER_EMG_MODE","USE_EMG_IN_STUDENT","USE_PHYS_SKIP","N_FOLDS",
        "SPLIT_SEED","STUDENT_SEED","REFERENCE_SEED","TEACHER_EPOCHS","STUDENT_EPOCHS","BATCH_SIZE",
        "LR","WEIGHT_DECAY","DROPOUT","W_DENSE_CURVE","W_PHASE_SEG","W_TRIAL_NONLIN","W_RECON",
        "KD_FEAT_WEIGHT","KD_DENSE_WEIGHT","KD_TRIAL_WEIGHT","EARLY_STOP_PATIENCE",
        "PHYS_WARMUP_EPOCHS","PHYS_RAMP_EPOCHS")}
    result.update(AMP_WEIGHT=.1,CONS_WEIGHT=0.,AMP_TARGET_WEIGHT=.1,CONS_TARGET_WEIGHT=.05,
        active_phys_cols=ACTIVE_PHYS_COLS,nonlin_targets=NONLIN_TARGETS,
        teacher_initialization="seed+101*fold before constructor",cache_tasks=ALL_TASKS_4,sample_rate_hz=HZ)
    return result


def clean_diagnostic(model, spec, scalers, label):
    """Same eval-mode participant-macro metrics on clean fit and validation data."""
    model.eval()
    rows=[]
    for role in ("fit","validation"):
        idx=np.flatnonzero(np.isin(SUBJECTS,spec[f"{role}_subjects"]))
        batch=build_batch(idx,scalers)
        with torch.no_grad():
            out=model(batch,"common9",s_emg_key,masks=None)
            terms=physical_terms(out,batch,scalers,HZ)
        for task in ("ALL_TASKS","BA","HM","HH"):
            for group in ("all","healthy","affected","nonaffected"):
                selected=np.ones(len(idx),dtype=bool)
                if task!="ALL_TASKS":selected &= TASKS[idx]==task
                if group!="all":selected &= GROUPS[idx]==group
                loc=np.flatnonzero(selected)
                if not len(loc):continue
                take=torch.as_tensor(loc,device=out["pred_trial_z"].device)
                sub_out={k:out[k][take] for k in ("pred_trial_z","phase_logits")}
                sub_batch={k:(batch[k][take] if torch.is_tensor(batch[k]) else batch[k][loc])
                    for k in ("y_trial_raw","valid","phase_lbl")}
                sub_subjects=SUBJECTS[idx][loc]
                score=validation_metrics(sub_out,sub_batch,scalers,sub_subjects,sorted(set(sub_subjects)),terms["curve"][take])
                peak_error=abs(terms["curve"][take,1].detach().cpu().numpy()-sub_batch["y_trial_raw"][:,0])
                peak_mae=float(np.mean([peak_error[sub_subjects==subject].mean() for subject in sorted(set(sub_subjects))]))
                rows.append(dict(fold=spec["fold"],model=label,role=role,task=task,group=group,view="clean_eval",
                    n_subjects=len(score["subjects"]),n_trials=score["n_trials"],
                    scalar_peak_td_mae_m=score["scalar_mae"][0],scalar_path_mae_m=score["scalar_mae"][1],
                    scalar_ratio_mae=score["scalar_mae"][2],curve_path_mae_m=score["curve_path_mae"],
                    curve_peak_td_mae_m=peak_mae,phase_macro_f1=score["phase_f1"]))
    audit_write_csv(OUT_DIR/"diagnostics"/f"fold_{spec['fold']:02d}_{label}_clean_fit_val.csv",rows)
    return rows


def gain_log_manifest(spec, epochs):
    directory=OUT_DIR/"augmentation"/f"fold_{spec['fold']:02d}"
    files=sorted(directory.glob("epoch_*.csv"))
    if [p.name for p in files]!=[f"epoch_{ep:03d}.csv" for ep in range(1,epochs+1)]:
        raise ValueError("Incomplete or stale augmentation epoch logs")
    expected=set(map(str,spec["fit_trial_ids"]))
    for ep,path in enumerate(files,1):
        frame=pd.read_csv(path,dtype={"parent_trial_id":str,"rng_seed":str})
        if len(frame)!=len(expected) or set(frame.parent_trial_id)!=expected or frame.parent_trial_id.duplicated().any():
            raise ValueError("Augmentation parent coverage differs from clean fit trials")
        if not (frame.epoch==ep).all() or not (frame.fold==spec["fold"]).all():raise ValueError("Augmentation log fold/epoch mismatch")
    return {p.name:audit_file_hash(p) for p in files}


def v34_load_fold(variant,spec,scalers,identity):
    fold=spec["fold"]
    reference=load_b_reference(REFERENCE_INFO,spec,scalers)
    teacher,direct,student,projector=make_models(REFERENCE_SEED+101*fold,STUDENT_SEED+101*fold)
    teacher.load_state_dict(reference["teacher"]);direct.load_state_dict(reference["student_direct"])
    teacher.eval();teacher.requires_grad_(False);direct.eval()
    path=OUT_DIR/f"fold_{fold:02d}.pt"
    created=False
    if path.exists():
        if not RESUME_FROM_CHECKPOINT:raise ValueError("Completed fold exists; enable checked restore or choose a new RUN_ID")
        saved=audit_load_checkpoint(path,identity,scalers)
        if variant=="EMG_gain" and saved.get("augmentation_log_sha256")!=audit_hash(gain_log_manifest(spec,saved["training"]["Student_KD"]["epochs_ran"])):
            raise ValueError("Augmentation logs changed after checkpoint publication")
        for key,model in (("teacher",teacher),("student_direct",direct)):
            if not states_equal(saved[key],reference[key]):raise ValueError("Frozen reference weights changed")
        student.load_state_dict(saved["student_kd"]);projector.load_state_dict(saved["projector"])
        training=saved["training"]
        if variant=="B_ref":
            if not states_equal(saved["student_kd"],reference["student_kd"]) or not states_equal(saved["projector"],reference["projector"]):
                raise ValueError("B_ref must contain the original B weights")
    elif variant=="B_ref":
        student.load_state_dict(reference["student_kd"]);projector.load_state_dict(reference["projector"])
        training=reference["training"]
        audit_save_checkpoint(path,dict(schema=AUDIT_SCHEMA,identity=identity,teacher=cpu_state(teacher),
            student_direct=cpu_state(direct),student_kd=cpu_state(student),projector=cpu_state(projector),
            scalers=scalers,training=training,augmentation_log_sha256=None))
    else:
        # Diagnostic uses frozen B, then restores the fresh paired initialization (never fine-tunes B).
        initial=cpu_state(student)
        student.load_state_dict(reference["student_kd"])
        clean_diagnostic(student,spec,scalers,"B_ref")
        student.load_state_dict(initial);del initial
        fit_idx=np.flatnonzero(np.isin(SUBJECTS,spec["fit_subjects"]))
        val_idx=np.flatnonzero(np.isin(SUBJECTS,spec["validation_subjects"]))
        log_dir=OUT_DIR/"augmentation"/f"fold_{fold:02d}"
        log_dir.mkdir(parents=True,exist_ok=True)
        # An interrupted fold starts from its paired seed; remove only this incomplete fold's epoch logs.
        for p in log_dir.glob("epoch_*.csv"):p.unlink()
        student=train_one_model(student,fit_idx,val_idx,scalers,"common9",s_emg_key,STUDENT_EPOCHS,
            STUDENT_SEED+101*fold+2,teacher=teacher,t_emg_key=t_emg_key,projector=projector,
            tag="Student_KD",fold_label=f"F{fold}/{N_FOLDS}",fold_number=fold,augmentation_context=spec)
        training=dict(reference["training"],Student_KD=student.audit_training)
        logs=gain_log_manifest(spec,training["Student_KD"]["epochs_ran"])
        audit_write_json(log_dir/"manifest.json",logs)
        audit_save_checkpoint(path,dict(schema=AUDIT_SCHEMA,identity=identity,teacher=cpu_state(teacher),
            student_direct=cpu_state(direct),student_kd=cpu_state(student),projector=cpu_state(projector),
            scalers=scalers,training=training,augmentation_log_sha256=audit_hash(logs)))
        created=True
    student.eval();projector.eval()
    clean_diagnostic(student,spec,scalers,variant)
    return teacher,direct,student,projector,training,created


def run_variant(variant):
    global OUT_DIR,AMP_WEIGHT,CONS_WEIGHT
    if variant not in V34_VARIANTS:raise ValueError("Unknown v3.4 variant")
    OUT_DIR=BATCH_DIR/variant;OUT_DIR.mkdir(parents=True,exist_ok=True)
    AMP_WEIGHT=.1;CONS_WEIGHT=0.
    augmentation=gain_protocol(0. if variant=="B_ref" else GAIN_PROBABILITY,GAIN_LOW,GAIN_HIGH)
    config=dict(v34_legacy_config(),AUGMENTATION=augmentation)
    actual_environment=v34_environment()
    # Record each observed GPU without making that GPU part of fold or protocol identity.
    audit_write_json(OUT_DIR/"environment_records"/f"{audit_hash(actual_environment)}.json",actual_environment)
    identity_environment=audit_environment_identity(actual_environment)
    logic_hash=audit_code_hash(globals(),LOGIC_NAMES)
    executed=audit_executed_sources(globals().get("_ih",globals().get("In")))
    protocol=dict(config=v34_legacy_config(),augmentation=gain_protocol(GAIN_PROBABILITY,GAIN_LOW,GAIN_HIGH),
        folds=FOLD_PLAN,trial_manifest=TRIAL_MANIFEST,reference=REFERENCE_INFO,
        data_sha256=RAW_DATA_HASH,cache_sha256=CACHE_HASH,environment=identity_environment,
        logic_sha256=logic_hash,cells_sha256=executed["sha256"],contrasts=["EMG_gain_minus_B_ref"],
        primary_metric="ALL_TASKS/curve_integrated_wrist_path/participant_macro_MAE",
        safeguards=["all three scalar MAEs","BA scalar MAEs","phase F1"],subgroups=["HM affected"],
        stopping="original joint validation loss; patience 15, minimum 15 epochs; clean validation only",
        reference_policy="B_ref imported; teacher/direct frozen; gain student starts from paired fresh initialization",
        augmentation_budget="online replacement, same fit parents, epochs and updates; no subject inflation")
    protocol_hash=audit_freeze(BATCH_DIR/"comparison_protocol.json",protocol)
    payload=dict(experiment_id=EXPERIMENT_ID,run_id=RUN_ID,arm=variant,config=config,
        protocol_sha256=protocol_hash,data_sha256=RAW_DATA_HASH,cache_sha256=CACHE_HASH,
        environment=identity_environment,reference_source=REFERENCE_INFO)
    EXPERIMENT_HASH=audit_freeze(OUT_DIR/"experiment_manifest.json",payload)
    audit_freeze(OUT_DIR/"comparison_protocol.json",protocol)
    audit_write_json(OUT_DIR/"executed_sources.json",executed)
    audit_write_json(OUT_DIR/"raw_source_manifest.json",RAW_SOURCE_MANIFEST)
    audit_write_json(OUT_DIR/"fold_splits.json",FOLD_PLAN)
    audit_write_csv(OUT_DIR/"trial_manifest.csv",TRIAL_MANIFEST)
    audit_atomic(OUT_DIR/"calibration_parameters.npz",lambda tmp:tmp.write_bytes(calibration_npz_bytes(pack)))
    (OUT_DIR/"COMPLETED.json").unlink(missing_ok=True)
    assignments=[]
    for spec in FOLD_PLAN:
        for role in ("fit","validation","test"):
            assignments.extend(dict(fold=spec["fold"],trial_id=uid,role=role) for uid in spec[f"{role}_trial_ids"])
    audit_write_csv(OUT_DIR/"fold_assignments.csv",assignments)
    trial_rows,dense_rows,hybrid_lca_rows,cohort_rows,best_epoch_rows=[],[],[],[],[]
    activities=[]
    t0=time.time();trained_folds=0;t_train_only=0.
    for fold_spec in FOLD_PLAN:
        fold=fold_spec["fold"]
        fit_idx=np.flatnonzero(np.isin(SUBJECTS,fold_spec["fit_subjects"]))
        val_idx=np.flatnonzero(np.isin(SUBJECTS,fold_spec["validation_subjects"]))
        tr_all_idx=np.flatnonzero(np.isin(SUBJECTS,fold_spec["fit_subjects"]+fold_spec["validation_subjects"]))
        te_idx=np.flatnonzero(np.isin(SUBJECTS,fold_spec["test_subjects"]))
        scalers=fit_fold_scalers(fit_idx)
        checkpoint_identity=dict(experiment_sha256=EXPERIMENT_HASH,protocol_sha256=protocol_hash,
            fold_sha256=audit_hash(fold_spec),fold=fold,data_sha256=RAW_DATA_HASH,cache_sha256=CACHE_HASH,
            reference_checkpoint_sha256=REFERENCE_INFO["checkpoint_sha256"][f"fold_{fold:02d}.pt"],
            executed_logic_sha256=logic_hash,executed_cells_sha256=executed["sha256"])
        start=time.time()
        teacher,student_direct,student_kd,projector,training,created=v34_load_fold(variant,fold_spec,scalers,checkpoint_identity)
        if created:trained_folds+=1;t_train_only+=time.time()-start
        activities.append(dict(fold=fold,variant=variant,new_student_fit_this_execution=created,
            source_reference_checkpoint_sha256=REFERENCE_INFO["checkpoint_sha256"][f"fold_{fold:02d}.pt"],
            selected_source="original_joint_validation" if variant=="EMG_gain" else "original_B"))
        audit_write_csv(OUT_DIR/"training_activity.csv",activities)
        audit_save_scalers(OUT_DIR/"scalers"/f"fold_{fold:02d}.npz",scalers)
        for name,stats in training.items():
            audit_write_csv(OUT_DIR/"training_history"/f"fold_{fold:02d}_{name}.csv",stats["history"])
            audit_write_json(OUT_DIR/"training_history"/f"fold_{fold:02d}_{name}.json",stats)
            best_epoch_rows.append(dict(fold=fold,model=name,best_epoch=stats["best_epoch"],
                epochs_ran=stats["epochs_ran"],best_val=stats["best_val"],
                selected_source=variant if name=="Student_KD" else "B_ref"))
        audit_write_csv(OUT_DIR/"best_epochs.csv",best_epoch_rows)
        # __V34_EXPORT_TAIL__


def run_v34_experiment():
    global REFERENCE_INFO
    cells=audit_executed_sources(globals().get("_ih",globals().get("In")))
    REFERENCE_INFO=resolve_b_reference(REFERENCE_DIR,v34_legacy_config(),v34_environment(),RAW_DATA_HASH,CACHE_HASH,
        FOLD_PLAN,cells["cells"]["Cell 2"],cells["cells"]["Cell 3"],V32_TRAINING_SOURCE_SHA256)
    audit_freeze(BATCH_DIR/"batch_manifest.json",dict(experiment_id=EXPERIMENT_ID,run_id=RUN_ID,
        variants=EXPERIMENT_VARIANTS,reference=REFERENCE_INFO,
        augmentation=gain_protocol(GAIN_PROBABILITY,GAIN_LOW,GAIN_HIGH),logic_sha256=audit_code_hash(globals(),LOGIC_NAMES)))
    (BATCH_DIR/"TWO_VARIANTS_COMPLETED.json").unlink(missing_ok=True)
    result=audit_run_groups(EXPERIMENT_VARIANTS,run_variant,release_arm_memory)
    primary=audit_compare_groups(BATCH_DIR)
    print("v3.4 completed: B_ref reused; only EMG_gain student newly fit per fold",flush=True)
    return result,primary
