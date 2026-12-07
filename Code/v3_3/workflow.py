"""V3.3 orchestration, embedded in notebook after the frozen model/training helpers.

This file defines functions only. The notebook supplies data, model classes and constants.
"""


def v33_environment():
    return dict(python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,
        scipy=scipy.__version__,sklearn=sklearn.__version__,pandas=pd.__version__,device=str(DEVICE),
        cuda=torch.version.cuda,cudnn_deterministic=torch.backends.cudnn.deterministic,
        cudnn_benchmark=torch.backends.cudnn.benchmark,
        deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),cudnn=torch.backends.cudnn.version(),
        gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)


def v33_legacy_config():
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


def v33_load_fold(variant, spec, scalers, protocol_hash, logic_hash, cells_hash):
    """B_ref imports; B_low fits at most once; B_guarded can only load a complete shared bundle."""
    fold=spec["fold"]
    reference=load_b_reference(REFERENCE_INFO,spec,scalers)
    teacher,direct,student,projector=make_models(REFERENCE_SEED+101*fold,STUDENT_SEED+101*fold)
    teacher.load_state_dict(reference["teacher"])
    direct.load_state_dict(reference["student_direct"])
    teacher.eval();teacher.requires_grad_(False);direct.eval()
    if variant=="B_ref":
        student.load_state_dict(reference["student_kd"]);projector.load_state_dict(reference["projector"])
        student.eval();projector.eval()
        selection=dict(selected_source="B_ref",selected_epoch=reference["training"]["Student_KD"]["best_epoch"],
                       fallback_to_reference=True,role="reference_only")
        return teacher,direct,student,projector,reference["training"],selection,None,False
    identity=dict(protocol_sha256=protocol_hash,fold_sha256=audit_hash(spec),
        reference_checkpoint_sha256=REFERENCE_INFO["checkpoint_sha256"][f"fold_{fold:02d}.pt"],
        logic_sha256=logic_hash,cells_sha256=cells_hash,data_sha256=RAW_DATA_HASH,cache_sha256=CACHE_HASH,
        training_config_sha256=audit_hash(dict(v33_legacy_config(),AMP_WEIGHT=LOW_AMP_WEIGHT)))
    path=BATCH_DIR/"training_bundles"/f"fold_{fold:02d}.pt"
    if variant=="B_guarded":
        # No factory/trainer is passed on this path. Missing bundles cannot trigger another fit.
        if not path.exists():raise FileNotFoundError("Run B_low first; its complete dual bundle is required")
        bundle=load_dual_bundle(path,identity,scalers)
        created=False
    else:
        def fit_once():
            initial=cpu_state(student)
            student.load_state_dict(reference["student_kd"]);student.eval()
            val_idx=np.flatnonzero(np.isin(SUBJECTS,spec["validation_subjects"]))
            val_batch=build_batch(val_idx,scalers)
            with torch.no_grad():
                out=student(val_batch,"common9",s_emg_key,masks=None)
                terms=physical_terms(out,val_batch,scalers,HZ)
                metrics=validation_metrics(out,val_batch,scalers,SUBJECTS[val_idx],spec["validation_subjects"],terms["curve"])
            student.load_state_dict(initial)
            del initial,out,terms,val_batch
            context=dict(reference_metrics=metrics,reference_student=reference["student_kd"],
                reference_projector=reference["projector"],reference_training=reference["training"]["Student_KD"],
                validation_subjects=spec["validation_subjects"])
            fit_idx=np.flatnonzero(np.isin(SUBJECTS,spec["fit_subjects"]))
            trained=train_one_model(student,fit_idx,val_idx,scalers,"common9",s_emg_key,STUDENT_EPOCHS,
                STUDENT_SEED+101*fold+2,teacher=teacher,t_emg_key=t_emg_key,projector=projector,
                tag="Student_KD",fold_label=f"F{fold}/{N_FOLDS}",fold_number=fold,selection_context=context)
            return dict(B_low=dict(student_kd=cpu_state(trained),projector=cpu_state(projector),training=trained.audit_training),
                        B_guarded=trained.guarded_snapshot,selection=trained.guarded_selection,
                        candidate_records=trained.guarded_records)
        bundle,created=load_or_train_dual(path,identity,scalers,fit_once)
    view=bundle[variant]
    student.load_state_dict(view["student_kd"]);projector.load_state_dict(view["projector"])
    student.eval();projector.eval()
    training=dict(reference["training"],Student_KD=view["training"])
    selection=(dict(bundle["selection"],role=variant) if variant=="B_guarded" else
        dict(selected_source="B_low",selected_epoch=view["training"]["best_epoch"],
             fallback_to_reference=False,role=variant,guarded_decision=bundle["selection"]))
    audit_write_json(OUT_DIR/"selection"/f"fold_{fold:02d}.json",selection)
    audit_write_csv(OUT_DIR/"selection"/f"fold_{fold:02d}_candidates.csv",bundle["candidate_records"])
    return teacher,direct,student,projector,training,selection,audit_file_hash(path),created


def run_variant(variant):
    global OUT_DIR,AMP_WEIGHT,CONS_WEIGHT
    if variant not in V33_VARIANTS:raise ValueError("Unknown v3.3 variant")
    OUT_DIR=BATCH_DIR/variant;OUT_DIR.mkdir(parents=True,exist_ok=True)
    AMP_WEIGHT=.1 if variant=="B_ref" else LOW_AMP_WEIGHT
    CONS_WEIGHT=0.
    config=dict(v33_legacy_config(),AMP_WEIGHT=AMP_WEIGHT,
        SELECTION_RULE="guarded_validation" if variant=="B_guarded" else "original_joint_validation",
        LOW_AMP_WEIGHT=LOW_AMP_WEIGHT,GUARD_NUMERIC_EPS=1e-12)
    logic_hash=audit_code_hash(globals(),LOGIC_NAMES)
    executed=audit_executed_sources(globals().get("_ih",globals().get("In")))
    shared={k:v for k,v in config.items() if k not in ("AMP_WEIGHT","SELECTION_RULE")}
    protocol=dict(config=shared,folds=FOLD_PLAN,trial_manifest=TRIAL_MANIFEST,reference=REFERENCE_INFO,
        data_sha256=RAW_DATA_HASH,cache_sha256=CACHE_HASH,environment=v33_environment(),
        logic_sha256=logic_hash,cells_sha256=executed["sha256"],
        contrasts=["B_low_minus_B_ref","B_guarded_minus_B_low"],
        guard="three internal-validation participant-macro scalar MAEs <= B_ref and F1 >= B_ref; B_ref included",
        primary_metric="ALL_TASKS/curve_integrated_wrist_path/participant_macro_MAE",
        safeguards=["all three scalar MAEs","BA scalar MAEs","phase F1"],subgroups=["HM affected"],
        stopping="original joint validation loss; patience 15, minimum 15 epochs; guarded selector does not stop training")
    protocol_hash=audit_freeze(BATCH_DIR/"comparison_protocol.json",protocol)
    payload=dict(experiment_id=EXPERIMENT_ID,run_id=RUN_ID,arm=variant,config=config,
        protocol_sha256=protocol_hash,data_sha256=RAW_DATA_HASH,cache_sha256=CACHE_HASH,
        environment=v33_environment(),reference_source=REFERENCE_INFO)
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
            fold_sha256=audit_hash(fold_spec),fold=fold,data_sha256=RAW_DATA_HASH,cache_sha256=CACHE_HASH)
        start=time.time()
        teacher,student_direct,student_kd,projector,training,selection,bundle_hash,created=v33_load_fold(
            variant,fold_spec,scalers,protocol_hash,logic_hash,executed["sha256"])
        audit_write_json(OUT_DIR/"selection"/f"fold_{fold:02d}.json",selection)
        if created:trained_folds+=1;t_train_only+=time.time()-start
        path=OUT_DIR/f"fold_{fold:02d}.pt"
        if path.exists():
            saved=audit_load_checkpoint(path,checkpoint_identity,scalers)
            if saved.get("source_bundle_sha256")!=bundle_hash:raise ValueError("Variant wrapper points to a different dual bundle")
            for key,model in (("teacher",teacher),("student_direct",student_direct),("student_kd",student_kd),("projector",projector)):
                if not states_equal(saved[key],model.state_dict()):raise ValueError("Variant weights differ from the canonical selected snapshot")
        else:
            audit_save_checkpoint(path,dict(schema=AUDIT_SCHEMA,identity=checkpoint_identity,
                teacher=teacher.state_dict(),student_direct=student_direct.state_dict(),student_kd=student_kd.state_dict(),
                projector=projector.state_dict(),scalers=scalers,training=training,source_bundle_sha256=bundle_hash,
                selection=selection))
        activities.append(dict(fold=fold,variant=variant,new_student_fit_this_execution=created,
            source_bundle_sha256=bundle_hash or "",selected_source=selection["selected_source"],
            fallback_to_reference=selection["fallback_to_reference"] if variant=="B_guarded" else False))
        audit_write_csv(OUT_DIR/"training_activity.csv",activities)
        audit_save_scalers(OUT_DIR/"scalers"/f"fold_{fold:02d}.npz",scalers)
        for name,stats in training.items():
            audit_write_csv(OUT_DIR/"training_history"/f"fold_{fold:02d}_{name}.csv",stats["history"])
            audit_write_json(OUT_DIR/"training_history"/f"fold_{fold:02d}_{name}.json",stats)
            best_epoch_rows.append(dict(fold=fold,model=name,best_epoch=stats["best_epoch"],
                epochs_ran=stats["epochs_ran"],best_val=stats["best_val"],
                selected_source=selection["selected_source"] if name=="Student_KD" else "B_ref"))
        audit_write_csv(OUT_DIR/"best_epochs.csv",best_epoch_rows)
        # __V33_EXPORT_TAIL__


def run_v33_experiment():
    global REFERENCE_INFO
    cells=audit_executed_sources(globals().get("_ih",globals().get("In")))
    REFERENCE_INFO=resolve_b_reference(REFERENCE_DIR,v33_legacy_config(),v33_environment(),RAW_DATA_HASH,CACHE_HASH,
        FOLD_PLAN,cells["cells"]["Cell 2"],cells["cells"]["Cell 3"],V32_TRAINING_SOURCE_SHA256)
    audit_freeze(BATCH_DIR/"batch_manifest.json",dict(experiment_id=EXPERIMENT_ID,run_id=RUN_ID,
        variants=EXPERIMENT_VARIANTS,reference=REFERENCE_INFO,low_amp_weight=LOW_AMP_WEIGHT,
        logic_sha256=audit_code_hash(globals(),LOGIC_NAMES)))
    (BATCH_DIR/"THREE_VARIANTS_COMPLETED.json").unlink(missing_ok=True)
    result=audit_run_groups(EXPERIMENT_VARIANTS,run_variant,release_arm_memory)
    primary=audit_compare_groups(BATCH_DIR)
    files=sorted((BATCH_DIR/"training_bundles").glob("fold_*.pt"))
    if len(files)!=N_FOLDS:raise ValueError("Expected one complete dual bundle per fold")
    audit_write_json(BATCH_DIR/"training_bundle_manifest.json",{p.name:audit_file_hash(p) for p in files})
    fallback=sum(json.loads((BATCH_DIR/"B_guarded/selection"/f"fold_{f:02d}.json").read_text())["fallback_to_reference"] for f in range(1,N_FOLDS+1))
    audit_write_json(BATCH_DIR/"selection_overview.json",dict(total_folds=N_FOLDS,
        distinct_low_training_bundles=len(files),guarded_fallback_folds=fallback,
        guarded_low_snapshot_folds=N_FOLDS-fallback,guarded_additional_training_runs=0))
    done=json.loads((BATCH_DIR/"THREE_VARIANTS_COMPLETED.json").read_text())
    done.update(training_bundle_manifest_sha256=audit_file_hash(BATCH_DIR/"training_bundle_manifest.json"),
                selection_overview_sha256=audit_file_hash(BATCH_DIR/"selection_overview.json"))
    audit_write_json(BATCH_DIR/"THREE_VARIANTS_COMPLETED.json",done)
    print("v3.3 completed: B_ref reused; one low-weight trajectory per fold; guarded fallback folds:",fallback,flush=True)
    return result,primary
