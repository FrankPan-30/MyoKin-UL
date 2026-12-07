"""Generate the standalone v3.3 notebook without executing training or inference."""

import ast
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
BASE_SHA256="1205d6f185054c792dee85e56b9b4aea1e803b3b775ef532d2c8a9ecaa7ad780"


def one(source,old,new):
    if source.count(old)!=1:raise ValueError(f"Expected one anchor: {old[:100]}")
    return source.replace(old,new,1)


def build():
    base=HERE.parent/"v3_2/Colab_Multitask_Distill_v3_2.ipynb"
    if hashlib.sha256(base.read_bytes()).hexdigest()!=BASE_SHA256:
        raise ValueError("Frozen v3.2 notebook changed; review before rebuilding")
    notebook=json.loads(base.read_text())
    sources=["".join(c["source"]) for c in notebook["cells"]]
    oldtrain=next(s for s in sources if s.startswith("# === Cell 4："))
    preprocess=next(s for s in sources if s.startswith("# === Cell 2："))
    model=next(s for s in sources if s.startswith("# === Cell 3："))
    io_source=(HERE/"experiment_io.py").read_text()
    physics=(HERE/"physical_losses.py").read_text()
    selection=(HERE/"selection.py").read_text()
    workflow=(HERE/"workflow.py").read_text()
    header=sources[1][:sources[1].index("# v3.2：")]+'''# v3.3：复用 B_ref；B_low / B_guarded 共用一套低权重训练。
EXPERIMENT_ID = "v3_3"
RUN_ID = "r01"
EXPERIMENT_VARIANTS = ["B_ref", "B_low", "B_guarded"]
LOW_AMP_WEIGHT = 0.05
PHYS_WARMUP_EPOCHS = 5
PHYS_RAMP_EPOCHS = 5
REFERENCE_DIR = (OUT_ROOT / "v3_2_BA_HM_HH_emg6_split3201_student3201_r01" / "amplitude" if IN_COLAB
    else Path("../../model_results/v3_2_BA_HM_HH_emg6_split3201_student3201_r01/amplitude"))
if SELECTED_TASKS != ["BA", "HM", "HH"] or KD_TRIAL_WEIGHT != 0.15:
    raise ValueError("v3.3 keeps BA/HM/HH and trial distillation 0.15")
if LOW_AMP_WEIGHT <= 0:
    raise ValueError("LOW_AMP_WEIGHT must be positive")
if not re.fullmatch(r"[A-Za-z0-9_-]+", RUN_ID):
    raise ValueError("RUN_ID must use letters, digits, underscore or hyphen")
BATCH_DIR = OUT_ROOT / f"v3_3_BA_HM_HH_{TEACHER_EMG_MODE}_split{SPLIT_SEED}_student{STUDENT_SEED}_{RUN_ID}"
BATCH_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR = BATCH_DIR / "B_ref"
print("v3.3 reference B:", REFERENCE_DIR, flush=True)
print("v3.3 output:", BATCH_DIR, flush=True)
'''
    header+=f'V32_TRAINING_SOURCE_SHA256 = "{hashlib.sha256(oldtrain.rstrip().encode()).hexdigest()}"\n'

    # Preserve all original optimizer/scheduler/RNG/early-stop logic and preprocessing.
    helper=oldtrain[:oldtrain.index("t_emg_key =")]
    helper=one(helper,'projector=None, tag="model", fold_label="", fold_number=None):',
        'projector=None, tag="model", fold_label="", fold_number=None, selection_context=None):')
    helper=one(helper,'    best_projector_state = None\n','''    best_projector_state = None
    if selection_context is None or not use_kd:
        raise ValueError("v3.3 trains only the one low-weight KD trajectory with fixed validation context")
    selector = GuardedSelector(selection_context["reference_metrics"],
        selection_context["reference_training"]["best_epoch"])
    guarded_student = {k:v.detach().cpu().clone() for k,v in selection_context["reference_student"].items()}
    guarded_projector = {k:v.detach().cpu().clone() for k,v in selection_context["reference_projector"].items()}
''')
    helper=one(helper,'            v_phys = physical_terms(vo, val_batch, scalers, HZ)','''            v_phys = physical_terms(vo, val_batch, scalers, HZ)
            val_metrics = validation_metrics(vo, val_batch, scalers, SUBJECTS[val_idx],
                selection_context["validation_subjects"], v_phys["curve"])''')
    helper=one(helper,'        history.append(dict(epoch=ep,','''        if selector.consider(ep, val_metrics):
            guarded_student = cpu_state(model)
            guarded_projector = cpu_state(projector)
        history.append(dict(epoch=ep,
                            val_scalar_peak_td_subject_macro_mae_m=val_metrics["scalar_mae"][0],
                            val_scalar_path_subject_macro_mae_m=val_metrics["scalar_mae"][1],
                            val_scalar_ratio_subject_macro_mae=val_metrics["scalar_mae"][2],
                            val_phase_subject_macro_f1=val_metrics["phase_f1"],
                            val_curve_path_subject_macro_mae_m=val_metrics["curve_path_mae"],''')
    helper=one(helper,'        audit_write_csv(OUT_DIR / "training_history" / f"fold_{fold_number:02d}_{tag}.csv", history)',
        '''        audit_write_csv(OUT_DIR / "training_history" / f"fold_{fold_number:02d}_{tag}.csv", history)
        audit_write_csv(OUT_DIR / "selection" / f"fold_{fold_number:02d}_candidates.csv", selector.records)
        audit_write_json(OUT_DIR / "selection" / f"fold_{fold_number:02d}.json", selector.summary())''')
    helper=one(helper,'    return model\n','''    import copy
    guarded_info = selector.summary()
    if guarded_info["fallback_to_reference"]:
        guarded_training = copy.deepcopy(selection_context["reference_training"])
        guarded_training["selection"] = "B_ref fallback; internal-validation protections"
    else:
        guarded_training = copy.deepcopy(model.audit_training)
        chosen = guarded_info["selected_epoch"]
        guarded_training["best_epoch"] = chosen
        guarded_training["best_val"] = history[chosen-1]["val_loss"]
        guarded_training["selection"] = "protected internal-validation curve path MAE"
    for row in guarded_training["history"]:
        row["is_selected_for_variant"] = row["epoch"] == guarded_training["best_epoch"]
    model.guarded_snapshot = dict(student_kd=guarded_student, projector=guarded_projector,
                                  training=guarded_training)
    model.guarded_selection = guarded_info
    model.guarded_records = selector.records
    return model
''')

    # Reuse the independently audited inference/readout/export tail, with no training in it.
    begin=oldtrain.index("        # 3) 测试集推理")
    end=oldtrain.index("\ndef release_arm_memory():",begin)
    tail=oldtrain[begin:end].rstrip()
    tail=tail.replace("EXPERIMENT_ARM","variant").replace("v3.2 Curve-Amplitude and Physical Consistency","v3.3 Lower Amplitude and Protected Selection")
    workflow=one(workflow,"        # __V33_EXPORT_TAIL__",tail)
    release=oldtrain[oldtrain.index("def release_arm_memory():"):oldtrain.index("def run_three_group_experiment():")]
    setup='''t_emg_key = None if TEACHER_EMG_MODE == "none" else TEACHER_EMG_MODE
t_emg_ch = 0 if TEACHER_EMG_MODE == "none" else (12 if TEACHER_EMG_MODE == "emg12" else 6)
t_use_emg = TEACHER_EMG_MODE != "none"
s_emg_key = "emg6" if USE_EMG_IN_STUDENT else None
phys_dim = PHYS_X.shape[1] if USE_PHYS_SKIP else 0
FOLD_PLAN = make_fold_plan()
'''
    train=helper+setup+release+workflow
    names=[]
    for code in (preprocess,model,io_source,physics,selection,train):
        names += [node.name for node in ast.parse(code).body if isinstance(node,(ast.FunctionDef,ast.ClassDef))]
    train += f'\nLOGIC_NAMES = {sorted(set(names))!r}\n'
    intro='''# V3.3：复用 B，低幅值权重的一次训练、两种 checkpoint

- B_ref：完整复用已完成 v3.2 B（幅值 0.10），不重训。
- B_low：幅值权重 0.05，保留旧联合验证损失的早停与最佳模型选择。
- B_guarded：与 B_low 同一条训练轨迹，另存满足三个标量 MAE 不高于 B_ref、阶段 F1 不低于 B_ref 的最佳内部验证曲线路径 checkpoint。
- B_ref 本身也参与候选；没有更好的合格候选则回退，并报告回退折数。
- 每折只产生一个原子完成的 dual training bundle，恢复或导出 B_guarded 均不再次训练。B_ref 不兼容或缺失时明确停止，不自动重训。
- 网络、数据、划分、参考教师、标量蒸馏 0.15、warmup 与预算保持，软一致性权重为零。所有新选择只看内部验证集。
- 运行全部单元依序导出三组与两种比较。详见同目录 README.md。
- 本次只生成代码并验证，没有启动研究训练。硬件方案与旧版文件不变。
'''
    cells=[]
    for kind,source in (("markdown",intro),("code",header),("code",io_source),("code",physics),
        ("code",selection),("code",preprocess),("code",model),("code",train),
        ("code",'# === Cell 5：复用 B、只训练一套低权重学生并导出两种选择 ===\nVARIANT_RESULTS, PRIMARY_COMPARISON = run_v33_experiment()\n'),
        ("code",sources[-1])):
        cell=dict(cell_type=kind,metadata={},source=source.splitlines(keepends=True))
        if kind=="code":
            ast.parse(source)
            cell.update(execution_count=None,outputs=[])
        cells.append(cell)
    notebook["cells"]=cells
    destination=HERE/"Colab_Multitask_Distill_v3_3.ipynb"
    destination.write_text(json.dumps(notebook,ensure_ascii=False,indent=1)+"\n")
    print("Built",destination,destination.stat().st_size,"bytes; no cells executed")


if __name__=="__main__":
    build()
