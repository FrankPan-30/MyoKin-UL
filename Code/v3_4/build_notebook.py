"""Build a self-contained v3.4 Colab notebook. Does not execute any cells."""
import ast
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
BASE_SHA256="1205d6f185054c792dee85e56b9b4aea1e803b3b775ef532d2c8a9ecaa7ad780"


def one(source,old,new):
    if source.count(old)!=1:raise ValueError(f"Expected exactly one anchor: {old[:90]}")
    return source.replace(old,new,1)


def build():
    base=HERE.parent/"v3_2/Colab_Multitask_Distill_v3_2.ipynb"
    if hashlib.sha256(base.read_bytes()).hexdigest()!=BASE_SHA256:raise ValueError("Frozen v3.2 source changed")
    notebook=json.loads(base.read_text())
    sources=["".join(c["source"]) for c in notebook["cells"]]
    oldtrain=next(s for s in sources if s.startswith("# === Cell 4："))
    preprocess=next(s for s in sources if s.startswith("# === Cell 2："))
    model=next(s for s in sources if s.startswith("# === Cell 3："))
    io_source=(HERE/"experiment_io.py").read_text()
    physics=(HERE/"physical_losses.py").read_text()
    augmentation=(HERE/"augmentation.py").read_text()
    diagnostics=(HERE/"diagnostics.py").read_text()
    workflow=(HERE/"workflow.py").read_text()
    header=sources[1][:sources[1].index("# v3.2：")]+'''# v3.4：复用原 B；仅新训轻微 EMG 增益扰动学生。
EXPERIMENT_ID = "v3_4"
RUN_ID = "r01"
EXPERIMENT_VARIANTS = ["B_ref", "EMG_gain"]
GAIN_PROBABILITY = 0.50
GAIN_LOW = 0.90
GAIN_HIGH = 1.10
PHYS_WARMUP_EPOCHS = 5
PHYS_RAMP_EPOCHS = 5
REFERENCE_DIR = (OUT_ROOT / "v3_2_BA_HM_HH_emg6_split3201_student3201_r01" / "amplitude" if IN_COLAB
    else Path("../../model_results/v3_2_BA_HM_HH_emg6_split3201_student3201_r01/amplitude"))
if SELECTED_TASKS != ["BA", "HM", "HH"] or TEACHER_EMG_MODE != "emg6" or not USE_EMG_IN_STUDENT or not USE_PHYS_SKIP:
    raise ValueError("v3.4 fixes BA/HM/HH, teacher EMG6 and student EMG6 + physical skip")
if KD_TRIAL_WEIGHT != .15 or GAIN_PROBABILITY != .50 or GAIN_LOW != .90 or GAIN_HIGH != 1.10:
    raise ValueError("v3.4 predeclares trial KD .15, probability .50 and gain [.90,1.10]")
if not re.fullmatch(r"[A-Za-z0-9_-]+",RUN_ID):raise ValueError("Invalid RUN_ID")
BATCH_DIR = OUT_ROOT / f"v3_4_BA_HM_HH_{TEACHER_EMG_MODE}_split{SPLIT_SEED}_student{STUDENT_SEED}_{RUN_ID}"
BATCH_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR = BATCH_DIR / "B_ref"
print("v3.4 reference B:",REFERENCE_DIR,flush=True)
print("v3.4 output:",BATCH_DIR,flush=True)
'''
    header+=f'V32_TRAINING_SOURCE_SHA256 = "{hashlib.sha256(oldtrain.rstrip().encode()).hexdigest()}"\n'
    helper=oldtrain[:oldtrain.index("t_emg_key =")]
    helper=one(helper,'projector=None, tag="model", fold_label="", fold_number=None):',
        'projector=None, tag="model", fold_label="", fold_number=None, augmentation_context=None):')
    helper=one(helper,'    best_projector_state = None\n','''    best_projector_state = None
    if not use_kd or augmentation_context is None or emg_key != "emg6" or motion_key != "common9":
        raise ValueError("v3.4 only fits the augmented KD student")
    if set(UIDS[tr_idx]) != set(augmentation_context["fit_trial_ids"]) or set(UIDS[val_idx]) != set(augmentation_context["validation_trial_ids"]):
        raise ValueError("Fit/validation indices differ from registered fold")
    gain_config=gain_protocol(GAIN_PROBABILITY,GAIN_LOW,GAIN_HIGH)
''')
    helper=one(helper,'        perm = rng.permutation(tr_idx)','''        augmentation_rows=[]
        perm = rng.permutation(tr_idx)''')
    helper=one(helper,'            out = model(batch, motion_key, emg_key, masks=None)','''            student_batch,gain_rows=make_student_gain_view(batch,UIDS[chunk],augmentation_context["fit_trial_ids"],
                scalers,ACTIVE_PHYS_COLS,RUN_ID,fold_number,STUDENT_SEED,ep,gain_config)
            for record,idx in zip(gain_rows,chunk):
                record.update(subject=str(SUBJECTS[idx]),task=str(TASKS[idx]),group=str(GROUPS[idx]),side=str(SIDES[idx]))
            augmentation_rows.extend(gain_rows)
            out = model(student_batch, motion_key, emg_key, masks=None)''')
    # Intentionally leave masked reconstruction and teacher(batch) on the original clean batch.
    helper=one(helper,'        sched.step()','''        audit_write_csv(OUT_DIR/"augmentation"/f"fold_{fold_number:02d}"/f"epoch_{ep:03d}.csv",augmentation_rows)
        sched.step()''')
    helper=one(helper,'            v_phys = physical_terms(vo, val_batch, scalers, HZ)','''            v_phys = physical_terms(vo, val_batch, scalers, HZ)
            v_macro=validation_metrics(vo,val_batch,scalers,SUBJECTS[val_idx],
                augmentation_context["validation_subjects"],v_phys["curve"])''')
    helper=one(helper,'        history.append(dict(epoch=ep,','''        history.append(dict(epoch=ep,
                            val_scalar_peak_td_subject_macro_mae_m=v_macro["scalar_mae"][0],
                            val_scalar_path_subject_macro_mae_m=v_macro["scalar_mae"][1],
                            val_scalar_ratio_subject_macro_mae=v_macro["scalar_mae"][2],
                            val_phase_subject_macro_f1=v_macro["phase_f1"],
                            val_curve_path_subject_macro_mae_m=v_macro["curve_path_mae"],
                            augmentation_applied_trials=sum(r["applied"] for r in augmentation_rows),
                            augmentation_clip_count=sum(r["clip_count"] for r in augmentation_rows),''')
    begin=oldtrain.index("        # 3) 测试集推理")
    end=oldtrain.index("\ndef release_arm_memory():",begin)
    tail=oldtrain[begin:end].rstrip().replace("EXPERIMENT_ARM","variant")
    tail=tail.replace("v3.2 Curve-Amplitude and Physical Consistency","v3.4 Mild EMG Gain Augmentation")
    workflow=one(workflow,"        # __V34_EXPORT_TAIL__",tail)
    release=oldtrain[oldtrain.index("def release_arm_memory():"):oldtrain.index("def run_three_group_experiment():")]
    setup='''t_emg_key = "emg6"
t_emg_ch = 6
t_use_emg = True
s_emg_key = "emg6"
phys_dim = PHYS_X.shape[1]
FOLD_PLAN = make_fold_plan()
'''
    train=helper+setup+release+workflow
    names=[]
    for code in (preprocess,model,io_source,physics,augmentation,diagnostics,train):
        names += [node.name for node in ast.parse(code).body if isinstance(node,(ast.FunctionDef,ast.ClassDef))]
    train+=f'\nLOGIC_NAMES = {sorted(set(names))!r}\n'
    intro='''# V3.4：原 B 对照与轻微肌电增益增强

- B_ref：严格复用已完成 v3.2 amplitude（B），不重训。
- EMG_gain：从原 B 同一学生初始化和种子重新训练；只在 fit 主学生视图中，以 0.5 概率对每个试次六通道分别乘 U(0.9,1.1)，沿时间恒定，保持原 clip=2.5。
- 干净教师、干净掩码重建分支、运动学输入、物理/阶段标签、验证/测试与读出均不增强；同步重算四个试次肌电统计旁路，P95 和跨任务 VAF 固定。
- BA/HM/HH、划分、网络、幅值权重 .10、一致性 0、标量 KD .15、原联合验证损失早停和训练预算不变。
- 在线替换不增加独立患者数。每 epoch 记录全部父试次、增益、是否应用与裁剪，并校验已完成折身份。
- 先顺序复用 B_ref，再训练 EMG_gain；自动输出成对比较、三个标量保护指标及干净 fit/validation 诊断。缺失或不兼容 B 时停止。
- 详见同目录 README.md；此 notebook 已生成并验证，尚未进行 v3.4 研究训练。
'''
    cells=[]
    for kind,source in (("markdown",intro),("code",header),("code",io_source),("code",physics),
        ("code",augmentation),("code",diagnostics),("code",preprocess),("code",model),("code",train),
        ("code",'# === Cell 5：复用 B，顺序训练增益组并比较 ===\nVARIANT_RESULTS, PRIMARY_COMPARISON = run_v34_experiment()\n'),
        ("code",sources[-1])):
        cell=dict(cell_type=kind,metadata={},source=source.splitlines(keepends=True))
        if kind=="code":ast.parse(source);cell.update(execution_count=None,outputs=[])
        cells.append(cell)
    notebook["cells"]=cells
    destination=HERE/"Colab_Multitask_Distill_v3_4.ipynb"
    destination.write_text(json.dumps(notebook,ensure_ascii=False,indent=1)+"\n")
    print("Built",destination,destination.stat().st_size,"bytes; no cells executed")


if __name__=="__main__":build()
