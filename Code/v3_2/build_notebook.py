"""Build standalone v3.2 from the frozen v3.1 notebook and readable support sources.

Generation only: this script never executes notebook cells or starts training.
"""

import ast
import hashlib
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE_SHA256 = "ed79f30aa020a5d75dba0c3da40b36b7bf64b7927425d1523335d6b66b34b5a5"


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Expected one source anchor: {old[:100]!r}")
    return text.replace(old, new, 1)


def build():
    base = HERE.parent / "v3/Colab_Multitask_Distill_v3_1.ipynb"
    if hashlib.sha256(base.read_bytes()).hexdigest() != BASE_SHA256:
        raise ValueError("Frozen v3.1 source changed; review before rebuilding v3.2")
    notebook = json.loads(base.read_text())
    sources = ["".join(c["source"]) for c in notebook["cells"]]
    io_source = (HERE / "experiment_io.py").read_text()
    physics_source = (HERE / "physical_losses.py").read_text()
    header = sources[1]
    header = replace_once(header, "SEED = 3201", "SPLIT_SEED = 3201\nSTUDENT_SEED = 3201\nREFERENCE_SEED = 3201")
    header = replace_once(header, 'Path("../../emg_dataset")', 'Path("../../emg_dataset")')
    point = header.index("# v3.1 统一实验")
    header = header[:point] + '''# v3.2：A/B/C 顺序运行；默认只做一个学生种子，重复时保持 SPLIT_SEED 不变。
EXPERIMENT_ID = "v3_2"
RUN_ID = "r01"
COMPARISON_ID = f"v3_2_physics_split{SPLIT_SEED}_student{STUDENT_SEED}_{RUN_ID}"
EXPERIMENT_ARMS = ["baseline", "amplitude", "amplitude_consistency"]
AMP_TARGET_WEIGHT = 0.10
CONS_TARGET_WEIGHT = 0.05
PHYS_WARMUP_EPOCHS = 5
PHYS_RAMP_EPOCHS = 5
REFERENCE_MODE = "reuse_v3_1"  # reuse_v3_1 | auto | train_in_A
REUSE_BASELINE_A = True  # 配方/种子/环境匹配时直接导入已完成的 A，不再训练 KD
REFERENCE_DIR = (OUT_ROOT / "v3_1_BA_HM_HH_emg6_r01" / "baseline" if IN_COLAB
                 else Path("../../model_results/v3_1_BA_HM_HH_emg6_r01/baseline"))
# 默认需要完整 v3.1 基准；缺少文件时先修正路径或上传上轮产物。
# 仅在明确需要新参考时设置 train_in_A；auto 允许缺少目录时在 A 建立参考。
for value in (EXPERIMENT_ID, RUN_ID, COMPARISON_ID):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", value):
        raise ValueError("实验 ID 仅允许字母、数字、下划线和横线")
if SELECTED_TASKS != ["BA", "HM", "HH"] or KD_TRIAL_WEIGHT != 0.15:
    raise ValueError("本轮固定 BA/HM/HH 与标量蒸馏权重 0.15")
BATCH_DIR = OUT_ROOT / f"{EXPERIMENT_ID}_{'_'.join(SELECTED_TASKS)}_{TEACHER_EMG_MODE}_split{SPLIT_SEED}_student{STUDENT_SEED}_{RUN_ID}"
BATCH_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR = BATCH_DIR / "baseline"
print("Data directory:", DRIVE_DATA_DIR, flush=True)
print("v3.2 three-group output:", BATCH_DIR, flush=True)
'''
    header += f'V31_TRAINING_SOURCE_SHA256 = "{hashlib.sha256(sources[5].rstrip().encode()).hexdigest()}"\n'
    train = sources[5]
    train = replace_once(train, "        ep_tot, ep_dns, ep_ph, ep_tr, ep_kd = [], [], [], [], []", """        ep_tot, ep_dns, ep_ph, ep_tr, ep_kd = [], [], [], [], []
        ep_amp, ep_cons, ep_original = [], [], []
        physics_enabled = use_kd and tag == "Student_KD"
        effective_amp = effective_cons = 0.0""")
    train = replace_once(train, "            opt.zero_grad(set_to_none=True)", """            # Same forward pass; new losses never alter Teacher/Direct objectives.
            terms = physical_terms(out, batch, scalers, HZ)
            ep_original.append(float(loss.detach()))
            loss, effective_amp, effective_cons = add_physical_loss(
                loss, terms, ep, AMP_WEIGHT, CONS_WEIGHT, physics_enabled,
                PHYS_WARMUP_EPOCHS, PHYS_RAMP_EPOCHS)
            ep_amp.append(float(terms["amp"].detach()))
            ep_cons.append(float(terms["cons"].detach()))
            opt.zero_grad(set_to_none=True)""")
    train = replace_once(train, "            val_loss = float((W_DENSE_CURVE * v_dns + W_PHASE_SEG * v_ph + W_TRIAL_NONLIN * v_tr).item())", """            # Identical early-stop monitor for A/B/C: the original validation objective.
            val_loss = float((W_DENSE_CURVE * v_dns + W_PHASE_SEG * v_ph + W_TRIAL_NONLIN * v_tr).item())
            v_phys = physical_terms(vo, val_batch, scalers, HZ)""")
    train = replace_once(train, '                            train_kd_loss=float(np.mean(ep_kd)),', '''                            train_kd_loss=float(np.mean(ep_kd)),
                            train_original_loss=float(np.mean(ep_original)),
                            train_amp_loss=float(np.mean(ep_amp)), train_cons_loss=float(np.mean(ep_cons)),
                            amp_weight_effective=effective_amp, cons_weight_effective=effective_cons,
                            val_amp_loss=float(v_phys["amp"]), val_cons_loss=float(v_phys["cons"]),
                            val_curve_wrist_path_mae_m=float(v_phys["curve_mae_m"][0]),
                            val_curve_peak_td_mae_m=float(v_phys["curve_mae_m"][1]),
                            val_head_wrist_path_mae_m=float(v_phys["head_mae_m"][0]),
                            val_head_peak_td_mae_m=float(v_phys["head_mae_m"][1]),
                            val_path_consistency_gap_m=float(v_phys["gap_m"][0]),
                            val_td_consistency_gap_m=float(v_phys["gap_m"][1]),''')
    train = replace_once(train, '            kd_str = f" kd={np.mean(ep_kd):.3f}" if use_kd else ""', '''            kd_str = f" kd={np.mean(ep_kd):.3f}" if use_kd else ""
            kd_str += f" amp={np.mean(ep_amp):.3f}*{effective_amp:.3f} cons={np.mean(ep_cons):.3f}*{effective_cons:.3f}"''')
    train = replace_once(train, '                           phase_prob, PHASE_LBL[indices], embeddings, HZ)', '''                           phase_prob, PHASE_LBL[indices], embeddings, HZ)
        audit_write_csv(OUT_DIR / "physical_predictions" / f"fold_{export_fold:02d}_{export_model}.csv",
            audit_curve_rows(metadata, LENGTHS[indices], pred_dense, DENSE2[indices], pred_trial,
                             TARGETS_RAW[indices][:, NONLIN_IDX], HZ))''')
    train = train.replace("random_state=SEED)", "random_state=SPLIT_SEED)")
    train = train.replace("np.random.default_rng(SEED + number)", "np.random.default_rng(SPLIT_SEED + number)")
    train = replace_once(train, "def make_models(f_seed):", "def make_models(f_seed, student_seed=None):")
    train = replace_once(train, "    return teacher, direct, kd, projector", """    if student_seed is not None and student_seed != f_seed:
        set_seed(student_seed + 1)
        kd = DenseJointSemanticNet(9, 6, len(SELECTED_TASKS), 20, 24, len(NONLIN_TARGETS), phys_dim, USE_EMG_IN_STUDENT, DROPOUT).to(DEVICE)
        projector = nn.Linear(24, 32).to(DEVICE)
    return teacher, direct, kd, projector""")
    train = re.sub(r"^LOGIC_NAMES = .*\n", "", train, flags=re.M)
    start = train.index("def run_experiment(arm):")
    end = train.index("    RUN_CONFIG =", start)
    train = train[:start] + '''def run_experiment(arm):
    global EXPERIMENT_ARM, AMP_WEIGHT, CONS_WEIGHT, OUT_DIR
    if arm not in ARM_SETTINGS:
        raise ValueError("Unknown v3.2 arm")
    EXPERIMENT_ARM = arm
    AMP_WEIGHT, CONS_WEIGHT = (ARM_SETTINGS[arm][key] for key in ("AMP_WEIGHT", "CONS_WEIGHT"))
    OUT_DIR = BATCH_DIR / arm
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"\\n========== v3.2 / {arm} / amplitude={AMP_WEIGHT} / consistency={CONS_WEIGHT} ==========", flush=True)
''' + train[end:]
    train = replace_once(train, '"N_FOLDS", "SEED", "TEACHER_EPOCHS"', '"N_FOLDS", "SPLIT_SEED", "STUDENT_SEED", "REFERENCE_SEED", "TEACHER_EPOCHS"')
    train = replace_once(train, '"W_RECON", "KD_FEAT_WEIGHT", "KD_DENSE_WEIGHT", "KD_TRIAL_WEIGHT", "EARLY_STOP_PATIENCE")}', '''"W_RECON", "KD_FEAT_WEIGHT", "KD_DENSE_WEIGHT", "KD_TRIAL_WEIGHT", "EARLY_STOP_PATIENCE",
        "AMP_WEIGHT", "CONS_WEIGHT", "AMP_TARGET_WEIGHT", "CONS_TARGET_WEIGHT",
        "PHYS_WARMUP_EPOCHS", "PHYS_RAMP_EPOCHS")}''')
    train = replace_once(train, 'primary_metric="BA/wrist_path_m/subject_macro_MAE",', 'primary_metric="ALL_TASKS/curve_integrated_wrist_path/subject_macro_MAE",')
    train = replace_once(train, 'secondary_metrics=["HM/HH wrist_path MAE", "peak TD and ratio MAE", "phase F1", "dense curve MAE/r"],', '''secondary_metrics=["curve-derived peak TD MAE", "head-versus-curve gaps", "BA/HM/HH physical MAE"],
        safeguards=["BA scalar wrist-path MAE", "all scalar targets including ratio", "phase F1"],
        prespecified_subgroups=["HM affected"],''')
    train = replace_once(train, 'SHARED_CONFIG = {k: v for k, v in RUN_CONFIG.items() if k != "KD_TRIAL_WEIGHT"}', 'SHARED_CONFIG = {k: v for k, v in RUN_CONFIG.items() if k not in ("AMP_WEIGHT", "CONS_WEIGHT")}')
    train = replace_once(train, '    SHARED_CONFIG =', '''    A_REUSE_STATUS = audit_baseline_reuse_status(REFERENCE_INFO, RUN_CONFIG, ENVIRONMENT, REUSE_BASELINE_A)
    print("A 组复用状态:", A_REUSE_STATUS, flush=True)
    SHARED_CONFIG =''')
    train = replace_once(train, 'evaluation=EVALUATION_PROTOCOL, allowed_change=["KD_TRIAL_WEIGHT: 0.15 -> 0"])', '''evaluation=EVALUATION_PROTOCOL, reference=REFERENCE_INFO,
                              allowed_change=["AMP_WEIGHT: A=0, B=C=0.1", "CONS_WEIGHT: A=B=0, C=0.05"])''')
    train = replace_once(train, 'if EXPERIMENT_ARM == "no_trial_kd":', 'if EXPERIMENT_ARM != "baseline":')
    train = replace_once(train, '                              shared_baseline_checkpoints=SHARED_BASELINE_CHECKPOINTS)', '''                              shared_baseline_checkpoints=SHARED_BASELINE_CHECKPOINTS,
                              reference_source=REFERENCE_INFO, baseline_reuse=A_REUSE_STATUS)''')
    train = replace_once(train, "        f_seed = SEED + 101 * fold", "        f_seed = REFERENCE_SEED + 101 * fold\n        student_seed = STUDENT_SEED + 101 * fold")
    train = replace_once(train, "make_models(f_seed)\n", "make_models(f_seed, student_seed)\n")
    start = train.index('            if EXPERIMENT_ARM == "baseline":')
    end = train.index("            else:\n", start)
    original = train[start:end]
    # Reference models keep the original objective. Only the KD call uses new losses.
    original_body = original.split("\n", 1)[1]
    branch = '''            if EXPERIMENT_ARM == "baseline":
                if REFERENCE_INFO["mode"] == "reuse_v3_1":
                    common = audit_load_v31_reference(REFERENCE_INFO, fold_spec, scalers)
                    teacher.load_state_dict(common["teacher"])
                    student_direct.load_state_dict(common["student_direct"])
                    teacher.audit_training = common["training"]["Teacher"]
                    student_direct.audit_training = common["training"]["Student_Direct"]
                    teacher.eval(); student_direct.eval()
                    del common
                else:
''' + "\n".join("    " + line if line else line for line in original_body.rstrip().splitlines()) + "\n"
    train = train[:start] + branch + train[end:]
    train = replace_once(train, 'STUDENT_EPOCHS, f_seed + 2, teacher=teacher,', 'STUDENT_EPOCHS, student_seed + 2, teacher=teacher,')
    anchor = '        if not resumed:\n'
    imported = '''        if not resumed and EXPERIMENT_ARM == "baseline" and A_REUSE_STATUS["reuse"]:
            common = audit_load_v31_reference(REFERENCE_INFO, fold_spec, scalers)
            for key, model in (("teacher", teacher), ("student_direct", student_direct),
                               ("student_kd", student_kd), ("projector", projector)):
                model.load_state_dict(common[key])
                model.eval()
            training = common["training"]
            audit_save_checkpoint(ckpt_path, dict(schema=AUDIT_SCHEMA, identity=checkpoint_identity,
                teacher=teacher.state_dict(), student_direct=student_direct.state_dict(),
                student_kd=student_kd.state_dict(), projector=projector.state_dict(),
                scalers=scalers, training=training))
            del common
            resumed = True
            print(f"  >>> 导入已完成的 A 第 {fold} 折；无神经网络训练，仅重导出结果", flush=True)

        if not resumed:
'''
    train = replace_once(train, anchor, imported)
    train = replace_once(train, '    # 仅在所有折、表格和图均导出后标记完成', '''    physical_summary = audit_physical_summary(OUT_DIR)
    print("物理读出（ALL_TASKS / all / Student_KD）:",
          [r for r in physical_summary if r["task"] == "ALL_TASKS" and r["group"] == "all" and r["model"] == "Student_KD"], flush=True)
    # 仅在所有折、表格和图均导出后标记完成''')
    train = train.replace("v3.1 Auditable Joint-Semantic Distillation", "v3.2 Curve-Amplitude and Physical Consistency")
    point = train.index("def run_paired_experiment():")
    train = train[:point] + '''def run_three_group_experiment():
    global ARM_SETTINGS, REFERENCE_INFO
    ARM_SETTINGS = audit_arm_settings(AMP_TARGET_WEIGHT, CONS_TARGET_WEIGHT)
    source = audit_executed_sources(globals().get("_ih", globals().get("In")))
    expected_reference = dict(SELECTED_TASKS=SELECTED_TASKS, TEACHER_EMG_MODE=TEACHER_EMG_MODE,
        USE_EMG_IN_STUDENT=USE_EMG_IN_STUDENT, USE_PHYS_SKIP=USE_PHYS_SKIP,
        N_FOLDS=N_FOLDS, SEED=REFERENCE_SEED)
    REFERENCE_INFO = audit_resolve_reference(REFERENCE_MODE, REFERENCE_DIR, RAW_DATA_HASH, CACHE_HASH,
        FOLD_PLAN, expected_reference, source["cells"]["Cell 3"], source["cells"]["Cell 2"], V31_TRAINING_SOURCE_SHA256)
    print("固定参考模型来源:", REFERENCE_INFO["mode"], flush=True)
    audit_freeze(BATCH_DIR / "batch_manifest.json", dict(
        experiment_id=EXPERIMENT_ID, run_id=RUN_ID, arms=EXPERIMENT_ARMS,
        arm_settings=ARM_SETTINGS, tasks=SELECTED_TASKS, reference=REFERENCE_INFO, reuse_baseline_a=REUSE_BASELINE_A,
        split_seed=SPLIT_SEED, student_seed=STUDENT_SEED, reference_seed=REFERENCE_SEED,
        comparison_id=COMPARISON_ID, raw_data_sha256=RAW_DATA_HASH,
        executed_logic_sha256=audit_code_hash(globals(), LOGIC_NAMES)))
    (BATCH_DIR / "THREE_GROUPS_COMPLETED.json").unlink(missing_ok=True)
    groups = audit_run_groups(EXPERIMENT_ARMS, run_experiment, release_arm_memory)
    primary = audit_compare_groups(BATCH_DIR)
    print("三组完成；B-A / C-B 的物理量误差差值（m，负值为改善）:", primary, flush=True)
    print("比较表目录:", BATCH_DIR / "comparison", flush=True)
    return groups, primary
'''
    names = []
    for code in (sources[3], sources[4], train, io_source, physics_source):
        names.extend(n.name for n in ast.parse(code).body if isinstance(n, (ast.FunctionDef, ast.ClassDef)))
    idx = train.index("def run_experiment(arm):")
    train = train[:idx] + f"LOGIC_NAMES = {sorted(set(names))!r}\n\n" + train[idx:]
    intro = '''# V3.2：曲线幅值与软物理一致性（A/B/C 顺序运行）

运行全部单元：A baseline → B amplitude → C amplitude_consistency。网络、输入、校准和原损失保留；仅在 KD 学生中加入新损失。原始 V3.1 文件保持不变。

- A：新增权重 0/0；B：幅值 0.1、一致性 0；C：幅值 0.1、一致性 0.05。前 5 轮不加新项，第 6–10 轮线性增加。
- 幅值监督：曲线积分路径、曲线峰值 TD 对真实物理量；软一致性：曲线读出对停止梯度的标量头参考。代偿比保留原监督。
- 默认校验并导入完整 v3.1 基准：匹配时 A 不重训，只额外训练 B/C。缺少上轮目录时先补文件；更换学生种子/配方/环境时 A 建立对应新 KD 基准。B/C 精确复用 A 的同折教师/直接学生。
- 三组 KD 初始权重和学生训练种子相同，早停仍只看原内部验证联合损失。SPLIT_SEED / STUDENT_SEED / REFERENCE_SEED 分开记录。
- 主要指标是从预测曲线积分得到的腕路径 MAE；同时检查原三个标量误差与阶段 F1。仅两路预测接近不算成功。
- 包含全部导出、数据/代码/划分/权重身份校验与完成折恢复。三组依序运行，异常时停止；组间释放模型。
- 本地从 Code/v3_2 启动；Colab 只需上传本 notebook，确认 /MyDrive/dataset。默认不自动断开。详见 README.md。
- 本轮仅完成代码准备与合成检查，没有在本机启动训练。
'''
    cells = []
    for kind, code in (
        ("markdown", intro), ("code", header), ("code", io_source), ("code", physics_source),
        ("code", sources[3]), ("code", sources[4]), ("code", train),
        ("code", '# === Cell 5：顺序运行三组并生成比较表 ===\nGROUP_RESULTS, PRIMARY_COMPARISON = run_three_group_experiment()\n'),
        ("code", sources[7])):
        cell = dict(cell_type=kind, metadata={}, source=code.splitlines(keepends=True))
        if kind == "code":
            ast.parse(code)
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)
    notebook["cells"] = cells
    destination = HERE / "Colab_Multitask_Distill_v3_2.ipynb"
    destination.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n")
    print("Built", destination, destination.stat().st_size, "bytes; no cells executed")


if __name__ == "__main__":
    build()
