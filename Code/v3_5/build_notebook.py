"""Build a self-contained v3.5 Colab notebook (`Colab_Multitask_Distill_v3_5.ipynb`). Does not execute any cells."""
import ast
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE_SHA256 = "1205d6f185054c792dee85e56b9b4aea1e803b3b775ef532d2c8a9ecaa7ad780"


def one(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Expected exactly one anchor: {old[:90]}")
    return source.replace(old, new, 1)


def build():
    base = HERE.parent / "v3_2/Colab_Multitask_Distill_v3_2.ipynb"
    if hashlib.sha256(base.read_bytes()).hexdigest() != BASE_SHA256:
        raise ValueError("Frozen v3.2 source changed")
    notebook = json.loads(base.read_text(encoding="utf-8"))
    sources = ["".join(c["source"]) for c in notebook["cells"]]
    oldtrain = next(s for s in sources if s.startswith("# === Cell 4："))
    preprocess = next(s for s in sources if s.startswith("# === Cell 2："))
    model = next(s for s in sources if s.startswith("# === Cell 3："))

    io_source = (HERE / "experiment_io.py").read_text(encoding="utf-8")
    physics = (HERE / "physical_losses.py").read_text(encoding="utf-8")
    fk_prior_src = (HERE / "fk_prior.py").read_text(encoding="utf-8")
    sparc_eval_src = (HERE / "sparc_eval.py").read_text(encoding="utf-8")
    diagnostics = (HERE / "diagnostics.py").read_text(encoding="utf-8")
    workflow = (HERE / "workflow.py").read_text(encoding="utf-8")

    header = sources[1][: sources[1].index("# v3.2：")] + '''# v3.5：复用原 B；仅新训基于 common9 物理先验残差头与选择性蒸馏的 FK_prior 学生。
EXPERIMENT_ID = "v3_5"
RUN_ID = "r01"
EXPERIMENT_VARIANTS = ["B_ref", "FK_prior"]
STRICT_ENV_MATCH = False  # 仍严格校验数据、划分、源码和 B 权重 SHA-256，但允许 Colab 小版本更新并记录环境
AMP_WEIGHT = 0.10
CONS_WEIGHT = 0.0
PHYS_WARMUP_EPOCHS = 5
PHYS_RAMP_EPOCHS = 5
REFERENCE_DIR = (OUT_ROOT / "v3_2_BA_HM_HH_emg6_split3201_student3201_r01" / "amplitude" if IN_COLAB
    else Path("../../model_results/v3_2_BA_HM_HH_emg6_split3201_student3201_r01/amplitude"))
if SELECTED_TASKS != ["BA", "HM", "HH"] or TEACHER_EMG_MODE != "emg6" or not USE_EMG_IN_STUDENT or not USE_PHYS_SKIP:
    raise ValueError("v3.5 fixes BA/HM/HH, teacher EMG6 and student EMG6 + physical skip")
if KD_TRIAL_WEIGHT != 0.15:
    raise ValueError("v3.5 predeclares trial KD 0.15")
if not re.fullmatch(r"[A-Za-z0-9_-]+", RUN_ID):
    raise ValueError("Invalid RUN_ID")
BATCH_DIR = OUT_ROOT / f"v3_5_BA_HM_HH_{TEACHER_EMG_MODE}_split{SPLIT_SEED}_student{STUDENT_SEED}_{RUN_ID}"
BATCH_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR = BATCH_DIR / "B_ref"
print("v3.5 reference B:", REFERENCE_DIR, flush=True)
print("v3.5 output:", BATCH_DIR, flush=True)
'''
    header += f'V32_TRAINING_SOURCE_SHA256 = "{hashlib.sha256(oldtrain.rstrip().encode()).hexdigest()}"\n'

    # Keep Cell 4 header + predict_model / run_infold_ridge_baseline / eval_dense_trial / make_fold_plan / make_models
    cell4_header = "# === Cell 4：v3.5 物理先验残差训练与评估（B_ref 复用 + FK_prior 新训） ===\n"
    helper = cell4_header + oldtrain[oldtrain.index("@torch.no_grad()\ndef predict_model") : oldtrain.index("t_emg_key =")]
    helper = one(
        helper,
        '    batch = build_batch(indices, scalers)\n    out = model(batch, motion_key, emg_key, masks=None)',
        '    batch = build_batch(indices, scalers)\n'
        '    if motion_key == "common13":\n'
        '        batch = augment_batch_with_fk(batch, indices, LENGTHS, FK_PRIORS, scalers, DEVICE)\n'
        '    out = model(batch, motion_key, emg_key, masks=None)',
    )

    begin = oldtrain.index("        # 3) 测试集推理")
    end = oldtrain.index("\ndef release_arm_memory():", begin)
    tail = oldtrain[begin:end].rstrip().replace("EXPERIMENT_ARM", "variant")
    tail = tail.replace("v3.2 Curve-Amplitude and Physical Consistency", "v3.5 Physics-Prior Residual Student")
    tail = one(
        tail,
        'predict_model(student_kd, te_idx, scalers, "common9", s_emg_key, export_fold=fold, export_model="Student_KD")',
        'predict_model(student_kd, te_idx, scalers, s_kd_motion_key, s_emg_key, export_fold=fold, export_model="Student_KD")',
    )
    tail = one(
        tail,
        'predict_model(student_kd, tr_all_idx, scalers, "common9", s_emg_key)',
        'predict_model(student_kd, tr_all_idx, scalers, s_kd_motion_key, s_emg_key)',
    )
    workflow = one(workflow, "        # __V35_EXPORT_TAIL__", tail)
    release = oldtrain[oldtrain.index("def release_arm_memory():") : oldtrain.index("def run_three_group_experiment():")]
    setup = '''t_emg_key = "emg6"
t_emg_ch = 6
t_use_emg = True
s_emg_key = "emg6"
phys_dim = PHYS_X.shape[1]
FOLD_PLAN = make_fold_plan()
'''
    train = helper + setup + release + workflow
    names = []
    for code in (preprocess, model, io_source, physics, fk_prior_src, sparc_eval_src, diagnostics, train):
        names += [node.name for node in ast.parse(code).body if isinstance(node, (ast.FunctionDef, ast.ClassDef))]
    train += f"\nLOGIC_NAMES = {sorted(set(names))!r}\n"

    intro = '''# V3.5：物理先验残差学生（FK_prior）与原 B 对照

- **B_ref**：严格复用已完成 `v3.2 amplitude (B)` 五折权重与特征，不重新训练。
- **FK_prior（仅新增 5 折学生训练，Colab GPU 约 3–5 分钟）**：
  1. 严格仅从学生既有 `common9`（上臂/前臂单位向量 + 躯干倾角）确定性推导前向运动学速度先验、归一化位移先验与 90% 阶段先验（固定教科书臂长比 0.785，零数据泄漏）。
  2. 腕速输出改为尺度+残差形式 `ReLU(s_trial * v_FK + delta_v)`（`s_trial` 为试次级尺度因子，保真 SPARC；`delta_v` 加 L2 约束仅补躯干平动），消除原 `Softplus+SmoothL1` 造成的低速正基底与高频抹平。
  3. 阶段头叠加位移先验残差；试次标量头接入分析路径积分 `fk_path_z`，同时保护并改善三个标量。
  4. 选择性蒸馏：保留教师特征、TD 曲线与试次标量蒸馏，**关闭**对教师模糊腕速与滞后阶段 logits 的蒸馏。
- 运行完成后自动导出全部物理、标量、分段对比表，以及 **BA 患侧前伸（100 对 & 61 稳定对）与 HM Apex SPARC 排序一致率总表**。
'''

    cells = []
    for kind, source in (
        ("markdown", intro),
        ("code", header),
        ("code", io_source),
        ("code", physics),
        ("code", fk_prior_src),
        ("code", sparc_eval_src),
        ("code", diagnostics),
        ("code", preprocess),
        ("code", model),
        ("code", train),
        ("code", "# === Cell 5：复用 B_ref，顺序训练 FK_prior 并自动汇总全部指标 ===\nVARIANT_RESULTS, PRIMARY_COMPARISON = run_v35_experiment()\n"),
        ("code", sources[-1]),
    ):
        cell = dict(cell_type=kind, metadata={}, source=source.splitlines(keepends=True))
        if kind == "code":
            ast.parse(source)
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)

    notebook["cells"] = cells
    destination = HERE / "Colab_Multitask_Distill_v3_5.ipynb"
    destination.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("Built", destination, destination.stat().st_size, "bytes; all cells AST-verified")


if __name__ == "__main__":
    build()
