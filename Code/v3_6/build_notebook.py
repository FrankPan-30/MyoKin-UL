"""Build a self-contained v3.6 Colab notebook (`Colab_Multitask_Distill_v3_6.ipynb`). Does not execute any cells."""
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
    fk_prior_src = (HERE / "fk_prior_v36.py").read_text(encoding="utf-8")
    sparc_eval_src = (HERE / "sparc_eval.py").read_text(encoding="utf-8")
    diagnostics = (HERE / "diagnostics.py").read_text(encoding="utf-8")
    workflow = (HERE / "workflow.py").read_text(encoding="utf-8")

    header = sources[1][: sources[1].index("# v3.2：")] + '''# v3.6：以已核验的 v3.5 (FK_prior) 为新基线（V35_ref 严格复用，不重训），针对性修复四项短板后新训 FK_v36。
EXPERIMENT_ID = "v3_6"
RUN_ID = "r01"
EXPERIMENT_VARIANTS = ["V35_ref", "FK_v36"]
STRICT_ENV_MATCH = False  # 仍严格校验原始 MAT 数据、划分、源码和 V35_ref 五折权重 SHA-256，允许 Colab 小版本更新并记录环境
AMP_WEIGHT = 0.10
CONS_WEIGHT = 0.0
V36_CONS_WEIGHT = 0.05
PHYS_WARMUP_EPOCHS = 5
PHYS_RAMP_EPOCHS = 5
MIN_BEST_EPOCH = PHYS_WARMUP_EPOCHS + PHYS_RAMP_EPOCHS   # = 10，修复 Fold 4 在幅值 warmup 结束前（ep 5）过早截停
MIN_TRAIN_EPOCHS = 25                                     # 保证幅值/一致性 ramp 满额后至少再训练 15 轮
REFERENCE_DIR = (OUT_ROOT / "v3_5_BA_HM_HH_emg6_split3201_student3201_r01" / "FK_prior" if IN_COLAB
    else Path("../../model_results/v3_5_BA_HM_HH_emg6_split3201_student3201_r01/FK_prior"))
if SELECTED_TASKS != ["BA", "HM", "HH"] or TEACHER_EMG_MODE != "emg6" or not USE_EMG_IN_STUDENT or not USE_PHYS_SKIP:
    raise ValueError("v3.6 fixes BA/HM/HH, teacher EMG6 and student EMG6 + physical skip")
if KD_TRIAL_WEIGHT != 0.15:
    raise ValueError("v3.6 predeclares trial KD 0.15")
if not re.fullmatch(r"[A-Za-z0-9_-]+", RUN_ID):
    raise ValueError("Invalid RUN_ID")
BATCH_DIR = OUT_ROOT / f"v3_6_BA_HM_HH_{TEACHER_EMG_MODE}_split{SPLIT_SEED}_student{STUDENT_SEED}_{RUN_ID}"
BATCH_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR = BATCH_DIR / "V35_ref"
print("v3.6 new baseline V35_ref:", REFERENCE_DIR, flush=True)
print("v3.6 output:", BATCH_DIR, flush=True)
'''

    cell4_header = "# === Cell 4：v3.6 针对性改进训练与评估（V35_ref 新基线复用 + FK_v36 新训） ===\n"
    helper = cell4_header + oldtrain[oldtrain.index("@torch.no_grad()\ndef predict_model") : oldtrain.index("t_emg_key =")]
    helper = one(
        helper,
        '    batch = build_batch(indices, scalers)\n    out = model(batch, motion_key, emg_key, masks=None)',
        '    batch = build_batch(indices, scalers)\n'
        '    if motion_key == "common13":\n'
        '        batch = augment_batch_v35(batch, indices, LENGTHS, FK_PRIORS_V35, scalers, DEVICE)\n'
        '    elif motion_key == "common15":\n'
        '        batch = augment_batch_v36(batch, indices, LENGTHS, FK_PRIORS_V36, scalers, DEVICE)\n'
        '    out = model(batch, motion_key, emg_key, masks=None)',
    )

    begin = oldtrain.index("        # 3) 测试集推理")
    end = oldtrain.index("\ndef release_arm_memory():", begin)
    tail = oldtrain[begin:end].rstrip().replace("EXPERIMENT_ARM", "variant")
    tail = tail.replace("v3.2 Curve-Amplitude and Physical Consistency", "v3.6 Boundary-Gated & Curve-Coupled Student")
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
    workflow = one(workflow, "        # __V36_EXPORT_TAIL__", tail)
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

    intro = '''# V3.6：以 V3.5 (`FK_prior`) 为新基线的针对性改进（`V35_ref` vs `FK_v36`）

- **V35_ref（新基线，零重训）**：严格校验并复用已完成 `v3.5 FK_prior` 的五折权重与特征，不重新训练。
- **FK_v36（仅新增 5 折学生训练，Colab GPU 约 3–5 分钟，输入仍是原 `common9 + emg6`）**，精准修复 `v3.5` 暴露的四项问题：
  1. **边界门控 + 零初始化 + L2 约束阶段残差头**：用 `sigmoid((exc_norm - 0.75) / 0.05)` 把神经网络阶段修正限制在 90% 峰值过渡带附近，消除 `v3.5` 在前伸中段误翻导致的 `ST08` 800 ms 早截断与 `BA/HH` 边界恶化（50→72/89 ms）。
  2. **幅值/一致性满额后的后置选模与早停**：选模仅在 `ep >= 10`（warmup + ramp 完成后）生效、验证损失纳入 `0.10*amp + 0.05*cons`，且最少训练 25 轮，彻底消除 `v3.5` Fold 4 在第 5 轮误截停。
  3. **物理耦合试次标量头 + 温和一致性 (`CONS_WEIGHT=0.05`)**：补充 `common9` 最大腕位移先验 `fk_exc_max_z` 及学生自身前向曲线推算的 `[c_td_peak, c_path, c_td_peak/(s_trial*fk_exc_max + c_td_peak)]`（与真实代偿比相关 $r=0.989$），针对性压低 `BA 患侧`代偿比与标量路径误差，并缩小曲线/标量头差距。
  4. **低速保护加权残差 L2 + 带符号躯干角速度 (`dp_dt, dr_dt`)**：近零速帧加 3 倍惩罚保住 SPARC 与 HM Apex 零基底，运动中段适当放宽残差以补偿躯干前倾平动。
- 运行完成后自动导出并打印 **`V35_ref vs FK_v36`** 完整指标表（曲线路径、曲线/标量差距、全任务及 BA 患侧三标量、阶段 F1、以及全部 9 个任务×阶段患侧 SPARC 一致率与终点误差）。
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
        ("code", "# === Cell 5：复用新基线 V35_ref，顺序训练 FK_v36 并自动汇总全部指标 ===\nVARIANT_RESULTS, PRIMARY_COMPARISON = run_v36_experiment()\n"),
        ("code", sources[-1]),
    ):
        cell = dict(cell_type=kind, metadata={}, source=source.splitlines(keepends=True))
        if kind == "code":
            ast.parse(source)
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)

    notebook["cells"] = cells
    destination = HERE / "Colab_Multitask_Distill_v3_6.ipynb"
    destination.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("Built", destination, destination.stat().st_size, "bytes; all cells AST-verified")


if __name__ == "__main__":
    build()
