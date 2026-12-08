# V3.3：复用 B，一次低权重训练、两种 checkpoint

2026-12-07。代码与验证准备版，**没有在本机启动研究训练**。原 v3.2 notebook、支持模块和已上传结果保持不变。

2026-12-08：队友已完成运行，已独立核验。低权重 B_low 的积分路径误差为 21.88 cm，高于 B_ref 的 19.19 cm；B_guarded 五折全部回退 B_ref。详见 [V3.3 结果分析](../../model_results/v3_3_BA_HM_HH_emg6_split3201_student3201_r01/results/V3_3_ANALYSIS.md)。运行 `PYTHONDONTWRITEBYTECODE=1 python3 analyze_results.py` 可复算原始表和选择日志，不启动训练；下文保留运行说明。

## 三个版本的含义

| 输出目录 | 幅值权重 | 模型选择 | 新的神经网络训练 |
|---|---:|---|---|
| `B_ref` | 0.10 | 已完成 v3.2 B 的原 checkpoint | 无，严格校验后导入 |
| `B_low` | 0.05 | 原内部验证联合损失最小 | 每折一次 |
| `B_guarded` | 0.05 候选；回退为 0.10 | 标量／阶段保护下，曲线路径误差最小 | 无，与 B_low 同一训练轨迹 |

B_low 从与旧 B 相同的初始化策略和种子开始，以隔离损失权重变化；它不是从已训练 B 继续微调。B_guarded 的候选来自该次 B_low 训练及原 B_ref。网络、输入、数据、划分、校准、固定教师与直接学生、标量蒸馏 0.15 保持。

本轮主要比较 **B_low−B_ref** 和 **B_guarded−B_low**。曲线积分腕路径 MAE 为主要指标；曲线峰值 TD、原三个标量误差、BA、阶段 F1、HM 患侧一并报告，L_CA 和组别仍为探索读出。

## 在 Colab 运行

只上传 **`Colab_Multitask_Distill_v3_3.ipynb`**，选择与上轮 B 相同的环境，依次执行全部单元。支持模块已内嵌，不需要额外上传 Python 文件。

默认数据与参考目录：

```text
/content/drive/MyDrive/dataset/                     原始 20 份 MAT
/content/drive/MyDrive/BA_runs/
├── v3_2_BA_HM_HH_emg6_split3201_student3201_r01/
│   └── amplitude/                                已完成的 B
└── v3_3_BA_HM_HH_emg6_split3201_student3201_r01/
    ├── batch_manifest.json
    ├── comparison_protocol.json
    ├── B_ref/
    ├── B_low/
    ├── B_guarded/
    ├── training_bundles/fold_01.pt ... fold_05.pt
    ├── training_bundle_manifest.json
    ├── selection_overview.json
    ├── comparison/
    └── THREE_VARIANTS_COMPLETED.json
```

第一格确认：

```python
EXPERIMENT_ID = "v3_3"
RUN_ID = "r01"
EXPERIMENT_VARIANTS = ["B_ref", "B_low", "B_guarded"]
LOW_AMP_WEIGHT = 0.05
SPLIT_SEED = 3201
STUDENT_SEED = 3201
REFERENCE_SEED = 3201
```

本次参考 B 来自 `44040f35dc95774e4ca37226d5f39693758c55a8` 中已核验的结果，使用 **NVIDIA L4、Python 3.13.16、PyTorch 2.14.1+cu130**。配置与软件／GPU 环境不匹配时明确停止，不自动重训 B_ref。更换学生种子时，需要相应种子已完成的 B 作为参考；仅修改随机种子并继续拿旧 B 比较会被拦截。

参考目录至少需要 `experiment_manifest.json`、`COMPLETED.json`、`artifact_manifest.json`、`executed_sources.json`、`fold_splits.json` 与五份 `fold_XX.pt`。保留上轮完整 `amplitude/` 目录最方便。缺少目录时修正 `REFERENCE_DIR` 或将这些产物上传到该路径。

本地从 `Code/v3_3` 启动 notebook。默认数据为 `../../emg_dataset`，参考为 `../../model_results/v3_2_BA_HM_HH_emg6_split3201_student3201_r01/amplitude`。默认不自动断开 Colab。模型推理、原评价流程中的线性读出重拟合与导出仍会执行，但 B_ref 不做神经网络训练。

## 保护式选择规则

每折先加载固定 B_ref，仅在该折 **2 位内部验证受试者**上推理一次，记录参照：

1. 峰值 TD、腕路径、代偿比三个标量 MAE。
2. 阶段 Macro-F1。
3. 从预测曲线积分得到的腕路径 MAE。

所有新选择指标均先平均同一个人的试次，再平均受试者；合并 BA/HM/HH 和现有侧别。它不是逐帧汇总，也不是对每个任务分别设置硬约束。任务分层与 BA 保护仍在最终表中报告。

B_low 每个 epoch 计算同一批内部验证记录的指标。候选仅在三个标量 MAE **全部不高于 B_ref**、阶段 F1 **不低于 B_ref** 时合格；再与当前最佳曲线路径 MAE 比较。B_ref 本身纳入候选，因此没有更好的合格 checkpoint 就回退 B_ref；平局保留已有选择。

仅设置 `1e-12` 的数值相等容差，没有额外的临床非劣效界值。该规则只约束内部验证集，**不保证外测试集不会退化**。外测数据不参与阈值、轮次或权重选择；物理误差、三个标量误差和 F1 均完整导出。

## 一次训练怎样得到两种模型

B_low 使用原 v3.2 训练循环，只把幅值权重降为 0.05。前 5 轮不加幅值项，第 6～10 轮线性增加；不加入软一致性项。原优化器、随机初始化、学习率、掩码、最大 65 轮、patience 15 和至少 15 轮的早停条件保留。

同一条轨迹同时保留：

- `B_low`：原联合验证损失选择的学生及同轮投影器。
- `B_guarded`：保护式物理选择的学生及同轮投影器；若回退，使用原 B_ref 的学生、投影器与原训练记录。

保护式选择不参与早停，不延长训练，也不额外执行一次反向传播。每折训练结束后，原子保存一个 `training_bundles/fold_XX.pt`，其中包含两个快照、各自训练来源／选中 epoch、共同训练历史、参照指标、候选记录、fold／数据／配置身份和 scaler。

因此正常首次运行只新增 **5 次学生训练**。B_guarded 允许是逐折 B_ref／B_low 的混合选择，必须查看回退折数；若五折全部回退，则它就是保底方案，不能描述成新模型获得了收益。

## 中断与恢复

从头顺序运行全部单元即可恢复，保留全部 ID 和参数。已经完成的 `training_bundles` 校验后加载，B_low 与 B_guarded 都不会再次训练。

只支持完成折恢复；折内中断时该折重训。历史 CSV 不等同于 optimizer／随机状态恢复。B_guarded 的代码路径没有训练工厂，缺少完整共享 bundle 时停止，不能自行补训。

以下任一变化都会阻止复用：参考权重／完成记录、配置、源代码、原始数据、缓存、fold、环境、scaler 或所指向的共享 bundle。每个组的导出 checkpoint 还检查其权重是否与 canonical bundle 的对应快照一致。独立重复使用新 `RUN_ID`。

## 导出文件

每组保留之前的 `v3_*.csv`、逐帧 NPZ、物理读出、逐人 L_CA、完整配置、划分、scaler、校准参数、网络与线性读出权重。文件前缀保留以兼容已有分析，版本由目录与 manifest 标识。

新增／重点记录：

| 文件 | 用途 |
|---|---|
| `training_bundles/fold_XX.pt` | 一条低权重训练轨迹的两个完整选择与回退来源 |
| 各组 `selection/fold_XX.json` | 验证参照、选中来源、选中 epoch、是否回退 |
| 各组 `selection/fold_XX_candidates.csv` | 每轮三个标量是否通过、F1 是否通过、物理分数与接受状态 |
| `training_activity.csv` | 当前执行是否新增学生 fit、来源 bundle 哈希 |
| `best_epochs.csv` | 选中 epoch 与来源，避免把回退参考误记为新增训练 |
| `selection_overview.json` | 总折数、共享训练 bundle 数、回退折数；guarded 新增训练恒为 0 |
| `training_bundle_manifest.json` | 五个 canonical bundle 的 SHA-256 |

B_ref 的历史来自上轮；B_low 是本轮原监控选中的历史；B_guarded 根据来源使用相应历史，并标记 `is_selected_for_variant`。相同历史在两组出现不表示训练了两次。

`comparison/` 包含 `physical_comparison.csv`、`subject_physical_deltas.csv`、`scalar_safeguards.csv`、`curve_phase_comparison.csv`、`exploratory_readout_comparison.csv` 和 `primary_result.json`。差值按 **B_low−B_ref**、**B_guarded−B_low**；误差差值为负表示改善。最终完成标记同时链接组内文件和训练 bundle 清单。

## 源码与验证

- `selection.py`：受试者宏平均验证指标和保护式选择器。
- `physical_losses.py`：沿用 v3.2 的物理损失、有效帧处理和幅值 warmup。
- `experiment_io.py`：参考复用、原子保存、共享双快照恢复与比较。
- `workflow.py`：仅 B_low 可调用一次训练工厂；其他路径只加载与导出。
- `build_notebook.py`：从固定 SHA-256 的 v3.2 与当前支持源码生成 standalone notebook，不执行单元；这是必要复现源文件，需保留。
- `test_v3_3.py`：合成选择、逐人指标、完整导入、一次 fit 回调／两次恢复、失败拦截、原子保存、实际网络前向与比较表测试；无 optimizer step。

修改支持文件后：

```bash
PYTHONDONTWRITEBYTECODE=1 python3 build_notebook.py
PYTHONDONTWRITEBYTECODE=1 python3 -m pytest -q -p no:cacheprovider test_v3_3.py
```

依赖沿用 PyTorch、NumPy、SciPy、pandas、scikit-learn、matplotlib 和 joblib，测试另需 pytest。完整 Colab 训练、GPU 中断恢复及性能收益留待队友运行验证，当前检查不产生新性能结论。

2026-12-07 验证：**29 项检查通过**。另用真实 v3.2 B 核对全部原配置键、438 个试次、五折、参考源码及 checkpoint 哈希，并成功读取第 1 折完整权重与 scaler。真实产物检查使用其记录的训练环境核验元数据；没有运行 GPU 训练，实际启动时仍会严格检查当前环境。所有合成检查均无 optimizer step。
