# V3.4：轻微肌电增益扰动的单因素对照

2026-12-09：队友已完成 v3.4，已核验。增益组积分路径 MAE 19.19→22.54 cm，三个标量全任务均值也上升，继续保留原 B。见 [V3.4 结果分析](../../model_results/v3_4_BA_HM_HH_emg6_split3201_student3201_r01/results/V3_4_ANALYSIS.md)；`PYTHONDONTWRITEBYTECODE=1 python3 analyze_results.py` 可复算，不启动训练。下文保留原运行说明。

2026-12-08 修正：取消 GPU 型号硬门槛，无需因换卡重训 B。

2026-12-08。**代码已实现并通过本地验证，尚未启动 v3.4 研究训练。** 目标是检查校准后肌电幅值的小幅变化，能否改善原 B 的干净留出表现，同时监控三个标量误差。承接 [数据增强计划](../DATA_AUGMENTATION_PLAN.md) 的 AUG-00／01／02。

## 两组与固定条件

| 顺序／输出目录 | 处理 | 新增神经网络训练 |
|---|---|---|
| `B_ref` | 严格校验并复用原 v3.2 `amplitude`（B）完整 checkpoint | 无 |
| `EMG_gain` | 从与原 B 相同的学生初值重新训练，主学生输入增加轻微增益扰动 | 每折一次，共五折 |

教师、无蒸馏直接学生及其历史来自同一个原 B；增强组的学生与投影器从原初始化策略和配对种子开始。它不加载 B 的学生权重进行微调。B_ref 仍执行推理、原有线性读出与导出，便于在同一份协议下比较。

保持 BA／HM／HH 的 438 个试次、20 位独立个体和同一五折。每折神经网络 fit 为 7 位患者＋7 位健康者，内部验证 2 人，外测 4 人。网络、输入通道、校准、采样、最大 65 epoch、batch 16、AdamW、学习率、掩码和早停预算沿用原 B。幅值权重 **0.10**、一致性 **0**、标量蒸馏 **0.15**；幅值项前 5 轮关闭、第 6～10 轮线性增加。

沿用原联合验证损失选择最佳 epoch，patience 15、至少 15 轮；新增宏平均指标仅记录。v3.3 的低权重及 guarded 选择器均未加入本轮。增强替换原 minibatch 的学生视图，不重复样本增加更新步数。实际停止轮数可随验证表现不同。

## 增强具体怎样做

在既有 P95 归一化之后，每个 fit 试次以 **0.5** 的概率应用增强；应用时按 BB、TB、AD、MD、FCR、ECR 六个通道分别抽取 `Uniform(0.90, 1.10)`，同一通道在整个试次内保持同一增益。保持原非负约束和 `clip=2.5`，只修改有效帧，padding 不变。

| 分支／字段 | 本轮处理 |
|---|---|
| 主学生监督、蒸馏前向 | 接收增强的 EMG6 和同步重算的肌电统计 |
| 冻结教师及其物理旁路 | 同一试次的干净输入 |
| 原掩码重构分支及重构目标 | 干净输入／干净目标，保持原配方 |
| common9、optical15、时间轴、valid mask | 保持原值 |
| dense 曲线、三个物理标量、阶段、L_CA／组别 | 保持原真实标签 |
| 验证、外测、冻结表示的线性读出 | 全部使用干净记录 |

从增强包络重算四个当前试次特征：`emg_bb_tb_ratio`、`emg_prox_dist_ratio`、`emg_coact_bb_tb`、`emg_vaf_k1_6ch`，随后用该折原 fit 的 scaler 标准化。缺失值沿用固定 fit 中位数。其余运动学旁路保持干净；P95 与 `emg_vaf_k1_crosstask` 保留原参考描述量，不重建校准池。

`emg_vaf_k1_6ch` 使用原 v3.2 的完整公式，内部也有逐试次、逐通道 P95 归一化。因此没有额外裁剪时，恒定通道增益可能被这一特征的内部归一化抵消；这里保留原特征定义，不为增强更换公式。

这是一种校准后的观测增益变化，不等于更强的真实肌肉收缩。增强不增加独立患者，也不更改临床分级。随机数由操作版本、run、fold、学生种子、epoch、父 trial ID 的 SHA-256 派生，不消耗原 dropout、掩码和 batch 排序使用的随机数，也不依赖 chunk 顺序。

## 在 Colab 运行

只需上传 **[Colab_Multitask_Distill_v3_4.ipynb](Colab_Multitask_Distill_v3_4.ipynb)**，支持代码已内嵌，依序运行全部单元。确认第一格：

```python
EXPERIMENT_ID = "v3_4"
RUN_ID = "r01"
EXPERIMENT_VARIANTS = ["B_ref", "EMG_gain"]
GAIN_PROBABILITY = 0.50
GAIN_LOW = 0.90
GAIN_HIGH = 1.10
SPLIT_SEED = 3201
STUDENT_SEED = 3201
REFERENCE_SEED = 3201
```

路径：

```text
/content/drive/MyDrive/dataset/                         原始 20 份 MAT
/content/drive/MyDrive/BA_runs/
├── v3_2_BA_HM_HH_emg6_split3201_student3201_r01/
│   └── amplitude/                                    原 B，保留完整目录
└── v3_4_BA_HM_HH_emg6_split3201_student3201_r01/
    ├── batch_manifest.json
    ├── comparison_protocol.json
    ├── B_ref/
    ├── EMG_gain/
    ├── comparison/
    └── TWO_VARIANTS_COMPLETED.json
```

**GPU 型号不限于 L4，可使用显存足够、受当前 PyTorch 支持的 CUDA GPU。** 原 B 的 NVIDIA L4 仅作为来源记录，换 GPU 不要求重训 B。Python 3.13.16、PyTorch 2.14.1+cu130 等软件版本与运行设置继续校验；数据、配置、划分、源码和权重哈希必须匹配。缺少或不兼容参考时停止，**不会自动训练 B_ref**。

参考目录需包含 `experiment_manifest.json`、`COMPLETED.json`、`artifact_manifest.json`、`executed_sources.json`、`fold_splits.json` 与五个 `fold_XX.pt`。保留完整原目录最方便。更改路径只改 `REFERENCE_DIR`；原始数据与缓存不作增强写入。预处理代码和缓存键沿用 v3.2，出现 `v3_1` 缓存前缀属兼容设计。

本地从 `Code/v3_4` 启动 notebook；默认数据 `../../emg_dataset`，参考 `../../model_results/v3_2_BA_HM_HH_emg6_split3201_student3201_r01/amplitude`，输出 `runs/`。主实验校验软件与运行设置，GPU 型号不参与参考复用或已完成折的身份校验。

独立重复使用新 `RUN_ID`。后续种子 3202／3203 需要各自已经完成、条件匹配的无增强 B，先不要只改增强种子却复用 3201 对照。本次没有同时实现新的基线训练路径。

## 检查与导出

增强组每折训练前，固定 B 在干净 fit／validation 上以 `eval()` 模式计算相同的受试者宏平均指标，导出全任务／分任务、全人群／健康／患侧／非患侧的曲线路径、曲线峰值 TD、三个标量 MAE 与阶段 F1。训练后也记录所选学生的相同诊断。诊断不增加损失项或改变最佳 epoch 的选择；结果用于分析训练—验证差距。

| 文件 | 用途 |
|---|---|
| `diagnostics/fold_XX_*_clean_fit_val.csv` | 固定 B 及已选学生的干净 fit／validation 诊断；按人先平均 |
| `augmentation/fold_XX/epoch_YYY.csv` | 每个 fit 父试次的增益、应用状态、独立随机种子、通道峰值、裁剪数／比例与视图角色 |
| `augmentation/fold_XX/manifest.json` | epoch 日志的 SHA-256；checkpoint 另外绑定该日志清单的内容哈希 |
| `fold_XX.pt` | 完成折的学生、投影器、共享参考、scaler、历史、配置／源码／参考身份与日志哈希 |
| `environment_records/*.json` | 实际环境及 GPU 型号；换卡后追加记录，GPU 不进入协议／checkpoint 身份 |
| `training_activity.csv`、`best_epochs.csv` | 当前执行实际新增的 fit 与选中 epoch；B_ref 历史为原 B 历史 |
| 原有 `v3_*.csv`、`frame_predictions/`、`physical_predictions/` | 留出曲线、阶段概率、嵌入、逐试次物理输出、逐人 L_CA、线性读出等 |
| `comparison/physical_comparison.csv` | 曲线准确度、标量头误差及两路一致性差值，分任务／人群 |
| `comparison/subject_physical_deltas.csv`、`subject_scalar_deltas.csv` | 每位受试者的成对差值 |
| `comparison/scalar_safeguards.csv` | 原三个标量 MAE，全任务与 BA 等分层 |
| `comparison/curve_phase_comparison.csv` | 保留原曲线／阶段汇总口径的比较 |
| `comparison/exploratory_readout_comparison.csv` | L_CA／组别探索读出 |
| `comparison/primary_result.json`、`TWO_VARIANTS_COMPLETED.json` | 主要终点及双组完成记录 |

差值统一为 **EMG_gain−B_ref**，MAE 差值为负表示改善。主要终点是干净外测、全任务、受试者宏平均的**曲线积分腕路径 MAE**，同时看曲线峰值 TD、原三个标量、BA、阶段 F1 和 HM 患侧；L_CA 保持探索性质。保护表用于报告代价，并未在本轮新增硬约束。首个种子的结果出来后，先完整分析，再决定配对多种子复验或下一个增强，不按外测挑有利配置。

## 中断恢复

保留同一 ID、代码、参数和路径，重新依次执行 notebook。完整折通过身份、scaler 与增强 epoch 日志检查后直接加载；缺少完整折 checkpoint 时从该折原种子重新训练，不声称恢复 optimizer 或折内随机状态。该折旧的未完成 epoch CSV 会清理后重新记录。

改变增益设置、损失、源代码、划分、数据、缓存、软件／运行设置、参考权重或 scaler 会拒绝旧输出复用。GPU 型号变化不会触发此拦截；每种实际环境记录在 `environment_records/<环境哈希>.json`，保留换卡前后的信息。B_ref 包装 checkpoint 还核对其学生、投影器与原 B 完全相同。不要删除报错的 manifest 后混用旧权重；新实验使用新 ID。

## 源码与本地验证

`augmentation.py` 定义视图和统计同步；`diagnostics.py` 定义同口径宏平均指标；`workflow.py` 只允许增益学生调用训练；`experiment_io.py` 负责原 B 严格复用、原子保存与成对导出；`physical_losses.py` 完整沿用旧版。`build_notebook.py` 以冻结 SHA-256 的 v3.2 为底稿生成 standalone notebook，属于必要复现源码，需保留。

```bash
cd Code/v3_4
PYTHONDONTWRITEBYTECODE=1 python3 build_notebook.py
PYTHONDONTWRITEBYTECODE=1 python3 -m pytest -q -p no:cacheprovider test_v3_4.py
```

修正 GPU 型号限制后，**36 项检查通过**。验证覆盖恒等／零概率、增益时间恒定与裁剪、padding／标签／教师不变、四个旁路统计、参考冻结、独立 RNG、fit-only 限制、原早停、实际网络前向反向、无增强不训练、完成折恢复、日志篡改拦截、双组顺序与比较导出。合成训练循环测试用不会更新参数的替代优化器检查连接，没有真实 optimizer 更新或研究训练。

另已核对真实 B 的 **33 个配置键、438 试次、五折、5 份 checkpoint 哈希**，成功读取第 1 折完整权重和 scaler。此只读检查使用原 B 记录的环境核验元数据，不表示本机 CPU 环境符合训练环境；正式 notebook 启动检查软件与运行设置，GPU 型号仅记录。完整 GPU 运行与性能收益待队友验证。
