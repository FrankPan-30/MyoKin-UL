# V3.2：曲线幅值监督＋软物理一致性

2026-12-06。**代码准备完成；本机没有启动研究训练。** 本版本独立放在 `Code/v3_2`，保留全部 V3.1 代码与原始结果。

2026-12-07：队友已完成三组训练，已独立核验。B 将全任务曲线积分路径 MAE 从 22.57 降至 19.19 cm，但原三个标量误差均值小幅上升；C 的全任务额外收益不足。详见 [V3.2 结果分析](../../model_results/v3_2_BA_HM_HH_emg6_split3201_student3201_r01/results/V3_2_ANALYSIS.md)。运行 `PYTHONDONTWRITEBYTECODE=1 python3 analyze_results.py` 可复算保存产物，不训练模型。下文保留运行及恢复说明。

## 目标与三组设置

本轮主要降低从预测曲线推导出的腕路径误差、峰值躯干位移误差，同时监控原标量头的三个误差（腕路径、峰值 TD、代偿比）和阶段 F1。仅两路输出相互接近而远离真值，不算改善。

| 组别 | 目录 | 新幅值损失权重 | 新一致性损失权重 |
|---|---|---:|---:|
| A：原配方 | `baseline` | 0 | 0 |
| B：曲线幅值监督 | `amplitude` | 0.10 | 0 |
| C：幅值＋软一致性 | `amplitude_consistency` | 0.10 | 0.05 |

默认顺序为 A → B → C。**A 代表比较基准，不代表需要重训**：已有 v3.1 基准完全匹配时，导入教师、直接学生、KD 学生与投影器，A 不执行神经网络训练，只重导出当前格式的结果；随后只训练 B、C 的 KD 学生。

B/C 的教师和直接学生精确复用 A 同折的权重。三组 KD 的原始网络、输入、直接监督、掩码重构及蒸馏配方保持不变，标量蒸馏权重仍为 **0.15**。新增损失只用于 KD 学生。

## 一次上传、顺序运行

只需将 **`Colab_Multitask_Distill_v3_2.ipynb`** 上传到 Colab。辅助源码已内嵌，无需另行上传 Python 文件。选择 GPU 后按顺序运行全部单元。

默认路径：

```text
/content/drive/MyDrive/dataset/                     原始 20 份 MAT
/content/drive/MyDrive/BA_runs/
├── v3_1_BA_HM_HH_emg6_r01/baseline/                上轮已完成的 A 基准
└── v3_2_BA_HM_HH_emg6_split3201_student3201_r01/
    ├── batch_manifest.json
    ├── baseline/
    ├── amplitude/
    ├── amplitude_consistency/
    ├── comparison/
    └── THREE_GROUPS_COMPLETED.json
```

第一格保留：

```python
EXPERIMENT_ID = "v3_2"
RUN_ID = "r01"
SPLIT_SEED = 3201
STUDENT_SEED = 3201
REFERENCE_SEED = 3201
REFERENCE_MODE = "reuse_v3_1"
REUSE_BASELINE_A = True
AMP_TARGET_WEIGHT = 0.10
CONS_TARGET_WEIGHT = 0.05
PHYS_WARMUP_EPOCHS = 5
PHYS_RAMP_EPOCHS = 5
```

先确认 `REFERENCE_DIR` 指向上轮完整 `baseline`。至少需要其 `experiment_manifest.json`、`COMPLETED.json`、`artifact_manifest.json`、`executed_sources.json`、`fold_splits.json` 与五份 `fold_XX.pt`；直接保留整个上轮目录最方便。缺少上轮目录时，默认会停止并要求修正路径，不会悄悄重训 A。

若明确希望建立新参考，可设置 `REFERENCE_MODE="train_in_A"`；`auto` 则允许目录完全缺失时在 A 建立参考。已有目录不兼容时始终报错，不自动换来源。

本地请从 `Code/v3_2` 启动 notebook。默认数据在 `../../emg_dataset`，参考基准在 `../../model_results/v3_1_BA_HM_HH_emg6_r01/baseline`。本版本沿用已验证且处理流程不变的 v3.1 数据缓存，因此保留原整批单侧 P95 定义。

## A 在什么情况下才需要新训练

默认先检查上轮数据、缓存、全部折划分、预处理与模型源码、规范化后的训练源码、完成记录与 checkpoint 哈希。

完整复用 A 还要求学生种子、旧训练超参数和软件／GPU 环境相同。匹配时界面打印 `reuse: True`，每折打印“导入已完成的 A…无神经网络训练”。A 的日志和最佳 epoch 来自上轮；不会编造新的训练历史。

若只改变学生种子、学习设置或训练环境，A 会建立对应的新 KD 基准，原因记录在 manifest 并打印；兼容的教师和直接学生仍保持固定。若原始数据、划分、预处理或架构本身不兼容，直接停止，需要另设实验及参考来源。

## 两个新增损失如何计算

逐帧网络输出顺序仍是 `[TD(t), wrist_speed(t)]`，先乘当折 `dense_sd` 恢复为米和米／秒，再用有效帧计算：

- 腕路径：相邻有效帧的梯形积分，采样间隔 `1/50` 秒。
- 峰值 TD：有效帧位移幅值的最大值。

**幅值监督**比较这两个读出与真实腕路径／峰值 TD；**一致性监督**比较曲线读出与当前标量头预测。两类误差分别除以内部训练受试者的目标标准差，再取 SmoothL1，两个目标等权平均。

一致性参考的标量头数值使用 `detach`。该损失不直接反传到标量头参数；标量头仍接受原始真值监督，共享编码器也可能使它间接受影响，因此必须检查标量误差是否退化。代偿比未加入新物理约束，它的分母是腕最大位移，不能用累计路径替代。

前 5 个 epoch 新损失为零；第 6～10 轮线性增加到目标权重。A 始终为零。Teacher／Student_Direct 不加入这些新项。零权重路径直接返回原损失张量，保持原有梯度。

早停与最佳 epoch 仍只按原内部验证联合损失选择。新增验证物理误差与损失完整记录，但不用于本轮更换早停标准。每折仍是 14 位内部训练者、2 位验证者、4 位外部测试者；标准化与损失尺度均只从内部训练者计算。

## 输出和比较

每组保留 v3.1 的 CSV、逐帧 NPZ、逐人 L_CA、配置／划分／校准／scaler、各网络与线性读出权重及日志。为兼容已有分析工具，原表继续使用 `v3_*.csv` 文件名，版本以 manifest 和目录为准。

新增：

- `physical_predictions/fold_XX_<model>.csv`：逐试次真实值、标量头值、曲线读出、各自误差和一致性差距。
- `physical_readout_predictions.csv`：全折物理读出明细。
- `physical_readout_summary.csv`：先按受试者平均，再按任务和健康／患侧／非患侧汇总。
- B/C 训练日志：原损失、新幅值／一致性损失、实际权重、验证物理量 MAE、两路差距。A 导入的历史仍保留其原字段。

全部完成后，`comparison/` 自动保存：

| 文件 | 用途 |
|---|---|
| `physical_comparison.csv` | **B−A、C−B** 的曲线误差、标量误差和一致性差距 |
| `subject_physical_deltas.csv` | 每位受试者的配对差值 |
| `scalar_safeguards.csv` | 原三个标量误差，包含代偿比 |
| `curve_phase_comparison.csv` | 曲线逐帧 MAE／相关性与阶段 F1 |
| `exploratory_readout_comparison.csv` | L_CA 与组别的探索性读出 |
| `primary_result.json` | 全任务曲线积分腕路径 MAE 的主要比较 |

误差差值为负表示改善。检查 B 对 A 是否提高曲线物理精度，再看 C 对 B 是否有额外收益；同时看 BA 标量头与阶段 F1。HM 患侧为预先指定分层，L_CA 继续作为探索指标。不会自动按外测挑最佳组或最佳种子。

## 中断恢复与重复种子

同一次中断保留所有 ID 和设置，从头运行全部单元即可。只恢复已完成整折；B/C 折内中断时该折重训。配置、源代码、数据、划分、scaler、环境或源权重不符时停止。

组间释放模型并清理 GPU 缓存；前组失败后不会自动跑后组。仅全部结果和比较表完成后写入 `THREE_GROUPS_COMPLETED.json`。本轮默认一个学生种子；重复时保持 `SPLIT_SEED=3201` 和 `REFERENCE_SEED=3201`，单独改变 `STUDENT_SEED`，并使用新运行 ID。新学生种子没有匹配的旧 A，所以需要训练该种子的 A/B/C 学生，参考模型保持固定。

## 源码与验证

- `physical_losses.py`：物理量计算、单位还原、掩码、停止梯度与权重日程。
- `experiment_io.py`：产物保存、严格恢复、v3.1 完整 A 导入和三组比较。
- `build_notebook.py`：从固定 SHA-256 的 v3.1 notebook 与上述模块生成 standalone notebook；它不执行单元。此文件是复现必要源文件，需保留。
- `test_v3_2.py`：合成数组、梯度、实际网络前向／反向、A 组导入与比较检查，无 optimizer step。

修改支持模块后运行：

```bash
PYTHONDONTWRITEBYTECODE=1 python3 build_notebook.py
PYTHONDONTWRITEBYTECODE=1 python3 -m pytest -q -p no:cacheprovider test_v3_2.py
```

依赖沿用 NumPy、SciPy、pandas、scikit-learn、PyTorch、matplotlib、joblib，测试另需 pytest。完整 Colab 训练、Drive 中断恢复与效果验证留待队友运行，本地检查不产生新的实验性能结论。

2026-12-06：本地 **33 项检查通过**；另用真实 v3.1 产物核对了 438 个试次、五折划分、参考源码与 checkpoint 哈希，并成功读取完整第 1 折网络状态及 scaler。实际 v3.2 默认配置也已逐项确认可在原训练环境下复用 A。检查包含前向／反向和反序列化，但未执行 optimizer step。
