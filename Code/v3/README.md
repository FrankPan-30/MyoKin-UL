# V3.1：同会话顺序运行基准与对照

2026-12-04。本轮只完成代码准备与合成数据验证，没有运行研究训练。

2026-12-05 更新：队友已完成两组训练并上传结果，已独立核验。主要 BA 腕路径误差仅改善 0.054 cm，HM／HH 全体误差上升；暂保留 0.15 主配方。详见 [V3.1 分析报告](../../model_results/v3_1_BA_HM_HH_emg6_r01/results/V3_1_ANALYSIS.md)。本地运行 `python3 analyze_v3_1.py` 可复算已保存结果，不启动训练。下文保留运行和恢复说明。

## 入口与版本

上传 **`Colab_Multitask_Distill_v3_1.ipynb`** 到 Colab，依次执行全部单元即可。统一命名为 **v3.1**，内部包含基准和对照两组，不拆成 v3.1.1／v3.1.2。审计工具已嵌入 notebook，无需另行上传 Python 模块。原始 `Colab_Multitask_Distill_v3.ipynb` 保持不变。

默认仍是 BA/HM/HH、5 折受试者划分、50 Hz 整次动作、运动学＋6 路肌电、原损失权重。默认配置：

```python
EXPERIMENT_ID = "v3_1"
RUN_ID = "r01"
COMPARISON_ID = "v3_1_paired_kd_trial"
EXPERIMENT_ARMS = ["baseline", "no_trial_kd"]
ARM_KD_TRIAL_WEIGHTS = {"baseline": 0.15, "no_trial_kd": 0.0}
```

Colab 读取 `/content/drive/MyDrive/dataset`，输出到：

```text
/content/drive/MyDrive/BA_runs/v3_1_BA_HM_HH_emg6_r01/
├── batch_manifest.json
├── baseline/           # 标量蒸馏权重 0.15
├── no_trial_kd/        # 标量蒸馏权重 0
├── comparison/         # 配对比较表和主要结果
└── PAIR_COMPLETED.json
```

先完成 baseline 全部五折，再运行 no_trial_kd。每折基准组训练教师、直接学生、蒸馏学生；对照组严格加载基准组同折的教师和直接学生权重，只额外训练一份蒸馏学生。两组 KD 学生使用相同初始权重和种子，唯一实验因素是标量蒸馏权重。每组结束后释放模型引用并清理 GPU 缓存，不同时占用两组模型的显存。

第一组失败或中断时立即停止，不自动进入第二组；对照组完成后自动输出比较表。不需要手动修改权重或启动第二个 notebook。本轮已经准备连续运行代码，本机未启动研究训练。

本地运行请从 `Code/v3` 启动 notebook，检查 `../../emg_dataset` 指向原始数据。首次运行会对 20 份原始 MAT 求 SHA-256 并建立 v3.1 专用缓存；缓存位于 `BA_runs/cache`。旧 V3 缓存缺少原始样本边界与校准参数，因而不直接复用。

## 固定比较口径

比较协议先于训练保存到 `BA_runs/comparison_contracts/<COMPARISON_ID>.json`，并在实验目录保留副本。它锁定：

- 原始数据哈希、缓存哈希、预处理代码和完整试次清单。
- 每折 14 位内部训练者、2 位内部验证者、4 位外部测试者；同一人的侧别、重复和任务归入同一分区。
- 输入通道、物理指标、模型与训练代码、超参数和软件／设备环境。
- 现有单侧整批 P95 校准方式，以及逐试次全动作评价窗口。
- 主要指标：**BA 腕路径长度的受试者宏平均 MAE**。HM/HH、峰值 TD、代偿比、曲线和阶段指标为次要指标；L_CA 与组别为探索指标。
- 早停只根据内部验证联合损失，沿用原配方。冻结表示的线性读出可使用外层训练集中的内部验证受试者，外部测试受试者始终留出。

P95 保留原 V3 定义：同一人／组别／侧别，从 BA/HM/HH/PS 每次动作等距取 100 帧估计，包络除以 P95 后截到 `[0, 2.5]`。这是整批自适应校准，后续真实设备的独立校准另设实验；本轮只固定并完整记录该条件。

两组自动共用该协议，对照只改变 `KD_TRIAL_WEIGHT`。基准组 checkpoint 的 SHA-256 记录在对照组 manifest 内，基准权重或比较条件变化时会停止。对照组重新训练的是 KD 学生，保留直接监督损失、特征蒸馏和逐帧蒸馏。

## 恢复规则

- 同一次中断后恢复：保留全部 ID 与设置，`RESUME_FROM_CHECKPOINT=True`，从头顺序执行 notebook。
- 默认会再次依序处理两组。已完成的折加载权重并重建结果；对照中断时，基准组无需重训。两组完全恢复后重新生成比较表。
- 只恢复**已训练完成的整折**。折内中断时该折重训，不提供 optimizer／随机状态的 epoch 级恢复。
- 加载权重前核对实验配置、实际执行函数、数据、缓存、完整划分、环境和重新计算的折内 scaler。任一项不一致即报错并保留旧文件。
- 已存在权重时若关闭恢复，代码会要求使用新 `RUN_ID`，防止覆盖。
- 当前两组使用同一个 `EXPERIMENT_ID`，由组名区分目录；独立重复使用新的 `RUN_ID`。修改其他实验因素使用新的实验与比较 ID。不要删除旧 manifest 来绕过校验。
- Python／PyTorch／NumPy／SciPy 等版本、CPU/GPU 设备和 GPU 型号也参与校验。环境变化后的运行单独记录，避免当成完全相同条件的恢复。
- `COMPLETED.json` 只在全部折和结果导出完成后产生。恢复时会重建结果表；再次执行前清除旧完成标记。`artifact_manifest.json` 记录最终文件的 SHA-256。

## 每组导出的内容

| 文件或目录 | 内容 |
|---|---|
| `experiment_manifest.json` | 实验／运行／组别 ID、超参数、环境、配置／代码／数据指纹 |
| `comparison_protocol.json` | 固定的比较口径与完整划分 |
| `raw_source_manifest.json` | 20 份原始 MAT 的文件名、字节数和 SHA-256 |
| `executed_sources.json` | 从 IPython 历史捕获本次实际执行的预处理、模型、训练／读出单元源码及其指纹 |
| `trial_manifest.csv` | 唯一 `trial_id`、受试者、任务、侧别、组别、重复、原始文件、原始起止样本、采样率和长度 |
| `fold_splits.json`、`fold_assignments.csv` | 每折训练／验证／测试受试者和试次；另注明线性读出的外层训练范围 |
| `calibration_parameters.npz` | 各人各侧的 6/12 路 P95 数值与跨任务 rank-1 VAF |
| `scalers/fold_XX.npz` | 该折运动学、物理指标、试次目标与逐帧目标的标准化参数 |
| `fold_XX.pt` | 教师、直接学生、蒸馏学生、KD 投影器、scaler、训练记录和严格身份信息 |
| `training_history/` | 逐 epoch 的训练分项损失、内部验证分项损失、学习率、耗时与最佳标记；CSV＋JSON |
| `best_epochs.csv` | 各折各模型最佳 epoch、实际轮数和最佳内部验证损失 |
| `frame_predictions/fold_XX_<model>.npz` | 有效帧的真值／预测曲线、三阶段概率、预测与参考标签、trial embeddings 及试次元数据 |
| `readouts/` | 组别与 L_CA 的已拟合线性读出流水线，包括其标准化参数 |
| `v3_trial_predictions.csv` | 三个试次级目标真值与预测，新增 `trial_id` 和侧别 |
| `v3_dense_trial_metrics.csv` | 逐试次曲线和分段指标，新增 `trial_id` 和侧别 |
| `v3_lca_predictions.csv` | 每位测试患者的等级真值与预测、参与的任务及试次 ID |
| `v3_cohort_probe.csv`、三个 summary CSV、PNG | 原有组别预测与汇总格式保留 |
| `artifact_manifest.json`、`COMPLETED.json` | 最终文件校验清单与完成标记 |

`trial_manifest.csv` 的原始起止样本采用 **0-based、闭区间**，单位对应原始运动学采样率。帧预测的 `time_s` 从每次动作起点开始，以 50 Hz 递增。需要原始记录时间时，使用 `start_sample / source_sample_rate_hz + time_s`。

逐帧 NPZ 去除了补齐帧，以 `offsets` 定位每次动作。例如：

```python
import numpy as np

p = np.load("frame_predictions/fold_01_Student_KD.npz", allow_pickle=False)
i = 0
lo, hi = p["offsets"][i:i+2]
print(p["trial_id"][i])
td_m, wrist_speed_m_s = p["pred_dense"][lo:hi].T
phase_probability = p["phase_prob"][lo:hi]  # Outward, Apex, Return
time_s = p["time_s"][lo:hi]
```

`pred_dense` 已恢复物理单位；它包含两个标量列，分别为躯干相对起点的位移幅值（米）与腕速度幅值（米／秒），不含 XYZ 轨迹。`phase_truth` 是现有光学规则标签。

## 自动比较

`comparison/` 包含：

- `paired_trial_comparison.csv`：各任务各模型的受试者宏平均 MAE 与差值。
- `paired_subject_errors.csv`：每位受试者的误差和配对差值，避免将重复动作当成独立个体。
- `paired_dense_comparison.csv`：曲线与阶段指标的两组对比。
- `paired_readout_comparison.csv`：L_CA 与组别读出的探索性对比。
- `primary_result.json`：BA 腕路径的主要比较，单位为米。

差值统一为 **no_trial_kd − baseline**。MAE 差值为负表示关闭标量蒸馏后误差下降；F1／相关系数差值为正表示改善。比较程序还会检查两组试次、真值与协议一致，并核对共享教师／直接学生的试次级预测一致。这是单种子的描述性比较，尚未包含重复划分或多种子不确定性。

## 本轮复现修复与验证边界

增加教师构造前的显式随机种子，并让 KD 投影器随最佳学生 epoch 一起恢复。原 V3 的教师初始化未显式设种子，投影器则保留最后一轮状态；因此 v3.1 应运行新基准，历史 V3 分数只作参考。网络结构、目标、损失权重和校准计算保持原配方。

源码工具为 `experiment_io.py`，同一份代码逐字嵌入 standalone notebook；测试检查两者一致。基础设施验证命令：

```bash
python3 -m pip install pytest
PYTHONDONTWRITEBYTECODE=1 python3 -m pytest -q -p no:cacheprovider test_experiment_io.py
```

2026-12-04 本地 **23 项检查通过**。验证包含配置／数据／划分变化拦截、旧 checkpoint 拒绝、原子保存、scaler 往返、受试者划分、去除补齐帧、物理单位、IPython 当前执行单元捕获、实际网络前向导出，以及双组顺序执行、失败停止、共享权重和受试者配对比较。测试使用合成数组与未训练网络，无优化步骤；完整 Colab 训练与 Google Drive 中断恢复需要在真实运行中验证。PyTorch 等依赖沿用项目环境；notebook 另用 pandas、matplotlib、joblib。
