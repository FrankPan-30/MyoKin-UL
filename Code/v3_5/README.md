# V3.5：物理先验残差学生（FK_prior）与原 B 单因素对照

2026-12-11：**Colab 五折结果已完成并独立核验**（来源提交 `759ee5d`）。曲线积分腕路径 MAE **19.19→8.27 cm**（18/20 人改善），阶段 Macro-F1 **0.9376→0.9894**（20/20 改善），患侧 BA 前伸自动边界 SPARC 排序 **55.0%→83.0%**（全部 100 对）/ **58.0%→93.2%**（稳定 61 对），HM Apex 稳定 26 对 **38.3%→100.0%**，原三标量全任务整体守住（标量路径 9.27→9.19 cm）。详见 [V3.5 结果分析](../../model_results/v3_5_BA_HM_HH_emg6_split3201_student3201_r01/results/V3_5_ANALYSIS.md)；运行 `PYTHONDONTWRITEBYTECODE=1 python3 analyze_results.py` 可完整复算与校验，不启动训练。下文保留原设计与运行说明。

## 为什么做 v3.5

前面步骤 06 已定位原 `v3.2 B` 在 BA 前伸平滑性排序仅 55%（稳定 61 对 58%）、积分路径 MAE 19.19 cm 的核心原因：
1. 原学生只看姿态角 `common9`，无显式速度/位移先验，用 `Softplus + SmoothL1` 回归时把局部速度起伏抹平并抬出低速正基底；
2. 原阶段头前伸终点平均误差 214 ms（早截 −82 ms），截断误差把剩余 SPARC 差异淹没；
3. 教师的腕速和阶段输出本身也存在模糊和正偏（HM Apex 正偏 +1.243），继续蒸馏教师腕速/阶段会把学生拉回模糊区。

## v3.5 改了什么（输入仍是原来的 `common9 + emg6`，不增加任何新传感器）

| 对比组 | 做法 | 是否重训 |
|---|---|---|
| `B_ref` | 严格校验并复用已有 `v3.2 amplitude (B)` 五折权重 | 否 |
| `FK_prior` | 同五折、同数据、同种子，仅改动学生结构与蒸馏目标（见下），每折新训一次 | 是（共 5 折，Colab GPU 约 3–5 分钟） |

`FK_prior` 的四处配套改动：
1. **输入先验**：严格从 `common9`（上臂/前臂单位向量 + 躯干倾角）确定性算出 4 路运动学先验（前向运动学速度 $v_{\text{FK}}$、归一化位移、位移变化率、躯干角速度），标准化统计量严格只用每折 fit 计算。
2. **腕速残差头**：改为 `ReLU(s_trial * v_FK + delta_v)`，其中 `s_trial` 是整次统一的尺度因子（不破坏 SPARC 形状，专攻臂长与路径幅值），`delta_v` 加 L2 正则（权重 `0.15`）只补偿躯干平动，消除低速正基底。
3. **阶段与标量保护**：阶段 logits 叠加 `common9` 90% 位移先验残差；试次标量头接入 `common9` 积分路径先验 `fk_path_z`，避免标量路径误差反弹。
4. **选择性蒸馏**：保留教师特征、TD 曲线和试次标量（权重 0.15）蒸馏，**关闭**对教师模糊腕速与阶段 logits 的蒸馏，腕速与阶段直接监督光学真值。

## 在 Colab 上怎么跑

只需上传 **[Colab_Multitask_Distill_v3_5.ipynb](Colab_Multitask_Distill_v3_5.ipynb)**（所有依赖代码已内嵌），确认 Google Drive 里已有原数据集与原 B 文件夹：
- `/content/drive/MyDrive/dataset/`（20 份原始 MAT）
- `/content/drive/MyDrive/BA_runs/v3_2_BA_HM_HH_emg6_split3201_student3201_r01/amplitude/`（原 B 完整目录）

依次运行全部单元（Run All）。输出目录：
`/content/drive/MyDrive/BA_runs/v3_5_BA_HM_HH_emg6_split3201_student3201_r01/`

跑完后最后一格会直接打印 **B_ref vs FK_prior** 的核心对比表，并在 `comparison/` 导出：
- `sparc_ranking_comparison.csv`（BA 患侧前伸 100 对 & 61 稳定对、HM Apex 的一致率、95% 区间、SPARC MAE、低速 P10 偏差）
- `physical_comparison.csv`（曲线积分腕路径 MAE、峰值 TD MAE）
- `scalar_safeguards.csv`（原三个标量保护表）
- `curve_phase_comparison.csv`（阶段 Macro-F1、腕速相关系数等）

## 本地复现与测试

```bash
cd Code/v3_5
PYTHONDONTWRITEBYTECODE=1 python3 build_notebook.py
PYTHONDONTWRITEBYTECODE=1 python3 -m pytest -q -p no:cacheprovider test_v3_5.py
```
