# V3.6：以 V3.5 (`FK_prior`) 为新基线的针对性修复（`V35_ref` vs `FK_v36`）

2026-12-11 · **最终定版（Final Frozen Version，来源提交 `811853a`）**：已完成五折留出训练与全量独立核验，经负责人确认冻结为本项目当前最终定版模型。完整分析见 [V3_6_ANALYSIS.md](../../model_results/v3_6_BA_HM_HH_emg6_split3201_student3201_r01/results/V3_6_ANALYSIS.md)（独立复算脚本：[analyze_results.py](analyze_results.py)）。

## 已核验核心结果（`FK_v36` vs 新基线 `V35_ref`，单种子 `3201`，Tesla T4）

- **腕路径与一致性**：全任务曲线积分腕路径 **8.27 → 7.97 cm**（患侧 **10.67 → 9.61 cm**，HH 患侧 **14.77 → 10.87 cm**）；标量头腕路径 **9.19 → 8.22 cm**（Δ `−0.97 cm [−1.73, −0.26]`，**14/20 改善**）；曲线／标量差距 **7.80 → 6.98 cm**；Fold 4 停训点从 `ep 5 → 32`（`HS05` 14.45 → **7.58 cm**）。
- **3 阶段分割与全部 9 单元患侧 SPARC（自动边界，±40 ms 稳定对 6 升 3 平 0 降）**：全任务阶段 F1 **0.9894 → 0.9901**（Acc **99.18%**），`phase_pred != fk_phase_oh` 降至 **0/438**；BA Outward **93.2% → 94.6%**（全量 **84.0%**，`ST08` 70 → **100%**，终点 72 → **50 ms**），BA Apex **87.5% → 91.7%**，BA Return **64.8% → 75.8%**（+11.0 pp），HH Apex **89.2% → 93.3%**（SPARC MAE −40.8%，`ST02` 60 → **100%**），HH Return **69.9% → 77.8%**，HM Apex 保持 **100.0%**。
- **诚实代价与上限**：`BA 患侧` 代偿比部分回收（0.0991 → **0.0953**，仍高于旧 B 0.0849）；`HM td_curve_r` 降 0.590 → 0.528（`HM TD MAE` 2.81 → 2.77 mm 略改善）；`ST10`（23.49 → 24.10 cm）确认源自纯姿态 `common9` 无法辨识个体臂长。

## 为什么做 v3.6（针对 `v3.5` 核验中定位的四项具体问题）

`v3.5 (FK_prior)` 已成为新的默认基线（全任务曲线腕路径 MAE 8.27 cm，阶段 F1 0.9894，BA 患侧前伸自动排序 83.0% / 稳定 93.2%）。对其逐患者和逐折拆解后定位出 4 处明确可修的短板：

1. **阶段头在前伸/顶点中段“倒帮倒忙”**：`v3.5` 未对 `phase_head(h_frame)` 做零初始化、正则和区域限制，在 40/438 条试次上推翻了原本精确的 `fk_phase_oh`（20 害 vs 15 利），直接导致 `ST08` 出现 740–800 ms 早截断（排序从 100% 跌到 70%）、`ST02` 出现 38 帧误翻，BA Outward 边界误差从 50 ms 恶化到 72 ms，HH Apex 从 50 ms 恶化到 89 ms，并连带拖低 BA/HH Return。
2. **Fold 4 在 warmup 结束前误停（`best_epoch = 5`）**：幅值损失前 5 轮权重为 0、第 6–10 轮才爬坡，原早停从第 1 轮就选模且验证损失不含幅值项，导致 Fold 4 错过第 11–20 轮收敛，连累 `HS05` 路径偏高。
3. **BA 患侧标量代偿比局部上升（`0.0849 → 0.0991`）且曲线/标量头仍有 7.80 cm 差距**：原试次标量头只接入了 `fk_path_z`，未接入最大腕位移先验 `fk_exc_max_z` 与学生自身前向曲线推算的 `td_peak / (s_trial * fk_exc_max + td_peak)`（与真实代偿比相关 $r=0.989$），也未开启曲线–标量一致性项。
4. **高躯干前倾平动补偿不足（如 `ST10` 低估 22–26 cm）**：原输入只有无符号躯干角速度，且对速度残差 `delta_v` 在全帧施加统一的 0.15 L2 惩罚，限制了前伸运动中段的躯干平动补偿。

## v3.6 改了什么（输入仍是原 `common9 + emg6`，不增加任何新传感器）

| 对比组 | 做法 | 是否重训 |
|---|---|---|
| `V35_ref` | 严格校验并复用已完成 `v3.5 FK_prior` 五折权重（新基线） | 否 |
| `FK_v36` | 同五折、同数据、同种子、同冻结教师/直接学生，应用以下 4 处针对性修改 | 是（仅 5 折，Colab GPU 约 3–5 分钟） |

1. **边界门控阶段残差头**：`phase_logits = sigmoid((exc_norm - 0.75) / 0.05) * phase_head(h_frame) + gain * fk_phase_oh`，`phase_head` 末层零初始化并加 L2 正则（`0.05`）。前伸/返回中段门控趋近 0，根除 `ST08/ST02` 式误翻，只在 90% 峰值过渡带附近精细修正。
2. **后置选模与幅值/一致性感知验证损失**：仅在 `ep >= 10`（warmup+ramp 满额后）才更新最佳模型，验证损失纳入 `0.10*amp + 0.05*cons`，最少训练 25 轮。
3. **物理耦合试次标量头 + 温和一致性（`CONS_WEIGHT = 0.05`）**：在 `trial_head` 加入 `fk_exc_max_z` 及学生自身前向曲线推算的 `[c_td_peak, c_path, c_ratio_prior]`，同步保护 BA 患侧代偿比并收紧曲线/标量头一致性。
4. **低速保护加权残差 L2 + 带符号躯干角速度 (`dp_dt, dr_dt`)**：基础残差权重 `0.08`，对近零速帧加权 `1 + 2*exp(-(v_fk/0.12)^2)`（近零速保持 3 倍强零基底保护 SPARC/HM Apex，运动中段可更自由补偿躯干前倾）。

## 在 Colab 上怎么跑

只需上传这一个独立 notebook：**[Colab_Multitask_Distill_v3_6.ipynb](Colab_Multitask_Distill_v3_6.ipynb)**（所有依赖代码已内嵌）。确认 Google Drive 中已有：
- `/content/drive/MyDrive/dataset/`（20 份原始 MAT）
- `/content/drive/MyDrive/BA_runs/v3_5_BA_HM_HH_emg6_split3201_student3201_r01/FK_prior/`（已完成 `v3.5` 新基线完整目录）

选 GPU 运行时，依次运行全部单元（Run All）。输出目录：
`/content/drive/MyDrive/BA_runs/v3_6_BA_HM_HH_emg6_split3201_student3201_r01/`

跑完最后一格会自动打印 **`V35_ref vs FK_v36`** 完整对比总表（曲线路径、曲线/标量差距、全任务及 BA 患侧三标量、阶段 F1、以及三任务 × 三阶段患侧 SPARC 一致率与终点误差）。

## 本地复现与测试

```bash
cd Code/v3_6
PYTHONDONTWRITEBYTECODE=1 python3 build_notebook.py
PYTHONDONTWRITEBYTECODE=1 python3 -m pytest -v -p no:cacheprovider test_v3_6.py
```
