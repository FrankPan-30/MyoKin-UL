# 步骤 07 · P0 物理先验平滑性引擎与三 IMU 实机验证协议

日期：2026-12-10 · 作者：AGY · 状态：P0 离线核心模块、全量对照基准、MEMS 陀螺直算仿真与三 IMU 实机验证工具已完成并通过自检（无新神经网络训练；真实三 IMU 人体采集待硬件端执行；离线 HTML 演示页已按负责人要求移除，当前聚焦模型指标提升与 `v3.5` 训练）。

---

## 1. P0 架构与职责解耦

将“分阶段运动平滑性评估＋前伸自动分段”与“多任务整次运动量／肌电表征”解耦，保留冻结 `v3.2 B` 既有收益，同时消除神经网络低通平滑和 200 ms 级终点截断误差：

- **平滑性与前伸自动分段（P0 核心，零训练参数）**：[p0_fk_smoothness.py](../../../../../Code/v3_2/p0_fk_smoothness.py)
  - **路径 A（公开数据离线回放，`public_optical_common9_offline`）**：仅输入学生既有 9 维运动学接口 `common9`，采用教科书固定前臂／上臂比（Winter 2009，$\alpha = 0.146 / 0.186 = 0.785$，零患者拟合参数），计算胸廓系相对腕位移 $\mathbf{r}_{\text{FK}}(t) = \hat{\mathbf{u}}_a(t) + 0.785\hat{\mathbf{f}}_a(t)$、90% 峰值位移自动三阶段分割、`np.gradient` 速度幅值与标准 SPARC（严格一致于 `Code/task_features.py`，且对上臂绝对长度 $L_{\text{ua}}$ 严格尺度不变）。
  - **路径 B（真实三 IMU 硬件，`real_3imu_gyro_fk`）**：静态自然垂臂中立位标定（`calibrate_static_neutral`）＋硬件陀螺仪原生角速度直算相对腕速：
    $$\mathbf{v}_{\text{rel}}^{\text{torso}}(t) = L_{\text{ua}}\left(\boldsymbol{\omega}_{\text{ua,rel}}^{\text{torso}} \times \hat{\mathbf{u}}_a^{\text{torso}}\right) + L_{\text{fa}}\left(\boldsymbol{\omega}_{\text{fa,rel}}^{\text{torso}} \times \hat{\mathbf{f}}_a^{\text{torso}}\right)$$
    再经 4 阶零相移 6 Hz Butterworth 低通滤波并统一至 50 Hz 计算 SPARC，**从根源避开对含噪姿态角直接求导导致的高频噪声放大**。
- **整次运动量与肌电多任务读出（沿用冻结 `v3.2 B`）**：标量头／曲线积分腕路径、峰值躯干位移 TD、躯干代偿代理比与三阶段 F1，作为并行面板展示，职责独立。

---

## 2. P0 全量基准与配对对照结果（20 人／438 试次，零训练）

### 2.1 BA 患侧前伸：P0 自动窗 vs 冻结神经网络配对差（4,000 次受试者 Bootstrap，种子 3201）

| 对比基线（BA 患侧前伸） | 子集（对数／人数） | 基线逐人一致率 | **P0 自动窗一致率 [95% CI]** | **配对净提升 Δ [95% CI]** | 改善／持平／变差人数 |
|---|---|---:|---:|---:|---:|
| `v3.2 B`（自动窗） | **全部 100 对（10 人）** | 55.0% | **84.0% [77.0, 90.0]** | **+29.0 pp [+19.0, +40.0]** | **9 / 1 / 0** |
| `v3.2 A`（自动窗） | 全部 100 对（10 人） | 60.0% | 84.0% [77.0, 90.0] | **+24.0 pp [+8.0, +38.0]** | **8 / 0 / 2** |
| `Student_Direct`（自动窗） | 全部 100 对（10 人） | 58.0% | 84.0% [77.0, 90.0] | **+26.0 pp [+16.0, +38.0]** | **10 / 0 / 0** |
| `v3.2 A`（**光学真值窗**） | 全部 100 对（10 人） | 70.0% | 84.0% [77.0, 90.0] | **+14.0 pp [+7.0, +23.0]** | **7 / 3 / 0** |
| `v3.2 B`（自动窗） | **±40 ms 稳定 61 对（10 人）** | 58.0% | **93.2% [86.7, 98.6]** | **+35.2 pp [+15.9, +57.8]** | **7 / 3 / 0** |
| `v3.2 A`（自动窗） | ±40 ms 稳定 61 对（10 人） | 62.5% | 93.2% [86.7, 98.6] | **+30.7 pp [+8.1, +54.5]** | **6 / 2 / 2** |
| `Student_Direct`（自动窗） | ±40 ms 稳定 61 对（10 人） | 63.3% | 93.2% [86.7, 98.6] | **+29.9 pp [+10.2, +52.5]** | **7 / 3 / 0** |

### 2.2 跨人群泛化（BA 前伸，自动窗，100% 覆盖、0 零输出）

| 人群 | 受试者／试次／对数 | SPARC MAE | SPARC 偏差 | 前伸终点 MAE | 帧级分段一致率 | 同人排序一致率 [95% CI] |
|---|---:|---:|---:|---:|---:|---:|
| **卒中患侧 (`affected`)** | 10 / 50 / 100 | **0.147** | **−0.004** | 50.0 ms | 98.8% | **84.0% [77.0, 90.0]**（稳定 93.2%） |
| 健康对照 (`healthy`) | 10 / 50 / 100 | **0.090** | +0.055 | 27.2 ms | 99.1% | **85.0% [76.0, 92.0]** |
| 卒中健侧 (`nonaffected`) | 10 / 49 / 96 | **0.080** | −0.041 | 33.2 ms | 99.0% | **81.7% [74.0, 89.0]** |

完整三任务 × 三阶段 × 三人群汇总见 [p0_summary_all_cohorts_tasks_phases.csv](p0_summary_all_cohorts_tasks_phases.csv) 与配对表 [p0_paired_contrasts_ba_outward.csv](p0_paired_contrasts_ba_outward.csv)。

### 2.3 为何实机必须采用“陀螺仪直算 FK”：MEMS IMU 噪声仿真对照（5 种子均值）

| 模拟传感器噪声工况（BA 患侧前伸 100 对） | 姿态角差分 FK（全部 / 稳定40） | **P0 陀螺直算 FK（全部 / 稳定40）** | 陀螺直算 SPARC MAE |
|---|---:|---:|---:|
| 无噪声基准（+ 6 Hz 低通） | 85.0% / 93.2% | **85.0% / 93.2%** | 0.139 |
| 典型 MEMS（2° 姿态抖动 + 0.2°/s 陀螺噪声与零偏） | 58.0% / 64.8% | **81.2% / 90.4%** | **0.173** |
| 严苛 MEMS（3° 姿态抖动 + 0.5°/s 陀螺噪声与零偏） | 56.0% / 59.8% | **79.6% / 89.2%** | **0.211** |
| 严苛 MEMS + 10° 静态佩戴安装角误差 | 52.4% / 48.1% | **78.2% / 89.1%** | **0.234** |
| 极端测试（5° 姿态 + 1.5°/s 噪声 + 1.0°/s 零偏 + 10° 安装） | 49.2% / 46.2% | **74.8% / 84.3%** | 0.266 |

完整见 [p0_gyro_vs_diff_imu_sim.csv](p0_gyro_vs_diff_imu_sim.csv) 与幻灯片用图 [step07_p0_vs_baselines_and_gyro.png](step07_p0_vs_baselines_and_gyro.png)（[PDF](step07_p0_vs_baselines_and_gyro.pdf)）、[step07_p0_st03_case_comparison.png](step07_p0_st03_case_comparison.png)（[PDF](step07_p0_st03_case_comparison.pdf)）。

![P0 性能对照与 MEMS 陀螺直算仿真](step07_p0_vs_baselines_and_gyro.png)

![ST03 中位稳定对：光学 vs 冻结 B vs P0 FK](step07_p0_st03_case_comparison.png)

---

## 3. ESP32-S3 + 三 IMU 实机验证协议与一键验收命令

本机未接入实物采集记录，已备好即插即用的三 IMU 验收程序 [p0_imu_hardware_eval.py](../../../../../Code/v3_2/p0_imu_hardware_eval.py)（已完成合成流水线干跑自检，**自检仅校验代码不代表实机性能**）。

### 3.1 采集方案（最小闭环，约 30 分钟完成）

1. **受试者与条件**：≥3 名健康受试者（`S01–S03`）；三枚 IMU 绑于胸骨（`torso`）、上臂外侧（`ua`）、前臂远端背侧（`fa`），采样率 100 Hz（与既有固件一致），同步导出四元数 `[qw, qx, qy, qz]` 与原生陀螺仪 `[gx, gy, gz]`。
2. **静态中立位标定（每次重贴均录 1 次）**：直立坐姿、测试侧手臂自然垂直下垂静止 2 秒，存为 `neutral_<subj>_<session>.csv`。
3. **静止噪声基底检查（`condition=rest`）**：手臂静置桌面或垂放 3 秒，每人至少录 1 次，用于检验陀螺仪直算静止速度基底。
4. **抓球对照试次**：每位受试者每个会话执行 **正常平滑抓球（`condition=smooth`）≥10 次** 与 **刻意顿挫/分步抓球（`condition=jerky`）≥10 次**（间隔休息，记录独立试次 CSV）。
5. **重贴复测（`session=D1, D2`）**：至少 2 名受试者解下绑带重贴三枚 IMU，重新录制 2 秒中立位标定并重复上述平滑／顿挫各 ≥5 次，量化重贴偏移。

### 3.2 CSV 列格式与运行命令

每条试次及标定 CSV 必须包含 22 列（四元数按 `w,x,y,z`，陀螺默认 `rad/s`，若固件导出 `deg/s` 则传 `--gyro-units deg_s`）：
```text
timestamp_s,
torso_qw,torso_qx,torso_qy,torso_qz,torso_gx,torso_gy,torso_gz,
ua_qw,ua_qx,ua_qy,ua_qz,ua_gx,ua_gy,ua_gz,
fa_qw,fa_qx,fa_qy,fa_qz,fa_gx,fa_gy,fa_gz
```

清单 `manifest.csv` 包含 6 列：`subject,session,trial_id,condition,trial_csv,neutral_csv`（`condition` 取 `smooth` / `jerky` / `rest`）。采集导出后在 `Final Project` 目录直接执行：

```bash
PYTHONDONTWRITEBYTECODE=1 python3 Code/v3_2/p0_imu_hardware_eval.py \
  --manifest <数据目录>/manifest.csv \
  --output <输出目录> \
  --gyro-units deg_s
```

### 3.3 自动门控标准（写入 `imu_gate_summary.json`）

- **`PASS_READY_FOR_LIVE_DEMO`**：平滑 vs 顿挫逐人等权判对率 **≥ 90%**、覆盖率 **100%**（0 零输出）、静止 `rest` 速度 P90 **≤ 0.030 m/s**、且跨重贴会话同条件 SPARC 偏移 **< 0.5 × 类间平滑-顿挫均值差**。
- **`MARGINAL_INSPECT_CALIBRATION_AND_NOISE`**：判对率 75%–90%，或静止噪声基底 > 0.030 m/s，或重贴偏移过大 → 优先排查陀螺零偏扣除、IMU 轴系定义、磁力计干扰与三传感器时钟同步。
- **`STOP_SWITCH_TO_P1`**：判对率 **< 75%** → 停止纯几何直算升级，启动 P1 物理残差去噪学生模型方案。

---

## 4. 复算与产物清单

一键复算全部 P0 表格与图（零训练）：
```bash
PYTHONDONTWRITEBYTECODE=1 python3 Code/v3_2/p0_fk_smoothness.py
PYTHONDONTWRITEBYTECODE=1 python3 Code/v3_2/p0_benchmark_and_demo_export.py
PYTHONDONTWRITEBYTECODE=1 python3 Code/v3_2/p0_imu_hardware_eval.py --dry-run-selftest
```

- **代码**：[p0_fk_smoothness.py](../../../../../Code/v3_2/p0_fk_smoothness.py) · [p0_benchmark_and_demo_export.py](../../../../../Code/v3_2/p0_benchmark_and_demo_export.py) · [p0_imu_hardware_eval.py](../../../../../Code/v3_2/p0_imu_hardware_eval.py)
- **结果表与清单**：[p0_paired_contrasts_ba_outward.csv](p0_paired_contrasts_ba_outward.csv) · [p0_summary_all_cohorts_tasks_phases.csv](p0_summary_all_cohorts_tasks_phases.csv) · [p0_affected_pair_predictions.csv](p0_affected_pair_predictions.csv) · [p0_all_trials_phase_sparc.csv](p0_all_trials_phase_sparc.csv) · [p0_gyro_vs_diff_imu_sim.csv](p0_gyro_vs_diff_imu_sim.csv) · [p0_manifest.json](p0_manifest.json)
- **对照图**：[step07_p0_vs_baselines_and_gyro.png](step07_p0_vs_baselines_and_gyro.png)（[PDF](step07_p0_vs_baselines_and_gyro.pdf)） · [step07_p0_st03_case_comparison.png](step07_p0_st03_case_comparison.png)（[PDF](step07_p0_st03_case_comparison.pdf)）
