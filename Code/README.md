# Code 目录

| 目录 | 内容 |
|---|---|
| [v1](v1/README.md) | 初版 BA teacher–student、教师对照和 BA/HM/HH 特征建模。接手请读 [实验记录](v1/EXPERIMENT.md)。 |
| [v2](v2/) | 第二版代码与随附说明。 |
| [v3](v3/) | 第三版代码与随附说明。 |
| [v3_2](v3_2/README.md) | A/B/C 幅值与物理一致性实验，已完成结果分析。 |
| [v3_3](v3_3/README.md) | 低幅值与保护选择实验，五折回退原 B。 |
| [v3_4](v3_4/README.md) | 轻微 EMG 增益实验，已完成核验（保留原 B）。 |
| [v3_5](v3_5/README.md) | 上轮基线：物理先验残差学生（`FK_prior`），已完成五折核验（路径 8.27 cm、F1 0.9894、BA 前伸 83.0%/93.2%）。 |
| [v3_6](v3_6/README.md) | **最终定版模型（Final）**：边界门控阶段残差 + 物理耦合标量头（`FK_v36`），已完成五折核验并冻结（曲线/标量路径 7.97/8.22 cm、F1 0.9901、BA 前伸 84.0%/94.6%、9 单元稳对 6 升 3 平 0 降）。 |
| [motion-lab](motion-lab/README.md) | 桌面展示、采集与复盘界面。 |
| [runs](runs/) | 初版试跑和多任务特征分析结果。 |

当前接手请先读 [实验记录](EXPERIMENT.md)、[TODO](TODO.md)、[共享交接日志](../model_results/v3_2_BA_HM_HH_emg6_split3201_student3201_r01/results/sparc_phase_analysis/AGY_CODEX_HANDOFF.md) 和 [v3.6 使用说明](v3_6/README.md)。后续增强候选见 [数据增强计划](DATA_AUGMENTATION_PLAN.md)。

V1 的运行方法、依赖和模型结构见 [v1/README.md](v1/README.md)。
