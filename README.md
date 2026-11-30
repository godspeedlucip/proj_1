# Phase 1：其他方法复现

本分支是独立根提交，包含三个可分别复跑的方法目录。

| 方法 | 入口 | 实际完成范围 |
| --- | --- | --- |
| Centerline-Diameters | [运行说明](centerline-diameters/README.md) · [结果](centerline-diameters/results-summary.md) | 胸片/冠脉两条合成代理线的训练、逐点击评测、推理。 |
| SuPP-Net | [运行说明](suppnet/README.md) · [结果](suppnet/results-summary.md) | LL/SS 独立代理训练、oracle/auto 的浮点轮廓推理与评测。 |
| CoroSAM | [运行说明](corosam/README.md) · [结果](corosam/results-summary.md) | 作者代码锁定、权重和参数审计、ARCADE 预处理、4 张发布权重冒烟。 |

每个目录含对应的计划、规格、配置和运行记录。分支不含论文 PDF、源数据、模型权重、上游仓库副本或完整训练产物。结果区分实际运行范围和原论文协议，没有把代理或小样本指标当作正式复现。
