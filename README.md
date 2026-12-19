# Phase 2 · 双标记点引导的残差 nnU-Net

本分支提供 400_6 实验的模型、训练、推理、消融和统计代码。nnU-Net v2 通过 `get_network_from_plans` 构建五级二维 `PlainConvUNet`。本项目的训练循环实现配对抽样、EMA 和固定末轮评估。**残差指对初始分割 logit 和衰减积分的修正**，编码器使用普通卷积块。实验设计见 [原始方案](protocol.md)。

## 网络与数据流

1. [冻结网络](marker_refine/scout.py) E6 从 1056 × 1056 投影生成初始概率与衰减积分。[窗口提取](marker_refine/stage1.py) 按初始概率定位 320 × 192 窗口，全程保持原像素尺寸。四组共享同一套初始预测，定位不读取真值点。
2. [残差网络](marker_refine/network.py) 从局部投影、初始概率与衰减构造 8 通道图像特征。双点编码生成另一份 8 通道先验。前三个编码尺度分别池化先验，通过独立的 1 × 1 卷积生成与特征同形的 γ 和 β，再计算 `x * (1 + tanh(γ)) + β`。
3. 编码器通道为 24、48、96、160、192。四级解码器结合跳跃连接输出两张残差图。窗口外沿用 E6 的预测。模型共 2,373,248 个参数，点调制层占 2,688 个。
4. [推理与评估](marker_refine/evaluate.py) 使用概率 0.5 生成掩膜。[交长转换](marker_refine/metrics.py) 对衰减积分应用阈值和双峰校正。毫米值表示射线穿过材料的长度。

| 组别 | 先验 | 支架主体 Dice | 交长 RMSE (mm) |
|---|---|---:|---:|
| `off` | 全零，独立训练 | 0.994800 | 0.09272 |
| `points` | 两个尺度的端点热图 | 0.994927 | 0.09021 |
| `geometry` | 热图、软带、相对坐标和投影尺度 | 0.995025 | 0.09070 |
| `pair` | 几何加轴向正余弦相位 | 0.995007 | 0.08981 |

表中为已有 400_6 模拟投影实验的末轮 EMA 结果。每位患者先汇总 30 个视角，再对三个种子取均值，测试集共 81 人。支架主体 Dice 在预测和标签两侧同时排除真值 marker 像素。预先指定的主比较为 `pair` 对 `off`，`geometry` 的主体 Dice 最高，属于探索性观察。几何组相对无点组提高约 0.0225 个百分点，结论限于该模拟数据。

## 安装与无数据测试

使用 Linux、Python 3.10 或更高版本。安装与本机 CUDA 兼容的 PyTorch。GPU 实验使用支持 BF16 的 NVIDIA 设备。绘制中文图表建议安装 Noto Sans CJK。仓库根目录支持以下命令。

```bash
python -m pip install -r requirements.txt
python -m marker_refine --help
python -m marker_refine test
```

[测试](test_refine.py) 覆盖配对采样、同步翻转、窗口还原、无效点、调制梯度、奇数尺寸、交长、患者级指标和队列。单独运行 `python test_refine.py` 可执行其中三项网络测试。代码随仓库提供，nnU-Net 和动态网络架构通过依赖安装。训练数据、预处理缓存、权重和逐例结果保存在仓库外。

## 实验输入

[入口](regression_unet/launch.py) 兼容 `marker4006`，也可在仓库根目录使用 `python -m marker_refine`。四个全局选项放在子命令之前。运行时保留 Python 断言以执行完整性校验。

| 选项 | 目录内容 |
|---|---|
| `--project-root` | 工作区。代码放在 `model_networks/phase2_residualUnet` 下时自动识别，否则默认为仓库根目录 |
| `--store` | 存放 400_6 归档的目录。本机自动映射到 /data2 下的对应工作区，其他环境可显式指定 |
| `--run-dir` | 含 audit.json、mm_reference.json、preprocessed、smoke、runs 和 logs。默认使用工作区下的 `model_outputs/models/phase2_nnunet/paired_4006_v1` |
| `--report-dir` | 评估表与图。单独指定运行目录时默认写入其 report 子目录，原实验默认使用工作区的 `test_results/phase2_paired_4006_v1` |

- [数据核查](marker_refine/cohort.py) 读取工作区的 `training_data/training/generated/phase1_400_6`、同级 `phase1_400_2`、`training_data/training/nnunet/phase2/Dataset505_Phase14002PredictedMarkers` 中的交长参考和 E4 权重，以及 `test_results/phase1_400_6_calibration_20261203/curve.json` 和 `test_results/cq500_cleanup_20261207/manifest_backups/data2/phase2_400_6/manifest.json`。
- 归档提供 `phase2_400_6/manifest.json` 和 Dataset510 的 `CalibratedMaskPlans.json`、`phase2_400_6_mask_to_depth_v1/joint/runs/{off,on}/checkpoint_best.pt`、`phase2_400_6_shape_fusion_fade_v1/{shape_bank.npz,sim_selection.json}`。保留清单原文，程序在读取时映射数据路径。
- 单图预测使用运行目录的 audit.json、preprocessed/plan.json 和指定组的末轮检查点，并读取冻结 E6 权重及形状库。显式给点时无需 E4 检测器。自动点路径另需 E4 权重和原实验清单。
- 驱动程序直接使用仓库内的 [形状对齐](marker_refine/alignment.py)、[点检测器](marker_refine/detector.py) 和冻结网络定义。无需旧 Phase 2 源码目录。

## 本机复现

以下命令使用项目环境和新的运行目录，以免覆盖已完成的 12 组训练。示例中的物理 GPU 4 仅供演示，运行前用 `nvidia-smi` 核对空闲设备。入口会按 UUID 限制单卡可见性。按顺序执行数据核查、训练缓存生成、两组短训练队列和两组正式队列。

```bash
/data1/liuyang/conda/envs/nnunet/bin/python /data1/liuyang/stent/proj_1/model_networks/phase2_residualUnet/regression_unet/launch.py marker4006 test
/data1/liuyang/conda/envs/nnunet/bin/python /data1/liuyang/stent/proj_1/model_networks/phase2_residualUnet/regression_unet/launch.py marker4006 --run-dir /data1/liuyang/stent/proj_1/model_outputs/models/phase2_nnunet/residual_4006_replay audit
/data1/liuyang/conda/envs/nnunet/bin/python /data1/liuyang/stent/proj_1/model_networks/phase2_residualUnet/regression_unet/launch.py marker4006 --run-dir /data1/liuyang/stent/proj_1/model_outputs/models/phase2_nnunet/residual_4006_replay prepare --device cuda:4
/data1/liuyang/conda/envs/nnunet/bin/python /data1/liuyang/stent/proj_1/model_networks/phase2_residualUnet/regression_unet/launch.py marker4006 --run-dir /data1/liuyang/stent/proj_1/model_outputs/models/phase2_nnunet/residual_4006_replay queue smoke --lane 0 --device cuda:4
/data1/liuyang/conda/envs/nnunet/bin/python /data1/liuyang/stent/proj_1/model_networks/phase2_residualUnet/regression_unet/launch.py marker4006 --run-dir /data1/liuyang/stent/proj_1/model_outputs/models/phase2_nnunet/residual_4006_replay queue smoke --lane 1 --device cuda:4
/data1/liuyang/conda/envs/nnunet/bin/python /data1/liuyang/stent/proj_1/model_networks/phase2_residualUnet/regression_unet/launch.py marker4006 --run-dir /data1/liuyang/stent/proj_1/model_outputs/models/phase2_nnunet/residual_4006_replay queue train --lane 0 --device cuda:4
/data1/liuyang/conda/envs/nnunet/bin/python /data1/liuyang/stent/proj_1/model_networks/phase2_residualUnet/regression_unet/launch.py marker4006 --run-dir /data1/liuyang/stent/proj_1/model_outputs/models/phase2_nnunet/residual_4006_replay queue train --lane 1 --device cuda:4
```

[队列](marker_refine/queue.py) 的 lane 0 运行 `off`、`points`，lane 1 运行 `pair`、`geometry`。每组短训练更新两步并从检查点重载。四组均通过后才能正式训练。队列检查 GPU 占用，记录日志、任务锁和 PID。正式训练使用 4101、4102、4103 三个种子。

[训练](marker_refine/train.py) 每轮从 8,580 张训练投影中无放回抽取 858 张，批量 13，每轮 66 步。相同种子的组共享初始化、采样顺序和翻转。共 80 轮，训练期间不验证，每 10 轮保存模型、EMA、优化器及配置。40 人验证集不参与选模。中断后已有编号检查点的单组可单独续训。

```bash
/data1/liuyang/conda/envs/nnunet/bin/python /data1/liuyang/stent/proj_1/model_networks/phase2_residualUnet/regression_unet/launch.py marker4006 --run-dir /data1/liuyang/stent/proj_1/model_outputs/models/phase2_nnunet/residual_4006_replay train --arm geometry --seed 4101 --device cuda:4 --resume
```

如需单组从头开始，去掉 `--resume`，并使用没有该组训练记录的目录。单组训练与相同组合的正式队列不要重复运行。

## 评估与消融

完成全部 12 组训练后执行以下命令。评估使用每组第 80 轮 EMA，保留 E5/E6 历史对照。主评估包含 `pair` 撤点、2 像素扰动与 Phase 1 预测点。[补充诊断](marker_refine/diagnostics.py) 在 `geometry` 权重上重复同类对照。

```bash
/data1/liuyang/conda/envs/nnunet/bin/python /data1/liuyang/stent/proj_1/model_networks/phase2_residualUnet/regression_unet/launch.py marker4006 --run-dir /data1/liuyang/stent/proj_1/model_outputs/models/phase2_nnunet/residual_4006_replay evaluate --device cuda:4
/data1/liuyang/conda/envs/nnunet/bin/python /data1/liuyang/stent/proj_1/model_networks/phase2_residualUnet/regression_unet/launch.py marker4006 --run-dir /data1/liuyang/stent/proj_1/model_outputs/models/phase2_nnunet/residual_4006_replay summarize
/data1/liuyang/conda/envs/nnunet/bin/python /data1/liuyang/stent/proj_1/model_networks/phase2_residualUnet/regression_unet/launch.py marker4006 --run-dir /data1/liuyang/stent/proj_1/model_outputs/models/phase2_nnunet/residual_4006_replay verify
/data1/liuyang/conda/envs/nnunet/bin/python /data1/liuyang/stent/proj_1/model_networks/phase2_residualUnet/regression_unet/launch.py marker4006 --run-dir /data1/liuyang/stent/proj_1/model_outputs/models/phase2_nnunet/residual_4006_replay diagnostics --device cuda:4
```

[汇总](marker_refine/report.py) 输出患者级配对差值和 10,000 次 bootstrap 区间。[绘图](marker_refine/plot.py) 生成配对效果、损失曲线和固定首例图。[核验](marker_refine/verify.py) 检查采样记录和 96 个检查点，从逐视角结果重算主要指标。已有实验只需核验时，保留原默认目录运行 `verify`。

## 单图预测

下面调用本机已有的几何组 E80 权重。输入原生尺寸 TIFF，点使用原图零基坐标 `x1 y1 x2 y2`。省略 `--xy` 时使用 Phase 1 自动检测，`off` 忽略点。指定一个尚不存在的输出目录。

```bash
/data1/liuyang/conda/envs/nnunet/bin/python /data1/liuyang/stent/proj_1/model_networks/phase2_residualUnet/regression_unet/launch.py marker4006 predict --arm geometry --seed 4101 --device cuda:4 --image /data1/liuyang/stent/proj_1/training_data/training/generated/phase1_400_6/stacked/train/CQ500-CT-0/ring_stent/001/projections/image/010.tif --xy 718.30551 636.45665 770.88420 398.25112 --out /data1/liuyang/stent/proj_1/test_results/residual_4006_example
```

输出为 `probability.tif`、`mask.tif`、`attenuation.tif`、`depth_mm.tif` 和记录坐标、窗口与权重来源的 `prediction.json`。

## 单独调用残差模块

```python
import torch
from marker_refine import ResidualUNet, plan

net = ResidualUNet(plan()).eval()
# 使用项目中已训练的权重时，取消以下两行注释并指定本地文件。
# state = torch.load("checkpoint_0080.pt", map_location="cpu", weights_only=True)
# net.load_state_dict(state["ema"], strict=True)

batch = torch.rand(1, 3, 320, 192)
points = torch.tensor([[[84., 30.], [107., 266.]]])
top = torch.tensor([200])
with torch.inference_mode():
    logits, attenuation = net(batch, points, top, "geometry")
    mask = logits.sigmoid() >= 0.5
```

示例中的随机数据用于验证接口。残差输出层初始化为零，加载已训练的权重后才会产生学习到的修正量。

- `batch` 的三通道依次是原始投影、初始概率和初始衰减积分。形状为 B × 3 × H × W。
- `points` 的形状为 B × 2 × 2，每个点按局部窗口内的零基 (x, y) 排列。`top` 是窗口在 1056 × 1056 探测器中的起始行，每个样本一个值。
- `geometry` 在前三个编码级调制特征。三个独立的 1 × 1 卷积从同一份先验生成各级的缩放与偏置。消融模式还包括 `off`、`points` 和 `pair`，依次对应无点、仅热图和几何加轴向相位。推理时应选择与训练权重匹配的模式。
- 两个输出均为 B × 1 × H × W。第二个输出为衰减积分，换算射线交长需另做后处理。
- 常规窗口为 320 × 192。其他尺寸可调用 `adaptive_forward(net, batch, points, top, "geometry")`，按实际特征高宽对齐先验与跳跃连接。最深层需保留至少两个空间位置。
- 训练时可调用 `losses(logits, attenuation, targets)`。目标的两个通道依次为二值掩膜和衰减积分，返回总损失、Dice 损失、交叉熵及衰减损失组成的向量。使用第一项反向传播。

[核心网络](marker_refine/network.py) · [自适应对齐](marker_refine/adaptive.py) · [400_6 结构参数](marker_refine/cohort.py) · [最小测试](test_refine.py)
