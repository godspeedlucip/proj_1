# Phase 2 · 双 Marker 全图残差 nnU-Net

输入是 400_6 的原始单通道投影和两个真值像素坐标，输出只有一张 float32 的 `depth_mm.tif`。每个值是该射线穿过支架材料和两个 Marker 的累计交长，单位 mm。它不能表示物体与探测器的距离。

[网络设计与研究依据](docs/superpowers/specs/2026-12-21-marker-guided-residual-depth-design.md) · [上游版本和许可证](THIRD_PARTY.md) · [网络](marker_depth/network.py) · [双点编码](marker_depth/prior.py) · [实验协议](marker_depth/train.py)

## 网络

`nnUNet/` 包含上游 v2.6.2 的完整包，包括规划、预处理、训练、预测和评估。`dynamic_network_architectures/` 包含对应架构代码。两个子网络通过本地 nnU-Net 的 `get_network_from_plans` 建成，使用项目五级 2D PlainConvUNet 配置。回归任务使用独立的数据、连续损失和优化循环，标准分割 Trainer 仍在原位置。这里的残差指在交长预测上相加，编码器采用 PlainConvUNet。

```mermaid
flowchart LR
  X[全图投影] --> A[初始 nnU-Net]
  P[两个真值点] --> M[六通道几何场]
  M -->|第 1 至 3 级| A
  A --> D[初值]
  X --> B[残差 nnU-Net]
  D --> B
  M -->|第 1 至 3 级| B
  D --> S((+))
  B -->|有符号修正| S
  S --> O[非负毫米交长图]
  A -.-> T[仅训练时的结构监督]
```

第一层就能使用点的位置，全程保留原始 1056 × 1056 像素。两级网络各有三层独立门控。对原始几何场按当前特征形状自适应平均池化，生成 1056、528、264 三种分辨率的一通道权重，在 24、48、96 个通道上广播，同时更新跳连和下一层输入。门控和残差头分别从恒等增益、零修正开始学习。点交换不改变几何场。点无效时门控保持恒等。没有固定窗口、预检测或基于 Mask 的输出裁剪。

## 本机使用

以下使用本项目解释器。命令中的物理卡号仅为示例，启动前用 `nvidia-smi` 检查进程和空闲显存。启动器在导入 PyTorch 之前按物理卡 UUID 隔离 GPU。CPU 测试不需要显卡。迁移环境时可在本目录按 `requirements.txt` 安装，数据清单位置见 [data.py](marker_depth/data.py)。

```bash
/data1/liuyang/conda/envs/nnunet/bin/python /data1/liuyang/stent/proj_1/model_networks/phase2/regression_unet_2/launch.py test
/data1/liuyang/conda/envs/nnunet/bin/python /data1/liuyang/stent/proj_1/model_networks/phase2/regression_unet_2/launch.py audit
/data1/liuyang/conda/envs/nnunet/bin/python /data1/liuyang/stent/proj_1/model_networks/phase2/regression_unet_2/launch.py prepare
/data1/liuyang/conda/envs/nnunet/bin/python /data1/liuyang/stent/proj_1/model_networks/phase2/regression_unet_2/launch.py smoke --arm E --device cuda:2 --steps 22
/data1/liuyang/conda/envs/nnunet/bin/python /data1/liuyang/stent/proj_1/model_networks/phase2/regression_unet_2/launch.py smoke --arm F --device cuda:3 --steps 2
```

`audit` 验证两个清单的固定摘要，按病例、视角、拆分、系列、角度配对，核验支架体、成像几何、每张 TIFF、非负毫米值、二值支持域和 Marker 坐标。`prepare` 写入全图引用索引和训练标尺，读图时复核原文件哈希。图像和点只取自 `phase2_400_6/manifest.json` 的 `rows[].image` 和 `rows[].points`。Dataset505 仅提供交长、标尺和几何核对信息。无需检测器、旧版 ROI 或 E6 权重。验证集只查文件完整性。

### 正式训练

主比较按相同种子各自从头训练。可在两张空闲卡各启动一个队列。队列和下方单次训练命令是不同的启动选项，同一输出目录只运行一次。

```bash
/data1/liuyang/conda/envs/nnunet/bin/python /data1/liuyang/stent/proj_1/model_networks/phase2/regression_unet_2/launch.py queue --arms E --seeds 4101 4102 4103 --device cuda:2
/data1/liuyang/conda/envs/nnunet/bin/python /data1/liuyang/stent/proj_1/model_networks/phase2/regression_unet_2/launch.py queue --arms F --seeds 4101 4102 4103 --device cuda:3
```

只跑一个任务，或已有编号权重且原进程已退出时续训。

```bash
/data1/liuyang/conda/envs/nnunet/bin/python /data1/liuyang/stent/proj_1/model_networks/phase2/regression_unet_2/launch.py train --arm E --seed 4101 --device cuda:2
/data1/liuyang/conda/envs/nnunet/bin/python /data1/liuyang/stent/proj_1/model_networks/phase2/regression_unet_2/launch.py train --arm E --seed 4101 --device cuda:2 --resume
```

每轮在 8,580 张中无放回抽 858 张，图像、点和交长同步翻转。每次更新 13 张，默认微批 4、4、4、1，梯度按张数加权。每轮 66 步，共 80 轮。训练不验证，每 10 轮保存一次权重、优化器、EMA、步数和随机状态。每轮写入抽样与增强哈希。续训须保持代码、计划、种子、微批和加载进程数一致。按步重新计算学习率，按种子和轮次重建抽样。新 Trainer 未注册 SIGUSR1。

实验目录为 `/data1/liuyang/stent/proj_1/model_outputs/models/phase2_nnunet/marker_depth_4006_v1`。短训练写入 `smoke/<组>/`，正式训练写入 `runs/<种子>/<组>/`。报告目录为 `/data1/liuyang/stent/proj_1/test_results/phase2_marker_depth_4006_v1`。

| 组 | 设置 |
|---|---|
| E / F | 双级残差与辅助头，真值点开启 / 关闭。两组独立训练 |
| T / A | 无点单级，全图 MAE / 分区平衡 MAE |
| B / C | 真值点单级，关闭 / 开启辅助头 |
| D | E 去掉辅助头 |
| G | E 改为两级输入拼接点几何场 |
| H | E 增加前景邻域的梯度损失 |
| J | E 的第二级直接回归，去掉末端相加 |

### 导出一张图

下例使用训练集第一张图和清单真值点。换成自己的图像时追加 `--xy x1 y1 x2 y2`，以原图左上角为零点，先列后行。图像不在清单且没有显式坐标时，带点模型会明确报错。无点组不需要点。提供显式坐标时无需读取清单、深度或 Mask。输出路径须没有同名文件。

```bash
/data1/liuyang/conda/envs/nnunet/bin/python /data1/liuyang/stent/proj_1/model_networks/phase2/regression_unet_2/launch.py predict --device cuda:2 --checkpoint /data1/liuyang/stent/proj_1/model_outputs/models/phase2_nnunet/marker_depth_4006_v1/runs/4101/E/checkpoint_0080.pt --image /data2/liuyang/stent/proj_1/training_data/training/generated/phase1_400_6/stacked/train/CQ500-CT-0/ring_stent/001/projections/image/010.tif --out /data1/liuyang/stent/proj_1/test_results/phase2_marker_depth_4006_v1/example_E4101
```

### 末轮评估

配对训练结束后按相同的组别和种子执行以下命令。只评 E80 的 EMA。主体 Dice 仅在评分时将预测值按 0.10 mm 二值化，真值取大于零，两侧都忽略标记像素。先在每名患者的 30 个视角内合并平方误差和像素数，再按患者与种子等权平均 MSE 并开方。按患者配对重抽 10,000 次。报告中的历史对照取自原 `geometry_diagnostics.json` 真值点组，旧分割头的 Dice 不能直接与这里的交长阈值 Dice 比较。

```bash
/data1/liuyang/conda/envs/nnunet/bin/python /data1/liuyang/stent/proj_1/model_networks/phase2/regression_unet_2/launch.py evaluate --device cuda:2 --arms E F --seeds 4101 4102 4103
/data1/liuyang/conda/envs/nnunet/bin/python /data1/liuyang/stent/proj_1/model_networks/phase2/regression_unet_2/launch.py summarize --arms E F --seeds 4101 4102 4103
/data1/liuyang/conda/envs/nnunet/bin/python /data1/liuyang/stent/proj_1/model_networks/phase2/regression_unet_2/launch.py verify --arms E F --seeds 4101 4102 4103
```

另可用 `diagnostics` 固定 E 权重检查真值、每轴 2 px 扰动、交换、缺一点、全撤点和错配。记录写入报告目录下的 `<种子>/E/diagnostics/`，与主评估分开。主比较仍使用独立训练的 F。

```bash
/data1/liuyang/conda/envs/nnunet/bin/python /data1/liuyang/stent/proj_1/model_networks/phase2/regression_unet_2/launch.py diagnostics --device cuda:2 --seeds 4101 4102 4103
```

实验结论仅适用于现有模拟队列和真值点条件。三种子主差值置信区间、历史深度容差、主体 Dice、主体和背景 MAE 分别报告。训练中损失或短训练图不能证明点先验有益。
