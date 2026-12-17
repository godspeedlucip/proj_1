# 400_6 支架主体与射线交长

本目录实现 Phase 2 的二级 nnU-Net。与常规连续投影训练共用命令入口，子命令为 `marker4006`。本仓库对应项目工作区下的 `model_networks/phase2`。实验设置和结果报告保存在工作区的 `test_results/phase2_paired_4006_v1/` 目录。

## 为什么分两级

旧有点 E5 在模拟数据的 Dice 和连续衰减误差上均未超过独立无点 E6。两个模型的编码器和多尺度融合过程不同，直接撤掉 E5 的点会造成输入分布偏移。新方案固定 E6，让四组从完全相同的概率和连续衰减开始。保留全图光度信息和分割能力，第二级只学习原生局部像素的修正。影响第一阶段的历史训练、验证选模和仿真增强，包括用端点保护的支架衰减增强，对四组完全共享。

- [Cryo-balloon catheter localization，2021](https://link.springer.com/article/10.1007/s11548-021-02366-5) 在透视图上将 marker 掩膜作为导管分割网络的额外输入。[ECCV 2022 的支架跟踪研究](https://www.ecva.net/papers/eccv_2022/papers_ECCV/html/2596_ECCV_2022_paper.php) 使用标志点提出支架候选。两项工作支持用点提供定位信息，均未直接验证细支架网格上的增益。
- [SIGMA，2026](https://pubmed.ncbi.nlm.nih.gov/42017358/) 用 nnU-Net 同时分割开窗标志物与支架主体。它说明了区分两者的价值，输入端的真值点是本实验另加的条件。
- [nnInteractive，2025](https://arxiv.org/abs/2503.08373) 和 [SLIP，2026 预印本](https://arxiv.org/abs/2607.22332) 采用交互提示。后者把图像编码与提示细化分开。[FocalClick，CVPR 2022](https://openaccess.thecvf.com/content/CVPR2022/papers/Chen_FocalClick_Towards_Practical_Interactive_Image_Segmentation_CVPR_2022_paper.pdf) 采用局部更新。这里用冻结的第一阶段和每个训练视角一次性生成的窗口实现两组一致的局部学习。
- [LISP-Net，2026](https://freidok.uni-freiburg.de/files/287341/VQRILBp8Ad8PX4XX/LISP-Net_Context-Aware_and_Lightweight_Interactive_Medical_Segmentation.pdf) 对参考切片使用多分辨率条件融合。这里将双点编码变为各像素的缩放和偏置，借鉴[空间调制](https://openaccess.thecvf.com/content_CVPR_2019/papers/Park_Semantic_Image_Synthesis_With_Spatially-Adaptive_Normalization_CVPR_2019_paper.pdf)和[傅里叶坐标特征](https://proceedings.neurips.cc/paper/2020/hash/55053683268957697aa39fba6f231c68-Abstract.html)。由端点纵向间距推断细尺度相位是针对 400_6 自行提出的假设，论文没有直接给出这套参数或效果。

## 方法与边界

`stage1.py` 读取归档的 400_6 E6 和衰减头，保留原来的形状库融合。无点时仅用预测概率估计几何。根据概率高于 0.35 的部分计算质心，取 320×192 整像素窗口，不旋转或缩放。只有训练图参与缓存生成。所有预测保持 1056×1056，窗外保留第一阶段。模型不接收真值裁剪框、marker 像素轮廓、支架网格、角度或病人编号。

`network.py` 通过 nnU-Net 的 `get_network_from_plans` 载入从 Dataset510 计划派生的五层 PlainConvUNet，通道为 24、48、96、160、192，约 237 万个参数。训练循环为本项目定制，未调用默认验证和选优。输入含多方向局部高频成分、E6 概率及 logit、两种尺度的衰减、探测器纵坐标。对前三层编码特征做逐像素调制，运算为 `x * (1 + tanh(gain)) + offset`。增益和偏置来自同一份降采样提示，经无偏置 1×1 卷积获得。无点时二者严格为零。端点按纵向排序，无效点对的提示置零。

| 参数 | 先验 |
|---|---|
| off | 8 通道全零，独立训练 |
| points | 两种宽度的端点高斯热图，σ 为 5、12 像素 |
| geometry | 在热图上增加软带、带内横向偏移、轴向位置、投影尺度 |
| pair | 再增加相位正余弦。端点中心在训练集 z 方向固定相隔 130 个体素间距。将行坐标归一化到两点之间，编码 130 个周期并乘以软带 |

相位近似受固定朝向、长度和体素网格约束，旋转、支架长度变化或发生点位误差时需要重新检验。两点几何不硬切断窗内的弯曲支架。输出为 logit 残差和软前景约束的衰减残差。损失为软 Dice 损失加 0.4 倍按前景数量归一的 BCE，加 0.25 倍连续项。连续项为 100 倍的前景 MSE 与 3 倍背景 MSE 之和，前景取掩膜和衰减大于 0.002 的并集。训练仅用 400_6 投影、原始掩膜和 implant_smoothed 作数据，预测时只需投影及所选的点提示。

## 分支尺寸与可选的自适应前向计算

[原始 400_6 模型](network.py) 使用三条并行路径。同一份 8 通道先验分别保留原尺寸或进行 2 × 2、4 × 4 平均池化。三个独立卷积分别输出 48、96、192 个通道，均分得到与对应编码特征同形的增益和偏置。

如需单独测试其他尺寸的局部张量，可对已加载的二级模型调用 [adaptive_forward](adaptive.py)。输入顺序与原模型一致，`batch` 的前三个通道依次为投影、初始概率和衰减积分，`points` 是窗口内的 (x, y) 坐标，`top` 为窗口起始行。调用示例为 `logits, attenuation = adaptive_forward(net, batch, points, top, 'geometry')`。该函数按各级特征高宽调整先验，并在解码时裁去多出的末行或末列。窗口需足够大，以便最深层的实例归一化具有多个空间位置。原 CLI 保留 E80 权重绑定的网络文件和 320 × 192 窗口。

## 本机运行

命令使用项目环境。下例中的 GPU 编号仅举例，先检查可用设备。运行目录位于 工作区的 `model_outputs/models/phase2_nnunet/paired_4006_v1`，依赖本机 /data2 归档。准备和训练会检查已有结果，避免覆盖。复现实验若需全新训练，在一份独立代码副本中设置独立的 `cohort.ROOT` 和 `evaluate.OUT`。

```bash
/data1/liuyang/conda/envs/nnunet/bin/python /data1/liuyang/stent/proj_1/model_networks/phase2/regression_unet/launch.py marker4006 test
/data1/liuyang/conda/envs/nnunet/bin/python /data1/liuyang/stent/proj_1/model_networks/phase2/regression_unet/launch.py marker4006 audit
/data1/liuyang/conda/envs/nnunet/bin/python /data1/liuyang/stent/proj_1/model_networks/phase2/regression_unet/launch.py marker4006 prepare --device cuda:4
/data1/liuyang/conda/envs/nnunet/bin/python /data1/liuyang/stent/proj_1/model_networks/phase2/regression_unet/launch.py marker4006 smoke --arm pair --device cuda:4
/data1/liuyang/conda/envs/nnunet/bin/python /data1/liuyang/stent/proj_1/model_networks/phase2/regression_unet/launch.py marker4006 train --arm pair --seed 4101 --device cuda:4
/data1/liuyang/conda/envs/nnunet/bin/python /data1/liuyang/stent/proj_1/model_networks/phase2/regression_unet/launch.py marker4006 train --arm pair --seed 4101 --device cuda:4 --resume
/data1/liuyang/conda/envs/nnunet/bin/python /data1/liuyang/stent/proj_1/model_networks/phase2/regression_unet/launch.py marker4006 evaluate --device cuda:4
/data1/liuyang/conda/envs/nnunet/bin/python /data1/liuyang/stent/proj_1/model_networks/phase2/regression_unet/launch.py marker4006 summarize
/data1/liuyang/conda/envs/nnunet/bin/python /data1/liuyang/stent/proj_1/model_networks/phase2/regression_unet/launch.py marker4006 verify
/data1/liuyang/conda/envs/nnunet/bin/python /data1/liuyang/stent/proj_1/model_networks/phase2/regression_unet/launch.py marker4006 diagnostics --device cuda:4
```

四个 arm 都需完成 smoke。正式训练组合为四组各 4101、4102、4103 三个种子。续训只在已有编号检查点时使用，恢复最近一份的网络、优化器和 EMA。每轮的抽样与增强由种子和轮号重建。入口自动限制单卡可见性，日志和 PID 在运行目录的 logs 下。评估完成后运行 summarize 汇总、verify 核验数据和检查点。diagnostics 额外对双点几何模型重放真值点，测试自动点、扰动点及同权重撤点。

下例使用第一张训练投影演示推荐的双点几何组推理，默认示例为首个种子 4101。坐标为原图零基 (x1, y1, x2, y2)，不传 `--xy` 则调用原 Phase 1 E4。选择 off 时忽略所有点。输出目录需为新目录。

```bash
/data1/liuyang/conda/envs/nnunet/bin/python /data1/liuyang/stent/proj_1/model_networks/phase2/regression_unet/launch.py marker4006 predict --arm geometry --seed 4101 --device cuda:4 --image /data1/liuyang/stent/proj_1/training_data/training/generated/phase1_400_6/stacked/train/CQ500-CT-0/ring_stent/001/projections/image/010.tif --xy 718.30551 636.45665 770.88420 398.25112 --out /data1/liuyang/stent/proj_1/test_results/phase2_4006_example
```

`mask.tif` 来自分割概率，`attenuation.tif` 是平滑衰减积分，`depth_mm.tif` 为按已有双峰程序转换得到的材料交长估计，不表示支架离探测器的距离。
