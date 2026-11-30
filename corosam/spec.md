# CoroSAM 原代码的论文协议

运行论文 §2.9 指向的 MIT 许可作者实现。本文列出原仓库运行前需要对照的网络结构、样本处理、损失和训练步骤。期刊 DOI 为 `10.1016/j.cmpb.2025.109172`，2025-11-18 在线，2026-02-01 刊出。README 的 BibTeX 曾列出另一 DOI，引用以期刊为准。[期刊正文](https://doi.org/10.1016/j.cmpb.2025.109172) · [作者代码和权重入口](https://github.com/mife-git/corosam)

## 1. 网络结构和训练参数范围

| 组件 | 论文 §2.1、§2.2、§2.5、图 1–2 |
| --- | --- |
| 输入与主干 | LiteMedSAM，图像输入 `[B,3,256,256]`，一张灰度图和两张空间提示图。编码器分 Stage 0 Patch Embedding、Stage 1 MBConvs、Stage 2–4 TinyViT、Stage 5 Convolutional Neck。 |
| TinyViT 改动 | 每个 TinyViT block 加两个 Adapter。Adapter 1 在多头注意力后，随后有 depthwise conv。Adapter 2 在通向 MLP 后融合的残差支路中。公式及精确残差拓扑见论文附录 S1 和仓库实现，按取用提交核对。 |
| 卷积 Adapter | `Conv2d(3×3, stride=1, padding=1)` → GELU → `ConvTranspose2d(3×3, stride=1, padding=1)`，保持空间尺寸。最终 bottleneck 中间宽度为输入的 25%，25/50/75% 是消融设定。 |
| 初始化和冻结 | 加载 LiteMedSAM 预训练权重，新增 Adapter 随机初始化。冻结原编码器参数，训练 Encoder Adapter、Prompt Encoder 与 Mask Decoder。后二者保留 LiteMedSAM 的结构。冻结清单与 optimizer 参数组应一一核对。 |
| 模型量级 | 表 2 给出 13.32M 总参数、4.21M 可训练参数。若所取作者源码的统计口径或结果不同，保留提交号与模块计数供核对。 |

## 2. 数据预处理（§2.3–2.6，图 3–4）

1. 使用 [ARCADE SYNTAX](https://doi.org/10.5281/zenodo.10390295) 原始 512×512 图像，其拆分为 train 1,000、val 200、test 300。将 SYNTAX 25 类 COCO 标注并集转成前景二值 mask，保留图像与掩膜的一一配对。顺序使用 README 的 `preprocessing/convert_coco_to_binary_masks.py`、`preprocessing/data_augmentation.py`、`preprocessing/split_dataset.py`，当前实际参数以锁定提交为准。
2. 合并 train 与 val 的 1,200 张原图。论文扩充到 2,400 对，列出随机翻转/旋转、Gamma 强度修正和缩放，并描述 50% 的应用概率。几何增强对图像与 mask 同步，Gamma 对图像强度生效。精确增强范围、每个 transform 的概率和执行顺序需读取锁定提交，正文只给总体做法。
3. 五折验证按原图 ID 保留关系，将增强版本留在原图所属训练集合。每一折 hold-out 只用未增强图像，原 test 300 张独立保留。训练输入在线强度归一化、调整到 256×256。核对实际代码的图像插值、mask 插值和点坐标分辨率。
4. 从目标二值掩膜骨架提取两组提示，骨架端点进入第一提示通道，中间点及分叉点进入第二提示通道，与原灰度图堆叠成三通道。论文的详细点筛选与编码看附录 S2 及仓库代码。报告清楚点由 GT 模拟还是人工给定。正式定量结果采用 GT 模拟提示。使用外部 DCA1 134 张（300×300）、XCAD 126 张（512×512）做零样本测试，保留相应的标注与提示配置。

## 3. 损失函数（§2.7、式 5–6）

训练目标是 Dice loss 与 Focal loss 的和，论文报告用 MONAI。对二值真值 $y$ 和预测概率 $p$，Dice 按 $1-2\sum(yp)/(\sum y+\sum p)$ 计算。Focal 按 $-\operatorname{mean}[y(1-p)^\gamma\log p+(1-y)p^\gamma\log(1-p)]$ 计算，`γ=2`（表 1）。一个前景像素的预测概率为 0.8 时，其 Focal 贡献为 `−0.2² ln(0.8)≈0.00893`。MONAI 版本、函数及参数中是否同时处理 sigmoid、是否含背景、smooth、两子项权重和 batch reduction，均从实际提交记录，避免重复 sigmoid。

## 4. 从原权重验证到论文重训（§2.8、§3.1–3.5）

| 阶段 | 运行与核对 |
| --- | --- |
| 权重验证 | 固定作者仓库提交，保存 README 发布的 ARCADE 权重哈希，权重路径为 `checkpoints/CoroSAM/CoroSAM_Final_Training.pt`。配置 `test_config.yaml`，执行 `python testing/test.py --config test_config.yaml`，保存每张图的预测、提示来源、Dice/precision/recall。单权重的结果作为独立记录。GUI 入口为 `python gui/gui_corosam.py`。 |
| 调参 | 在五折运行中比较 Adapter 及提示方案。CoroSAM 最终使用 25% convolutional bottleneck 和两张输入级空间提示图。按作者流程保存每折原图及增强映射、checkpoint 与指标。 |
| 训练 | 作者入口 `python training/train.py --config train_config.yaml`。依论文表 1 使用 AdamW、Cosine Annealing、LR `5e-4`、weight decay `1e-2`、batch 4、25 epochs。初始化和冻结按第 1 节。记录实际 Cosine Annealing 的 `T_max`、`eta_min`、调用粒度与所有优化器参数。论文未列出这些细项。 |
| 正式比较 | 按 §2.8.2，使用扩充后的 2,400 对训练图像再做最终比较，在 300 张固定 ARCADE test、DCA1 与 XCAD 上按同种提示规则评估。表 2–3 汇总五个不同初始化种子的运行。README 的单次示例将 test 路径传给 `val_path`，执行前需检查其是否用于选权重。正式实验的模型选择依据应可追溯至五折训练数据和固定训练预算。 |

论文表 2 的 ARCADE Dice 为 0.8719±0.0008。表 3 的 DCA1 与 XCAD Dice 为 0.7320±0.0050、0.8070±0.0042。论文摘要将 XCAD 概述为 0.82，复核时以表 3 的明细和实验条件为参照。现有说明核对了正文、已获取的作者 README、许可、训练入口及权重索引。实施阶段还应记录锁定的代码提交、实际配置和附录 S1/S2 对应函数。
