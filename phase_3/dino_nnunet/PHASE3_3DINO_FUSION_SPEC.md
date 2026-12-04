# Phase 3 实现规格 · nnU-Net + 3DINO 三维支架分割

**目标**　在现有 Phase 3 训练和推理入口中，以冻结的 3DINO-ViT 和可训练的三维 ViT-Adapter 替换 Swin UNETR 先验。nnU-Net 负责细杆轮廓重建，3DINO 分支在一条 1/4 分辨率跳连上补充体块内的结构信息。要验证的问题是，这条支路能否减少有限角条纹引起的假阳性，并提高细杆召回。

**状态**　2026-12-02 修订稿。融合算子以本文第 2 节为准，取代本地早期研究方案中的双投影和可学习残差系数。3DINO 预设、配置字段和整网验收项均为待实现约定，接入位置是 `phase_3/dino_nnunet` 下的 nnU-Net v2 分支。[早期研究方案](./3DINO与nnUNet三维支架分割方案.md) · [现有 Phase 3 训练说明](PHASE3_README.md)

## 1. 输入、输出与监督

目标数据流为 **三视角预测二值支架掩膜 → 同一几何下的浮点 FDK 体 → 三维前景概率与二值分割**。每例保留上游模型、阈值、视角、重建参数、空间仿射和数据来源。标签语义沿用该次 manifest 的 `stent_struts` 或 `stent_and_markers`，分开报告。投影一致性损失启用时，从三维标签在 canonical patch 上构造监督投影。无标签推理只需一个 FDK NIfTI。

| 现有接口 | 首版约定 |
|---|---|
| 网络输入 | `data[B,2,D,H,W]` 为同一 FDK 的两个强度视图。`data[:,0:1]` 为整例 z-score，送入 CNN。`data[:,1:2]` 按训练折等组采样拟合的 0.5、99.5 百分位线性缩放并裁至 [0,1]，送入 3DINO。沿用 `make_views`，推理读取训练时的统计量。 |
| 空间配准 | 两视图和标签共用轴顺序、affine、裁块原点、padding 与镜像增强。一次采样后分支取通道。禁止按支路独立裁块、改变视野，或把 FDK 再次二值化。 |
| 监督输出 | 背景 0、前景 1、ignore 2。输出双类 logits。深监督开启时按全分辨率在前返回四级列表；关闭时返回一个 `[B,2,D,H,W]` 张量。管状细化启用时只处理全分辨率输出。 |

正式比较共用 manifest、物理来源分组、划分、标签定义及原始 FDK 缓存。训练集的上游掩膜优先采用折外预测，验证和测试排除对应病例参与上游训练、阈值校准或选择。仓库的采集消融来自**理想射线积分 FDK**，应标为单独队列。若仅取得这组数据，可以完成联调和组内比较；预测掩膜链路的效果留待相应数据验证。[数据转换](nnunetv2/phase3/data_conversion.py) · [采集消融的数据来源](ACQUISITION_ABLATION.md)

## 2. 唯一融合点与张量契约

Phase 3 只将三维适配器的第二个空间输出 `f2 = outputs[1]` 注入解码器的 1/4 跳连。3DINO 原文冻结三维 ViT，用分割监督训练三维适配器。DINO-3DRA 将逐切片的二维 DINOv3 特征经 Room-Lite 整合后，在 64³ 输入的 64³、32³、16³ 三处跳连应用式（2）。本项目直接使用已有体空间结构的 `f2`，省去逐切片提取和 Room-Lite。1/4 尺度有上述论文先例，仅选择这一层是本项目的实验设计。原 Swin 的 1/4、1/8 及可选 1/16 瓶颈融合保留作对照。[3DINO 分割方法](https://pmc.ncbi.nlm.nih.gov/articles/PMC12594808/) · [DINO-3DRA 方法与式（2）](https://papers.miccai.org/miccai-2026/paper/2993_paper.pdf#page=3) · [现有网络与解码循环](nnunetv2/phase3/network.py)

二维 TOF-MRA 血管分割研究也给出了保留 nnU-Net 并融合外部特征的实例。其中 MedSAM2 在 E3、E7 两级接入，MedSAM 在 E7 接入。本项目三维融合算子的依据为 DINO-3DRA；支架上的收益由第 5 节的配对实验检验。[MedSAM/MedSAM2 论文图 5](https://www.mdpi.com/2313-433X/11/6/202)

| 张量 | 空间步长 | 128³ 体块，含 batch 维 B | 192³ 体块，含 batch 维 B |
|---|---|---|---|
| CNN 跳连 `S` | 4 | B × 128 × 32³ | B × 128 × 48³ |
| 3DINO 原生 patch token，移除 CLS 后的空间排列 | 16 | B × 1024 × 8³ | B × 1024 × 12³ |
| 适配器空间特征 `f2` | 4 | B × 1024 × 32³ | B × 1024 × 48³ |
| 拼接特征 `[S, GN_ext(f2)]` | 4 | B × 1152 × 32³ | B × 1152 × 48³ |
| 残差 `R`、更新后的跳连 `S′` | 4 | B × 128 × 32³ | B × 128 × 48³ |

表中 128 通道来自当前五级 plans 的 `features_per_stage=[32,64,128,256,320]`。实现按各轴累计 stride 查找唯一的 `(4,4,4)` 非瓶颈跳连，从 plans 取该级通道 C。当前对应 `skips[2]`。ViT 采用官方单通道 `vit_large_3d`、16³ patch embedding、24 个 block 和 1024 维特征。位置编码按官方高分辨率配置的预训练网格做三线性插值到本次 token 网格，保留独立 CLS。CLS 只参与 ViT 计算，分割分支消费空间特征。适配器由卷积空间分支和四组 ViT 交互产生 `f2`，原生 token 与 `f2` 的分辨率见上表。[上游模型构造示例](https://github.com/AICONSlab/3DINO/blob/85bd4435c1b2ada41cd34cd15cad17c4d3c88d89/notebooks/basic_model_use.ipynb) · [三维 ViT-Adapter](https://github.com/AICONSlab/3DINO/blob/85bd4435c1b2ada41cd34cd15cad17c4d3c88d89/dinov2/eval/segmentation_3d/vit_adapter.py)

**校准残差融合 · DINO-3DRA 式（2）**　令 `S` 为 C 通道跳连，`f2` 为 E 通道的三维空间特征。先对 `f2` 做单组 GroupNorm，保留其 E 个通道。依次拼接主干与外部特征后，用一个无偏置 1×1×1 卷积从 C+E 投影到 C，再做单组 GroupNorm、GELU，逐元素加回原始 `S`。残差系数固定为 1，直接用加法表达。两次 GroupNorm 各自学习仿射参数，均在每个样本的全部通道和空间位置上归一化。作者代码对应 `FeatureFuser3D(fusion_mode="concat_cal", dino_norm="layer", gate=False)` 路径。[论文式（2）](https://papers.miccai.org/miccai-2026/paper/2993_paper.pdf#page=3) · [作者融合模块](https://github.com/JiayangDS/Dino3DRA/blob/main/dino_3dra_net.py#L180-L291)

```text
R  = GELU(GN_out(W(concat_channels(S, GN_ext(f2)))))
S′ = S + R
```

模块构建时注册 `gn_ext = GroupNorm(1, E)`、`mix = Conv3d(C+E, C, 1, bias=False)` 和 `gn_out = GroupNorm(1, C)`。两次归一化均取 `eps=1e-5, affine=True`，GELU 采用 PyTorch 默认精确形式。以下是一次前向的融合部分。

```python
assert skip.shape[0] == f2.shape[0] and skip.shape[2:] == f2.shape[2:]
external = self.gn_ext(f2)
joined = torch.cat((skip, external), dim=1)
residual = F.gelu(self.gn_out(self.mix(joined)))
skips[fusion_stage] = skip + residual
```

编码器先完成全部跳连。仅在解码器使用该级跳连时把 S 换成 S′，再与上采样的解码特征拼接。更深的 CNN 编码级继续使用原特征。首版沿用 Phase 3 现有每轴至少 32 且为 32 倍数的体块约束。非立方体也逐轴断言 token 数、`f2` 和跳连的空间形状，检查 D/H/W 索引对应。同网格直接拼接；找不到目标层或尺寸有偏差时报告 plans、层号及两侧形状并终止。禁止用任意 resize 掩盖轴序或裁块错位。[计划生成与校验](nnunetv2/phase3/planning.py)

**适配器内部的坐标顺序**　五维 `grid_sample` 读取 `[B,C,D,H,W]`，采样向量依次表示 `(W,H,D)` 三轴。锁定版上游按存储轴 `(D,H,W)` 解读时，传给采样核的分量顺序是 `(H,D,W)`。项目侧在可变形注意力的采样边界将最终归一化坐标的分量重排为 `[..., [2,0,1]]`，统一覆盖 injector 和 extractor；若项目采样模块直接按 `(W,H,D)` 生成参考点与归一化偏移，只转换一次。保持值张量与 token 的展平顺序。C、D 共用此采样约定，编号写入 plans 和 checkpoint。[上游采样实现](https://github.com/AICONSlab/3DINO/blob/85bd4435c1b2ada41cd34cd15cad17c4d3c88d89/dinov2/eval/segmentation_3d/adapter_modules.py#L145-L175) · [PyTorch 采样坐标](https://docs.pytorch.org/docs/2.9/generated/torch.nn.functional.grid_sample.html)

单测将某级值设为 `V[d,h,w]=100d+10h+w`，形状取 `3×5×7`。零偏移、单层单点、单位投影和权重时，采样应复现全体格点；再逐轴施加一个体素偏移，检查内部点的结果分别增加 100、10、1。本次 CPU 最小算例中，标记点 `(1,3,5)` 的期望值为 135，原分量顺序得到 210.11，重排后得到 135。此算例验证采样约定；整网还需通过第 6 节的正式体块测试。

## 3. 训练状态与权重

| 部件 | 训练模式与更新 |
|---|---|
| 3DINO-ViT | 载入官方 ViT 权重后 `requires_grad_(False)`，每次 `model.train()` 后仍为 `eval()`，优化器排除全部 ViT 参数。随机冻结对照执行同样逻辑。 |
| 三维 ViT-Adapter | 采用上游 `ViTAdapter(vit_model, input_channels=1)`，首版固定作者提交 `85bd443`，构造参数采用该提交的默认值。空间分支及交互层从固定种子初始化，适配器随整网切换 train/eval。保留经过冻结 block 回到可训练交互层的计算图，只消费返回列表中的 `f2`。 |
| CNN、融合层、管状细化 | CNN 与融合层参加训练；管状细化按实验配置启用。沿用项目的命名随机种子，分开初始化 CNN、ViT、适配器与融合层，保证配对实验的公共参数有相同起点。 |

现有 `Phase3Network.train()` 会对整个 `prior` 调用 `eval()`；3DINO 路径须把这一操作限定于 `vit_model`。同理，不能用 `no_grad()`、`inference_mode()` 或 `detach()` 包住适配器训练前向。无需让每个只通向弃用输出的参数都有梯度，检查从 `f2` 回到空间分支和交互层的有效路径。[上游交互层](https://github.com/AICONSlab/3DINO/blob/85bd4435c1b2ada41cd34cd15cad17c4d3c88d89/dinov2/eval/segmentation_3d/adapter_modules.py)

现有 Trainer 在 AMP 梯度溢出时用降低后的 scale 重试同一批。3DINO 适配器含 SyncBatchNorm 和 DropPath；首次前向前保存会变化的归一化 buffers 与 CPU/CUDA RNG 状态，重试前恢复这两项，保留 GradScaler 已降低的值。验收时注入一次溢出，确认一次成功更新只推进一次 BN 统计和一次随机掩码序列。[混合精度训练步骤](nnunetv2/training/nnUNetTrainer/phase3/nnUNetTrainerPhase3.py)

**新训练**　从已获访问权限的本地 `3dino_vit_weights.pth` 准备独立 artifact。记录发布仓库及 revision、所用代码 commit、架构、checkpoint 容器与键映射版本、字节数、SHA-256。按该版本官方 checkpoint 结构映射到 ViT，校验全部目标参数、shape 及有限值；仅允许明列的非主干头键，输出覆盖率和丢弃清单。缺权重、散列不符、映射有歧义或主干覆盖率小于 100% 均在首个训练步之前失败。单独记录适配器初始化种子。官方权重受访问条款约束，工程 wrapper 引用单独安装的上游实现。[官方权重与条款](https://huggingface.co/AICONSlab/3DINO-ViT/tree/main)

**续训与预测**　checkpoint 包含冻结 ViT、适配器的参数和归一化 buffers、CNN、融合卷积和两层 GroupNorm 的仿射参数，以及现有 Trainer 的恢复状态和初始化报告。从 checkpoint 重建网络后严格加载；续训和预测都能在预训练文件移走、网络断开的条件下运行。禁止跨先验类型或跨 plans 摘要续训。[权重导入](nnunetv2/phase3/prior_weights.py) · [恢复状态](nnunetv2/phase3/checkpointing.py)

## 4. 配置迁移与执行入口

首版在 `nnunetv2.phase3.cli` 和 `nnUNetTrainerPhase3` 落地。旧 `phase3_nnunet_experiment_v1` 的解析、序列化摘要、模型目录与 `swin/full/full_gdl` 的含义按原版本读写。新增 v2 配置，以 `prior.kind` 选择无先验（`none`）、`swin` 或 `3dino`，以 `prior.init` 记录 `none`、`random` 或 `ssl`。新增 `dino`（仅先验）、`dino_full_gdl`（全方案）、`dino_random_full_gdl`（全方案随机冻结对照）等显式预设。新方案的主预设为 `dino_full_gdl`。保留旧名称用于复现和对照。

| 接入位置（相对 `phase_3/dino_nnunet`） | 实现约定 |
|---|---|
| `configs/phase3/`、`nnunetv2/phase3/{config,planning}.py` | 3DINO 主预设使用 `prior.feature=f2`、`fusion.mode=dino3dra_eq2`、目标步长 4。该模式只启用一个融合点，校验器拒绝 `alpha_init`、残差门控和前置通道投影。D-cat 消融显式选择 `concat`。将融合模式、目标步长、先验类型、强度视图和适配器参数写入摘要。原设计标识 `quarter_residual` 不映射到式（2），避免将不同算子的 checkpoint 混用。v1 按其原始配置解析。 |
| `nnunetv2/phase3/{network,fusion}.py` 与新增 `dino_prior.py` | 按所选模式构造一个跳连融合模块。保留 `set_deep_supervision`、`_postprocess_final` 与 `fusion_telemetry` 接口。式（2）记录跳连范数、残差范数、二者之比（分母加 ε）、融合参数梯度和峰值显存。单位残差系数无需注册参数、buffer 或优化器状态。 |
| `nnunetv2/phase3/{prior_weights,launch,cli,runtime}.py` 与 Phase 3 Trainer | 将新训练的 artifact 检查、初始化和依赖探测按先验类型分派。新增 `prepare-prior --kind 3dino --weights ...`，使用带类型的 artifact；旧 v1 artifact 仅对应 Swin。只有新 SSL 运行需要外部权重，random 组禁止传入。未选择 3DINO 的实验应可在未安装该可选依赖的环境中运行。 |
| `nnunetv2/phase3/{checkpointing,inference}.py` | 新 checkpoint 记录先验身份、配置及数据摘要、权重来源和统计量。模型目录通过 plans 重建正确分支。保持旧 checkpoint 的预测与断点恢复。原生 Trainer 对照工具 `native_baseline.py` 若未适配 v2，入口应显式拒绝 v2 并指向上述主 CLI。 |

**拟实现后的命令**　下例从 `phase_3/dino_nnunet` 执行。尖括号表示本次数据路径或未占用的 dataset ID。正式实验可把 `dino_full_gdl` 换成基于该预设、写入同一采样与训练预算的 resolved JSON，`prepare` 与 `train` 使用同一份。checkpoint 的 `--model-dir` 指包含 `plans.json` 和 `fold_0/` 的目录。

```bash
python -m nnunetv2.phase3.cli prepare-prior --kind 3dino --weights "<weights>/3dino_vit_weights.pth" --output "<run>/prior.json"
python -m nnunetv2.phase3.cli prepare --manifest "<data>/manifest.json" --splits "<data>/splits.json" --source-fold 0 --dataset-id "<id>" --config dino_full_gdl --output "<run>/prepared"
python -m nnunetv2.phase3.cli train --prepared "<run>/prepared/prepared.json" --config dino_full_gdl --prior-artifact "<run>/prior.json" --device cuda
python -m nnunetv2.phase3.cli predict --model-dir "<model-dir>" --mode external --image "<case>.nii.gz" --output "<run>/prediction"
```

## 5. 训练和对照设计

主实验沿用全方案的管状细化、四级深监督权重 `[4/7,2/7,1/7,0]`、GDL+BCE 与权重 0.1 的标签投影损失。单纯 nnU-Net 锚点另列。各组固定同一训练集、主干初始化、前景采样、SGD 与 Poly 学习率、有效 batch、更新次数及模型选择规则。以采集消融配置为比较对象时，目标预算为 192³、batch 2、前景采样 0.9、250 次更新/轮 × 70 轮；其他队列以事先冻结的 resolved plans 为准。仓库预设中的 128³ 是默认示例值。[全方案预设](configs/phase3/full_gdl.json) · [采集消融预算](ACQUISITION_ABLATION.md)

| 组 | 先验与融合 | 可回答的问题 |
|---|---|---|
| A | 无先验，保留与 D 相同的管状细化、监督和训练预算 | D−A 衡量增加整条辅助路径的收益。另报普通 nnU-Net 作参考，并注明其训练配方。 |
| B | 冻结预训练 Swin，只取 1/4 特征（当前 `prior[1]`，E=96）。与 D 同用式（2），融合卷积为 224→128，输出尺度及通道数一致。 | D−B 比较同一融合位置、同一算子下的两种先验分支。记录 E 的差异及对应参数量。 |
| C | 随机冻结 3DINO-ViT + 可训练适配器 + 1/4 融合 | C、D 共享适配器和融合层初值。D−C 衡量预训练权重的贡献。 |
| D | 预训练冻结 3DINO-ViT + 可训练适配器 + 1/4 式（2）融合，卷积为 1152→128 | 本次替换的主方案。 |
| D-cat | 同 D 的 ViT、适配器、融合位置和训练预算。采用作者 `concat` 路径：原始 S 与 f2 拼接后，经同尺寸无偏置卷积、输出 GroupNorm 和 GELU，直接作为新跳连。 | D−D-cat 检验外部特征归一化与残差相加合用的收益。两组共享卷积和输出 GroupNorm 的起始参数。 |
| E | 原 Swin 多尺度全方案（两条跳连与瓶颈） | D−E 直接回答替换旧方案是否值得。既有成绩仅在数据、配方和推理设置一致时纳入配对比较。 |

D-cat 对应作者代码中的 `fusion_mode="concat", dino_norm="none", calibrated=False, gate=False`。DINO-3DRA 表 4 的动脉瘤 Dice 从完整模型的 0.758 降至去掉校准融合后的 0.492，比较发生在作者的 3DRA 队列。本项目按相同病例配对报告 D 与 D-cat 的 Dice、骨架召回和假阳性体积，区分条纹抑制与细杆漏检。[论文表 4](https://papers.miccai.org/miccai-2026/paper/2993_paper.pdf#page=7) · [作者的拼接与残差两条路径](https://github.com/JiayangDS/Dino3DRA/blob/main/dino_3dra_net.py#L180-L291)

权重和输入匹配后先跑两次真实更新，记录整步峰值显存。上游适配器即使只取 `f2` 也会构造 `f1` 等输出；192³ 时，仅 `[1,1024,96,96,96]` 的 FP16 特征就约占 1.69 GiB。正式 batch/patch 需在目标硬件上实测。若超预算，先测 AMP 和适配器的激活检查点，再让所有配对组使用同一可运行的 batch/patch 并重做 plans。调整后的结果单列，记录每步秒数、每例推理时间与峰值显存。

## 6. 验收与替换判据

| 验收项 | 通过条件 |
|---|---|
| 结构与空间 | 固定种子核验上表两种尺寸的理论契约；CPU 小张量测融合，GPU 用真实适配器跑可容纳的正式 patch。用边长互异且满足约束的体块和带坐标的标记检查裁块、镜像、轴序与 stride-4 格点。禁止多注册旧融合层。 |
| 公式与加法系数 | 取 C≠E 的非立方张量，复制参数，以独立算式计算 `R_ref`。FP32 下要求 `S′−S` 与非零 `R_ref` 逐元素相符（`atol=1e-5, rtol=1e-4`）。核对卷积权重为 `[C,C+E,1,1,1]`，两层 GroupNorm 分别为 E、C 通道，优化器和 state dict 均无残差系数或门控参数。D-cat 的输出另与其拼接路径核对。 |
| 恒等与梯度 | 仅在测试副本中把输出 GroupNorm 的仿射权重和偏置同时置零，使 R 精确为零。在 eval 模式下，复制同一 CNN 和管状头的 D 与 A 各级 logits 应在上述容差内一致。用正常初始化的独立副本对含前景体块反传，CNN、融合卷积、两层 GroupNorm、适配器空间路径及交互层分别有有限非零梯度。冻结 ViT 的梯度为空，更新后参数逐项相同。 |
| 权重与兼容 | 真实官方 artifact 完整匹配；错误类型、缺失 ViT block、SHA 不匹配分别触发失败。相同种子下 C/D 的适配器和 CNN 初值一致。旧 Swin v1 能复现相同配置摘要、恢复并预测。 |
| 训练到推理 | 在小样本上确认损失可下降并检查标签对齐，再使用正式 patch/batch 的 smoke plans（每轮 2 次更新，共 4 次），首轮结束保存 latest 并停止，按相同 plans 续训至第 4 步，再完成整例 FDK 滑窗预测。重复加载同一 checkpoint 后，同一设备 FP32 概率在上述容差内一致，输出 mask 及概率图恢复原始 shape、spacing、affine。 |
| 配对比较 | 各组均按验证集 `validation_group_dice` 选 checkpoint。冻结阈值与后处理后评估完整测试体；沿用 Gaussian 滑窗、步长比例 0.5、无镜像、前景概率 > 0.5。保存按病例配对的差值、按物理来源组等权的汇总、失败例数和成本。 |

**决定是否替换**　工程通过以接口、梯度、兼容与整例推理验收为准。研究主指标为组等权 Dice，细杆连续性用骨架召回和精确率评估，同时报告假阳性体积（mm³）、已有骨架距离（mm）及新增表面 HD95（mm）。骨架指标在原始物理网格上计算，从 GT 骨架到预测骨架、从预测骨架到 GT 骨架分别计算容差内的点占比，对应召回和精确率。首版容差取预先登记的标称杆件半径（mm）；若无标称值，统一取研究队列预先登记的最大轴向体素间距（mm），记录实际数值。HD95 取两个方向的表面最近距离第 95 百分位中的较大者。空预测遇到非空标签时计为漏检，未定义的距离单列。D 相对 E 的配对 Dice 与骨架召回提高、假阳性体积未增加且满足实测资源预算时，采用 D 为新的全方案。D 对 C 的结果另外决定能否将收益归因于预训练。独立病例很少时逐组列原始值，结论限定在已测队列。[现有指标和分组汇总](nnunetv2/phase3/evaluation.py)

若需解释辅助特征是否学会定位细杆，在 C、D 训练结束后冻结整网，仅在 `f2` 上各训一个 1×1×1 线性探针，以同网格 4³ 最大池化标签为粗监督。按病例报告粗网格 AP，并在相同切面上对照 FDK、GT、两组热图及最终分割；该探针独立于主训练损失。
