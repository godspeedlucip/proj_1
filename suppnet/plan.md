# SuPP-Net 实施计划

**目标**是实现冠脉造影中的控制点定位、FMM/CPR 拉直、SuPP-Net 双边界预测和原图逆变换，并分别验证定位与亚像素分割。使用 PyTorch、NumPy、SciPy 和 pytest。实现入口位于 `.reproduce/suppnet/`，终端命令在该目录运行。[对应 spec](spec.md)

## 验收重点

- 先用解析真值验证 FMM 路径、CPR 坐标、裁块和拼接。几何误差可独立于网络误差检查。
- LL 输出两张热图。SS 在 `96×63` 上监督四级前景与四级双边界输出。浮点轮廓保留到原图坐标。
- LL 和 SS 独立训练。模式 `manual`、`auto`、`oracle` 各有对应的控制点来源，原始 SS 临床集和代理数据的可得性写入结果。

## 任务 1 · 分组、坐标与训练输入

- [ ] 建立 `pyproject.toml`、`src/suppnet/`、`configs/`、`tests/`，运行 `python -m pip install -e .`。设 `configs/ll.yaml`、`configs/ss.yaml` 保存论文设置，`configs/proxy.yaml` 保存可获取的数据与小样本运行选项。
- [ ] 在 `data.py` 实现 `load_manifest(path)` 和 `validate_groups(records)`。保存原图、病例/序列/帧/血管 ID、物理标定、控制点和浮点边界。LL 与 SS 病例无交集，各自先按血管级 8:2 划分再增强或裁块，记录原组与派生样本关系。
- [ ] 准备解析直管、弯管、狭窄、相邻分支和触边病例。接入 ARCADE SYNTAX 单分支作为真实图像代理并保存标注来源。由真值推导的控制点标 `oracle`。在 `tests/test_data.py` 核对划分、原始与派生组 ID、标注和像素单位。运行 `python -m pytest -q tests/test_data.py`。
- [ ] 在子项目 `README.md` 记录待核项及对应实验选值，至少覆盖 FMM 速度图、裁块冲突、峰值距离坐标系、Inception 分支、软概率归一化、式 5/7/8 与实际调度调用。若取得附录或作者配置，更新依据及相关步骤。

## 任务 2 · FMM、拉直 CPR、裁块与逆变换

- [ ] 在 `centerline.py` 实现 `trace_centerline(image, controls, cfg)`。依序穿越主血管端点和有效中间控制点，分段求 FMM 到达时间、负梯度回溯和拼接。记录所用速度图及坐标，给跳支、不可达和无效控制点留下失败信息。
- [ ] 在 `geometry.py` 实现 `build_cpr(centerline_xy, cfg) -> StripMap`。构建长轴为行、法向为列的 `[L,63]` 采样坐标，法向范围为 `−31…31`。原图、标签和逆映射共用采样矩阵与有效区。
- [ ] 在 `patches.py` 实现 `plan_patches(length, lesions, cfg)`。普通段使用 `96×63` 和半重叠。按图 3 实现局灶、管状、弥漫窗口，保存起止行、触发规则、首尾与不可行区间。整条带拼接按每侧轮廓坐标取重叠区均值，再沿法向插值回原图。
- [ ] 建立 `tests/test_geometry_patches.py`。测试局灶 `[60,84)` 的 `[0,96)`、`[48,144)`；管状 `[80,140)` 的 `[44,140)`、`[80,176)`，另覆盖恰好 48/96、短条带、两处病变、触边和路径跳支。运行 `python -m pytest -q tests/test_geometry_patches.py`。解析有效位置的往返最大误差须 ≤0.25 px。

## 任务 3 · LL 数据处理、两栈 Hourglass 和训练

- [ ] 在 `landmarks.py` 实现 `build_ll_targets(points, resize_transform)` 和 `StackedHourglass.forward(image)`。训练图缩放到 `256×256`，按 `σ=5` 生成主血管与病变两张高斯热图。每栈通道 `32/64/128/256`，最终输出 `[B,2,256,256]`。实现式 1 的权重图，峰内 15 px 权重 1，外部 0.7。
- [ ] 实现 `decode_landmarks(heatmaps, transform, cfg)`。按响应阈值 0.2、主血管/病变距离阈值 150/10 px 解码。保存阈值所在坐标系。验证主血管奇数峰进入人工校正，病变奇数峰可进路径但不触发病变分型裁块。
- [ ] 在 `train.py` 接入 `--stage ll`。用 Adam、batch 2、100 epochs、初始 LR `1e-2`，每 10 个完整 epoch 后乘 0.9，保存独立 checkpoint。`tests/test_landmarks.py` 验证式 1 的手算例 `0.0225`、峰顺序、无病变帧和前 3 段 LR `0.010/0.009/0.0081`。运行 `python -m pytest -q tests/test_landmarks.py`，再用 `python -m suppnet.train --stage ll --config configs/proxy.yaml` 检查训练入口。

## 任务 4 · SS 数据、双解码器和四路损失

- [ ] 在 `data.py` 接上 SS 裁块，在 `augment.py` 实现 `augment_centerline(record, rng)`。每份训练样本先把浮点标签逆映射回原图，在中心线上等距选 4 点，各沿随机 ±x/±y 偏移 5 px，再重建、新建 CPR、重投影标签和重新裁块。保存原样本 ID 与随机方向，核对增强来源和训练 patch 数的变化。
- [ ] 在 `model.py` 实现带 Inception 和 Attention Gate 的 AttentIonUNet 主干以及 Pixel、Subpixel Decoder。骨干四尺度 `512/256/128/64`，两路各输出 4 级。核对每级的 `[B,1,96,63]` 与 `[B,2,96,63]`，保存横断 63 列的对齐方式。
- [ ] 在 `labels.py` 与 `decode.py` 实现前景区间填充、`r=2` 的左右概率标签及逐行 soft-argmax。检查 `30.25 px` 样本的支持、概率和与解码值，覆盖整数坐标、边界截断和不合法交叉。
- [ ] 在 `losses.py` 实现 `compute_ss_losses(pixel_outputs, boundary_outputs, targets, cfg)`。按四尺度与两边界类别执行相应归约，总损失为 `0.9 CE + 0.1 Dice + 2.0 GaussianFocal + 1.0 SmoothL1`，Focal 指数 `β=2, γ=4`。把式 7 的两个可行读法及实际选择写入配置与结果。
- [ ] 在 `train.py` 接上 `--stage ss`。按 SGD、batch 10、160 epochs、LR `1e-4` 到 `1e-6`、多项式指数 0.9 运行，记录衰减实现与粒度。`python -m pytest -q tests/test_ss.py` 核对四级双头、损失分项的数值与梯度、±0.25/0.5/0.75 px 解码、增强和 LR。用 `python -m suppnet.train --stage ss --config configs/proxy.yaml` 检查小样本过拟合并保存独立 SS checkpoint。

## 任务 5 · 串联、消融与结果

- [ ] 在 `infer.py` 接通 `manual`、`auto`、`oracle`。自动模式读取 LL 权重，SS 模式共享同一分割模型和 CPR。导出原图 `left/right/centerline` 浮点坐标、有效行、宽度、覆盖范围、异常原因、掩膜和叠图。保证预测过程中 `auto` 不读取用于评测的 GT 控制点。
- [ ] 在 `evaluate.py` 分 LL/SS 和提示来源保存逐样本及汇总结果。LL 对 M-P、M-D、L-P、L-D 计算 PCK、匹配点 MAE 和丢失率。PCK 使用严格小于 3 mm 的物理距离。SS 报 patch 及整条带左右 MSE、最大 Hausdorff 和有效率，有标定和参考管径时计算 DS 误差。标明各指标的距离单位、分母与匹配规则。
- [ ] 按原文表 5、6、8 运行所需消融。对照 Pixel Decoder 和两类融合，比较 `r=1/2/3/4`。裁块开关使用同批 GT 病变 P/D，重新裁块并重训，其余配置一致。把实际数据来源、未获得的临床标注和可执行的实验范围写入 `results-summary.md`。
- [ ] 在合成与可用的真实代理病例运行全套验收。命令中的模型路径以实际 checkpoint 为准。确认几何闭环、两阶段各自训练、原图浮点推理和评测均有产物。

  ```powershell
  python -m pytest -q
  python -m suppnet.train --stage ll --config configs/ll.yaml
  python -m suppnet.train --stage ss --config configs/ss.yaml
  python -m suppnet.infer --mode manual --image case.png --controls controls.json --checkpoint outputs/ss/model.pt --out outputs/case
  python -m suppnet.evaluate --config configs/proxy.yaml --checkpoint outputs/ss/model.pt
  ```
