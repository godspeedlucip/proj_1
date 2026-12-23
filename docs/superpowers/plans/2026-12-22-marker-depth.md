# Marker 深度回归 Implementation Plan

> **For agentic workers:** Use superpowers:executing-plans or superpowers:subagent-driven-development to implement this plan task by task. Steps use checkbox syntax for tracking.

**Goal**　在 regression_unet_2 内交付完整 nnU-Net v2 和可独立运行的全图双点引导残差回归。
**Architecture**　本地 nnU-Net 生成两个 2D PlainConvUNet。双点坐标场调制各级图像特征，初值与有符号残差相加，只有训练保留辅助头。
**Tech Stack**　Python 3.10、PyTorch 2.3、nnU-Net 2.6.2、dynamic-network-architectures 0.4.4、NumPy、tifffile。
**Spec**　[原设计](../specs/2026-12-21-marker-guided-residual-depth-design.md)。2026-12-22 用户更新覆盖其中自动点路径，配对实验和主比较均用 400_6 真值坐标，省去检测器。历史对照切换到 geometry 真值点组。

## Global Constraints

仅写新目录和独立实验输出。1056 × 1056，单位 mm，含两端标记，单通道。858/8580 张每轮，66 步，80 轮，每十轮保存，不验证，固定 EMA。E/F 优先，采用 4101、4102、4103。不得混入旧 ROI 或训练数据。

## Review Focus

1. 导入环境中另一份 nnU-Net 会导致版本漂移，校验文件来源。
2. 点交换、越界、非法值和翻转必须保留几何等价性或安全降级。
3. 同一视角在两份清单中的编号和位置须逐一对应，禁止误用旧投影的点。
4. 微批不能整除 13 时与续训后采样和权重更新均要保持一致。
5. 回归不裁剪峰值，评估不得让背景淹没主体误差。

---

### Task 1: 完整框架和网络
Files: nnUNet/、marker_depth/{prior,network,losses}.py、tests/test_model.py、launch.py
- [x] 写测试验证本地导入、编码阶段尺寸、门控、辅助头隔离、空点、初始残差、损失梯度。先用 launch.py test 观察缺失接口。
- [x] 从原始提交提取 nnU-Net 和依赖网络源文件，保留许可证。实现 geometry(points,h,w)、DepthNet(arm).forward(image,points) 和 objective(outputs,target,arm)。
- [x] 运行模型测试，要求推理形状 [B,1,H,W]、初始化恒等和点交换不变。按路径保存更改。

### Task 2: 数据和训练
Files: marker_depth/{data,train,cli}.py、tests/test_training.py
- [x] 写清单错配、翻转、80 轮配对、断点续训测试。运行并确认缺少模块。
- [x] 实现 audit / prepare 和按需读取，接口每样本返回 image, points, depth。实现 run、draw(seed,epoch)、分组排队、优化器、EMA、原子检查点和严格恢复。
- [x] 检查真实数据，运行 CPU 测试和 GPU 短训练并重载，核对采样哈希。按路径保存更改。

### Task 3: 推理、统计和交付
Files: marker_depth/{evaluate,report}.py、tests/test_evaluation.py、README.md
- [x] 写单图和分组统计测试。运行并确认缺少模块。
- [x] 实现 predict、evaluate、diagnostics、summarize 和 verify。独立检查点加显式点或清单真值，输出 depth_mm.tif。按人累加充分统计量，配对重采样。
- [x] 运行全部测试、真实单图推理和文件检查，列出已执行与未执行的长实验，按路径保存更改。
