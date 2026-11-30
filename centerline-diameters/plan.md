# Centerline-Diameters 实施计划

**目标**是在 CLiP 胸片和半合成冠脉两条数据线上实现论文的交互分割，复核点击效率、中心线和掩膜重建。使用 PyTorch、NumPy、SciPy 和 pytest。实现入口位于 `.reproduce/centerline-diameters/`，终端命令在该目录运行。[对应 spec](spec.md)

## 验收重点

- 同一对象的图像变换、端点、33 个监督通道及距离图使用一致的坐标。端点交换能完整反转顺序。
- 后续点击确实读取上一轮三路预测。训练采点和 NoC 评测采点各有独立入口。
- 每个数据域有自己的样本、训练和结果清单。CLiP 栅格化标签和替代合成数据可以溯源。
- 原文分歧按实际选择运行并记录。比较不同读法时，只改变被比较的设定。

## 任务 1 · 数据契约与论文参数

- [ ] 建立 `pyproject.toml`、`src/centerline_diameters/`、`configs/`、`tests/`。用 `python -m pip install -e .` 确认可从子项目目录导入，记录 Python、PyTorch 和设备信息。
- [ ] 在 `data.py` 实现 `load_manifest(path)` 和 `prepare_sample(record, transform) -> Sample`。清单含 `group_id`、`image_id`、`object_id`、图像、目标及其他对象掩膜、中心线折线、两端点、标签来源。分组后统一变换到 `512×512`，保存坐标变换。分别创建 `configs/clip.yaml`、`configs/coronary.yaml` 和小样本的 `configs/smoke.yaml`。
- [ ] 先用解析变宽管与两条相邻管生成可重复样本。再接 CLiP 公开折线及参考文献 [11] 的半合成冠脉数据路线。统计与论文样本量的差异和资产缺口。CLiP 若需由折线栅格化，保存实际宽度规则。冠脉若用新生成集，保存生成版本和种子。
- [ ] 在 `README.md` 的参数对照表记下 `nmax` 的两个来源、纠正点击的掩膜内/外冲突、灰度到三通道的映射及各项未公开参数。将实验选值写入配置，保留论文出处与标签资产的可得性。
- [ ] 写 `tests/test_data.py`，核对同帧多目标、同源场景分组、非方形输入的原图坐标回映。运行 `python -m pytest -q tests/test_data.py`。验收时训练与测试的组 ID 无交集，样本能追溯到原对象。

## 任务 2 · 中心线标签与掩膜几何

- [ ] 在 `geometry.py` 实现 `build_targets(mask, polyline_xy, tips_xy)`，产出 33 个有序监督点、单像素热图、距离场及辅助掩膜。记录热图栅格舍入与端点排序。按相同坐标生成距离变换，确认半径与直径的单位。
- [ ] 实现 `decode_landmarks(logits) -> [B,33,2]`。对每点的 `H×W` 网格做 softmax 再求二维期望。实现 `restore_mask(centerline_xy, distance_map)`，沿中心线线性插值，从 3 px 邻域取最大距离值，扫可变宽笔刷并保留原图映射。
- [ ] 写 `tests/test_geometry.py`，覆盖端点倒序、10.75 px 浮点解码、变宽与触边、已知宽度直管、相邻干扰管及连通域。运行 `python -m pytest -q tests/test_geometry.py`。验收时 33 点首尾与端点一致，远离端帽的直管宽度误差 ≤1 px。

## 任务 3 · HRNet-18s、历史状态和三项损失

- [ ] 在 `model.py` 建立 HRNet-18s 及三输出分支。实现 `forward(image, click_maps, previous)`。核对 `3` 个图像通道、`4` 个点击通道、`35` 个逻辑历史通道及首轮空历史。输出必须是 `[B,33,512,512]`、`[B,1,512,512]`、`[B,1,512,512]`。记录实际使用的骨干来源、初始化、输入投影和 head 架构。
- [ ] 在 `losses.py` 实现 `compute_losses(outputs, targets)`。按点计算空间 CE，按像素计算距离图 MSE，计算辅助掩膜 Focal 与 BCE。返回三个子项及等权总损失。根据 spec 记录 Focal 的形式、内部权重和归约。
- [ ] 写 `tests/test_model_losses.py`。验收包括三路形状、CE 约 `1.386` 的手算例、距离平方误差手算、三路梯度和历史缓存跨样本隔离。固定中心线和距离图后改变辅助掩膜，几何重建应保持相同。运行 `python -m pytest -q tests/test_model_losses.py`。

## 任务 4 · 交互回放与训练循环

- [ ] 在 `clicks.py` 实现 `sample_initial_clicks(sample, rng, config)`、`sample_training_click(prediction, targets, config)` 和 `encode_clicks(clicks, shape)`。实现 Tip 1/Tip 2 随机交换、`γ=0.7`、`k=127`、正阈值 3 px、负阈值 7 px。纠正点击一次加一处。把宽度纠正候选区域做成显式的实验选项。
- [ ] 在 `train.py` 实现 `train_batch(samples, config, optimizer)`。回放从初始轮开始，随后最多 `tmax=3` 次纠正。记录损失使用轮次、反馈是否 stop-gradient 及每批实际回放，保存可恢复 checkpoint。完整配置按每域 Adam、batch 8、`500000` 步和 LR `1e-3 → 1e-4 → 1e-5`，在结束前 20、10 个 epoch 衰减。按每轮实际步数解析 LR 里程碑。
- [ ] 写 `tests/test_clicks_training.py`。用独立夹具触发正点、负点和宽度纠正的两种读法，并验证决策方向和轮次。用极短调度核对里程碑的端点语义及恢复后的 step/LR。运行以下小样本命令，取得 checkpoint、训练日志及一次可重复的过拟合回放。

  ```powershell
  python -m pytest -q tests/test_clicks_training.py
  python -m centerline_diameters.train --config configs/smoke.yaml
  ```

## 任务 5 · 推理、评测和论文对照

- [ ] 在 `infer.py` 实现连续点击推理和坐标导出。给定固定图像、点击序列和 checkpoint，导出中心线、距离图、沿线半径及直径、掩膜、原图叠图和交互记录。
- [ ] 在 `evaluate.py` 实现 RITM 风格的独立评测点击策略。保存每对象每轮的 Dice、1 px 容差 Soft Dice、双向最大 HD 和连通域，以及总点击数、追加点击数、首次达阈值和未达率。按 spec 表 1 阈值生成 NoC 表。需要复核表 1 时，记录 RITM、FocalClick、SimpleClick 的来源、初始化和共同评测口径。按表 2 对照 17/33/65 点。用 `tests/test_evaluate.py` 锁定空掩膜及 1 px 容差的计算。
- [ ] 运行全套测试和小样本闭环后，分别运行数据与设备允许的训练及评测。示例命令如下。`--checkpoint` 的路径以该轮训练日志为准。

  ```powershell
  python -m pytest -q
  python -m centerline_diameters.infer --image case.png --clicks clicks.json --checkpoint outputs/smoke/model.pt --out outputs/case
  python -m centerline_diameters.train --config configs/clip.yaml
  python -m centerline_diameters.evaluate --config configs/clip.yaml --checkpoint outputs/clip/model.pt
  python -m centerline_diameters.train --config configs/coronary.yaml
  python -m centerline_diameters.evaluate --config configs/coronary.yaml --checkpoint outputs/coronary/model.pt
  ```

- [ ] 在 `results-summary.md` 交付两域的实际运行命令、解析配置、训练预算、样本清单摘要、逐轮曲线和失败率。标明用到的原始资产及代理标签。受资产或算力限制的项目逐项注明实跑范围。
