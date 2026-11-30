# CoroSAM 配置与源码审计

以下路径和行号均指 [锁定提交](https://github.com/mife-git/corosam/tree/a4cb222dcebb3b0750658494a3ad5b6c01068434)。

| 项目 | 实际行为 |
| --- | --- |
| 灰度与提示 | `datasets/datasets.py:78–150` 对 GT 闭运算、骨架化、修剪，取端点/边缘端点及分叉，缺分叉时以骨架段中心补点。194–221 在两个通道编码 4×4 点块。334–350 灰度线性、掩膜最近邻 resize 到 256²；431–433 堆叠灰度、端点、分叉/替代点。测试不传原 SAM 的 points/boxes。 |
| TinyViT | `models/medsam/medsam.py:40–60` 定义骨干。 `models/medsam/tiny_vit.py:364–366,407–418` 为同一 block 创建和调用 Space_Adapter / MLP_Adapter。卷积适配器用 3×3 卷积与转置卷积，channel_reduction=0.25。 |
| 部署权重 | `training/train_utils.py:19–24` 可读 `model` 和裸权重；本项目额外读取发布权重并以 strict=True 验证，25 epoch 的发布 checkpoint 严格加载成功。LiteMedSAM 基础加载的 120 个缺失键均为 adapter 键，有 81 个意外键。 |
| 冻结与计数 | `training/train_utils.py:25–31` 冻结原编码器非 Adapter 部分后，默认重新启用 neck；prompt/mask decoder 保持可训练。实测总 **13,323,876**、可训练 **8,269,904**；编码器 **4,205,344**、Mask Decoder **4,058,340**、Prompt Encoder **6,220** 可训练。论文 4.21M 接近编码器可训练小计，不等于所取代码的总可训练参数。原优化器接收全部参数，冻结权重不产生梯度。 |
| 损失 | `training/train.py:229` 为 `DiceFocalLoss(sigmoid=True, alpha=None)`。当前 MONAI 默认 gamma=2、mean reduction、Dice/Focal 各 1，输入 logits，代码未另加 sigmoid 到求损失前。阈值化仅用于输出指标。 |
| 优化 | `training/train.py:223–225,298–309`：AdamW, LR 5e-4、WD 0.01；CosineAnnealingLR 的 T_max=epochs、eta_min=1e-6，每 epoch 一次。原配置 25 epochs、batch 4、训练点扰动 5 px，测试配置为 0。 |
| Test 和 val | `training/train.py:240–248,298–351` 中读取 val 并据其 Dice 更新最优模型。README 的单次训练示例把 test 作为 val，不适合作为独立评测。交付配置只指向训练/验证衍生的折，不把 test 用来选权重。 |

未运行五折和五种子。未以该次发布权重冒烟值声称复现论文表 2 或表 3。
