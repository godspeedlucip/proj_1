# 双标记点引导的残差 nnU-Net

本分支只包含 Phase 2 的局部残差网络。它接收投影窗口、初始支架概率、初始衰减积分和两个标记点，输出修正后的分割 logit 与衰减积分。调用方提供初始预测，模型权重、数据和上游网络需另行准备。

## 快速验证

使用 Python 3.10 或更高版本。在仓库根目录安装依赖后，运行不需要 GPU、数据集或权重的测试。

```bash
python -m pip install -r requirements.txt
python test_refine.py
```

## 模型调用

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
