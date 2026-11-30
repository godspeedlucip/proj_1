# Centerline-Diameters

Sirazitdinov & Dylov, [MICCAI 2024](https://papers.miccai.org/miccai-2024/130-Paper2874.html)。端点和追加点击引导单条管段的有序中心线、距离场与掩膜。这里是方法重实现，不是作者源码。[运行记录](results-summary.md)

## 运行

在本目录执行，安装环境彼此独立：

```powershell
python -m pip install -e ".[test]"
python -m centerline_diameters.train --config configs/smoke.yaml
python -m centerline_diameters.evaluate --config configs/smoke.yaml --checkpoint outputs/smoke/model.pt
python -m centerline_diameters.prepare fixture --config configs/smoke.yaml --out outputs/smoke/fixture
python -m centerline_diameters.infer --image outputs/smoke/fixture/case.png --clicks outputs/smoke/fixture/clicks.json --checkpoint outputs/smoke/model.pt --out outputs/smoke/infer
```

第二个域使用 `configs/smoke-coronary.yaml` 与 `outputs/smoke-coronary/`。训练可用 `--resume` 从同配置、同样本清单的 checkpoint 继续。评测可用 `--split train` 检查训练域内回放。17/33/65 点对照入口为 `python -m centerline_diameters.ablation --config configs/smoke.yaml`。

## 数据

正式尺寸配置分别读取 `data/clip.json`、`data/coronary.json`。JSON 是对象构成的数组。每条记录包含 `group_id`、`image_id`、`object_id`、`split`、`image`、`polyline`、`tips`、`label_source`；掩膜通过 `mask` 路径或已记录的 `radius_px` 提供，同帧干扰掩膜通过 `other` 或 `other_tubes` 提供。坐标次序为 `(x,y)`，点击文件为每轮一个列表，项为 `[通道号,x,y]`；首轮通道 0/1 为端点，后续 2/3 为正负点。

CLiP 可用 `python -m centerline_diameters.prepare clip --annotations ... --images ... --splits ... --widths CVC直径 ETT直径 NGT直径 --out data/clip.json` 生成清单。`--splits` 的 JSON 以 StudyInstanceUID 为键，值为含 `group_id`、`split` 的对象；三类直径是研究者指定的像素值，不是原论文测量。使用公开折线和人工指定宽度时，不把结果标为原论文协议。

## 从论文到实现

| 项目 | 本实现 |
| --- | --- |
| 尺度、宽度、训练 | 正式模板保留 512²、33 点、宽度 18 的 HRNet 多分辨率交换、Adam、batch 8、500,000 steps、在末 20/10 个 epoch 节点降学习率；代理配置缩小输入、网络和预算。作者首层、各 stage 深度、初始化和 head 未披露，本实现采用 2→3→4 分支、直接拼接投影和默认 PyTorch 初始化，并非原 HRNet 层表的逐层复刻。 |
| 标签 | 灰度复制 3 通道，半像素 resize、图像线性 / 掩膜最近邻。按弧长重采 33 点，正像素舍入并裁边。内部欧氏 EDT；距离值以模型像素计，直径记为两倍半径。 |
| 初始点击 | §3.2 每类 `nmax=10`，独立从 `[0,10)` 截断分布采样；补表写 `20`，含义未确认。圆盘 3 px。 |
| 追加点击 | 127 点 directed HD；3/7 px 阈值。宽度分支用 EDT 平方误差最大点放负点：正文允许 GT 内，算法表达式允许 GT 外。用 `width_region` 配置两个读法。 |
| 反馈与损失 | 辅助掩膜 sigmoid、点空间 softmax、距离场一起回馈，首轮置零；跨轮 detach，多轮总损失取均值。Focal 取 `γ=2`，与 BCE 等权。 |
| 评测 | 距错误边界最远的点用于 NoC，独立于训练采点；未达阈值记失败并在均值中按点击预算计。Soft Dice 以 4 邻接膨胀 1 px；空/非空 HD 为 null。 |

宽度与距离不做无标定的毫米换算，辅助掩膜不参与最终扫圆盘重建。
