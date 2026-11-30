# SuPP-Net

Li 等，[Straightening the Path to Clarity](https://doi.org/10.1016/j.compmedimag.2025.102634) 的方法重实现。LL 定位与 SS 分割独立训练。输出原图浮点轮廓而非放大二值掩膜。[运行记录](results-summary.md)

## 合成代理闭环

在本目录执行：

```powershell
python -m pip install -e ".[test]"
python -m suppnet.train --stage ll --config configs/proxy.yaml
python -m suppnet.train --stage ss --config configs/proxy.yaml
python -m suppnet.evaluate --stage ll --config configs/proxy.yaml --checkpoint outputs/proxy/ll/model.pt
python -m suppnet.evaluate --config configs/proxy.yaml --checkpoint outputs/proxy/ss/model.pt
python -m suppnet.prepare fixture --config configs/proxy.yaml --out outputs/proxy/fixture
python -m suppnet.infer --mode oracle --image outputs/proxy/fixture/case.png --controls outputs/proxy/fixture/controls.json --checkpoint outputs/proxy/ss/model.pt --out outputs/proxy/infer-oracle
python -m suppnet.infer --mode auto --image outputs/proxy/fixture/case.png --ll-checkpoint outputs/proxy/ll/model.pt --checkpoint outputs/proxy/ss/model.pt --out outputs/proxy/infer-auto
```

`manual` 接收同格式的独立手工点（JSON 含 `main`、`lesions`），`oracle` 只用于标注派生点，`auto` 拒绝控制点文件。坐标以原图 `(x,y)` 表示。失败记录与浮点几何分别输出，掩膜和叠图是派生产物。

## 真实数据接入

- 论文配置 `ll.yaml`、`ss.yaml` 引用本地 JSON 清单。记录需有 `case_id`、`sequence_id`、`vessel_id`、`frame_id`、`stage`、`split`、`image`、`label_source`、`main`、`lesions`，SS 另需 `left_xy`、`right_xy`。未知标定使用 `spacing_mm_xy: null`。DS 需明确病变端点 `ds_lesion_xy`、参考直径和参考 DS。
- ARCADE SYNTAX 用 `python -m suppnet.prepare arcade --syntax <syntax目录> --out data/arcade.json --limit 8` 接入长分支代理，`configs/arcade.yaml` 单独运行。控制点和轮廓从公开多边形派生，图像级隔离不能证明病例级隔离；标为 oracle，不把轮廓当作三位专家的亚像素标注。

## 实现取值与论文差异

| 部分 | 已落实的取值 |
| --- | --- |
| FMM/CPR | 平滑强度分位归一化和暗血管开关构成速度图；一阶 Eikonal upwind，负梯度回溯，遇到停滞用离散邻域。弧长行、31 像素双侧法向，保留越界/折叠标记。 |
| 裁块 | 96×63，通常步长 48，按图 3 的像素阈值定义三类病变。夹到首尾后插入覆盖缺口的窗口；小于 96 行标作失败，不填零。重叠处分别均值拼接左右坐标。 |
| LL | 两栈 Hourglass；正式形状 256²、宽度 32、σ=5。多峰取 max 合成，15 px 内按各峰的并集赋权；峰距离取模型网格 150/10 px，自动模式只接受一对主峰。代理配置按半尺寸缩放这些参数。 |
| SS | Inception 分支 1/3/5 和池化，Attention Gate 后两路投影。转置卷积结果双线性对齐到 63 列。软坐标用逐行 softmax，Focal 用 sigmoid。式 5 取 BCE，式 8 取正 SmoothL1；式 7 默认同时计软正负项，另可用 `support_branch`。 |
| 调度与消融 | LL 每 10 epoch ×0.9，SS 每步加下限的 polynomial。可分别改 `fusion`（parallel、pixel_guided、pixel_only、no_pixel）、`radius`（1～4）、`lesion_aware` 重训；作者未公开的分支实现与填充规则为本项目解释。 |

正式数据的病人/血管划分应先完成再生成 manifest。SS 增强只应用到训练，重新投影原图轮廓并从新条带裁片；每个增强窗口记录原 ID 和偏移。
