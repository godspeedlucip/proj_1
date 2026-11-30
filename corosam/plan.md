# CoroSAM 作者代码运行计划

**目标**是固定作者仓库版本，运行发布权重并核对网络、输入、损失和训练配置。需要复核论文多次训练结果时，沿用同一上游训练入口。将记录与结果摘要放在 `.reproduce/corosam/`。上游命令在独立的作者仓库检出目录运行。[对应 spec](spec.md) · [作者仓库](https://github.com/mife-git/corosam)

## 验收重点

- 验证所取提交、LiteMedSAM 初始权重和 CoroSAM 发布权重的来源及文件哈希。
- 配置值与代码行为一起核对，尤其是两类提示通道、TinyViT Adapter、冻结模块、MONAI Dice + Focal 和测试集用途。
- 分别记录发布权重的实测值、五折验证和五种子训练。按实际执行范围填写结果摘要。

## 任务 1 · 锁定作者代码、权重和环境

- [ ] 在 `.reproduce/` 之外检出 `mife-git/corosam`。核对默认分支文档与论文 DOI 对应关系。用以下命令记录所取提交，保存到 `.reproduce/corosam/upstream.md`，并将后续运行固定在该提交。

  ```powershell
  git clone https://github.com/mife-git/corosam.git corosam-upstream
  Set-Location corosam-upstream
  git rev-parse HEAD
  ```

- [ ] 核对该提交的依赖、硬件要求和读取配置的入口。创建独立环境，按上游依赖装包。记录实际设备、Python、PyTorch、MONAI 版本和 `python -m pip freeze` 摘要。
- [ ] 从作者 README 获取发布权重和当前入口所需的 LiteMedSAM 基础权重。按原配置使用 `checkpoints/CoroSAM/CoroSAM_Final_Training.pt` 等实际路径。记录来源、相对路径及 SHA-256。用训练和测试脚本的配置读取分支确认权重均能定位。

## 任务 2 · 逐项对照代码与论文

- [ ] 在 `.reproduce/corosam/config-audit.md` 记录实际源码路径及行号。核对 LiteMedSAM 的输入 `256×256`、TinyViT block 中两个 Adapter 的位置、3×3 卷积和转置卷积、25% bottleneck、灰度与两类提示通道的顺序。
- [ ] 核对加载预训练权重后的 `requires_grad` 与优化器参数组。论文冻结原编码器，更新 Adapter、Prompt Encoder 与 Mask Decoder。记录实测总参数和可训练参数，用表 2 的 13.32M/4.21M 作对照。
- [ ] 核对损失初始化和调用位置，包括 Dice、Focal、`γ=2`、MONAI reduction、sigmoid 所在位置、两项权重。核对 AdamW、`5e-4`、weight decay `1e-2`、Cosine Annealing、25 epochs 和 batch 4，同时记录代码实际 `T_max`、`eta_min` 及调用粒度。
- [ ] 若源码默认值与论文不一致，记录来源及影响，优先用上游已有配置字段对齐。执行阶段若读取不到源码或附录 S1/S2，记录可验证的范围与对应缺口。发布权重验证继续使用作者入口。

## 任务 3 · ARCADE 数据与提示

- [ ] 获取 ARCADE `syntax` 原始 train 1,000、val 200、test 300 的文件清单。通过作者 COCO 转换入口生成二值掩膜。抽查图像、掩膜和对象 ID 配对、布尔前景、视野边界和路径处理。按所取提交的 README 使用入口，原路径如下。

  ```powershell
  python preprocessing/convert_coco_to_binary_masks.py
  ```

- [ ] 核对图与掩膜同步的几何操作、强度归一化、resize 到 `256×256` 的插值、骨架端点和中间/分叉点的提取。抽查两类提示与灰度位置对齐，并在 `config-audit.md` 标明 GT 模拟或人工提示。
- [ ] 需要重训时才运行作者数据增强和分折入口。核对 train+val 的 1,200 张图与扩充到 2,400 对的来源映射。同源增强跟随原始图的折归属，验证折只用原图，300 张固定测试图单独保留。

  ```powershell
  python preprocessing/data_augmentation.py
  python preprocessing/split_dataset.py
  ```

## 任务 4 · 验证发布权重

- [ ] 按上游模板填 `test_config.yaml` 的数据、权重和输出位置。先用少量固定样本确认加载、预处理、提示、推理、预测导出与指标均能完成。
- [ ] 对固定 300 张 ARCADE test 运行作者测试入口，记录每张图的 Dice、precision、recall、提示和异常。保存本次实际命令、配置及结果计数。论文表 2 的 `0.8719±0.0008` 对应五种子结果，可作论文参考。

  ```powershell
  python testing/test.py --config test_config.yaml
  ```

## 任务 5 · 需要复核论文训练结果时运行作者训练

- [ ] 按作者 `train_config.yaml` 运行五折，固定原图和派生图的折归属。核对文档里的 `val_path` 示例与脚本的模型选择行为。记录每折实际读取的数据、参数组、步数、LR 和 checkpoint。
- [ ] 复核表 2–3 时，使用独立的五个种子在同一训练设置下运行。用已在训练/验证数据上确定的配置和一致的训练预算选择评测产物，在 ARCADE test 和可取得的 DCA1、XCAD 运行同口径的零样本外部评测。对不能取得的数据或未完成训练的种子记录范围。

  ```powershell
  python training/train.py --config train_config.yaml
  python testing/test.py --config test_config.yaml
  ```

- [ ] 在 `.reproduce/corosam/results-summary.md` 写明三类记录的来源、样本量和实际指标。交付 `upstream.md`、`config-audit.md`、可公开的运行配置与结果摘要，校验命令指向同一个作者提交。
