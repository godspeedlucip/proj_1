# Phase 3：nnU-Net + 3DINO GLCP 运行说明

从 `phase_3/dino_nnunet_glcp` 运行以下命令。预设 `dino_glcp_full_gdl` 在全分辨率解码端用 GLCP 细化分割，并保留冻结的 3DINO 和 stride-4 融合。旧预设继续按原有配置运行。详见 [融合规格](PHASE3_3DINO_FUSION_SPEC.md) 和 [GLCP 替换方案](PHASE3_3DINO_GLCP_PROPOSAL.md)。

## 安装和权重

沿用 Phase 3 的 Python 3.10、PyTorch 和 nnU-Net 依赖。仅当构建 3DINO 分支时，额外准备作者源码，**不要安装不相关的 DINOv2 包**。用 Git 将 [AICONSlab/3DINO](https://github.com/AICONSlab/3DINO/tree/85bd4435c1b2ada41cd34cd15cad17c4d3c88d89) 检出到项目外部或忽略的本地目录，保持 `dinov2/` 不变：

```powershell
git clone https://github.com/AICONSlab/3DINO.git "<upstream>"
git -C "<upstream>" checkout --detach 85bd4435c1b2ada41cd34cd15cad17c4d3c88d89
$env:PHASE3_3DINO_SOURCE = (Resolve-Path "<upstream>").Path
$env:PYTHONUTF8 = "1"
```

已验证 Python 3.10 / PyTorch 2.3.1+cu118，使用 PyTorch 注意力路径（无需 xFormers）。运行不联网。SSL 新训练需要通过 [官方受限托管页](https://huggingface.co/AICONSlab/3DINO-ViT/tree/main) 合规取得的本地权重。只提交代码，不提交上游副本、检查点、权重、病例或生成缓存。Linux 上用 `export PHASE3_3DINO_SOURCE=...`。

```powershell
python -m nnunetv2.phase3.cli prepare-prior --kind 3dino --weights "<download>/3dino_vit_weights.pth" --revision "<HF-revision>" --output "<run>/dino_prior.json"
```

`--revision` 填实际下载的发布提交；未注明时记录 `main`，文件身份始终另由 SHA-256 固定。导入在 CPU 校验，计算实际容器和键审计。映射遵循作者入口的扁平或 `teacher` 字典以及 `module.`、`backbone.` 前缀，只允许显式的 `dino_head.`、`ibot_head.` 非骨干头。随机冻结对照不得传 artifact；续训、预测仍需同一源码和运行环境，但不访问预训练文件或 artifact。

## 训练、恢复、原始网格预测

同一份预设或 resolved JSON 必须用于 `prepare` 和 `train`。以下路径都是占位符：

```powershell
python -m nnunetv2.phase3.cli validate-data --manifest "<data>/manifest.json" --splits "<data>/splits.json"
python -m nnunetv2.phase3.cli prepare --config dino_glcp_full_gdl --manifest "<data>/manifest.json" --splits "<data>/splits.json" --source-fold 0 --dataset-id 950 --output "<run>/C"
python -m nnunetv2.phase3.cli train --config dino_glcp_full_gdl --prepared "<run>/C/prepared.json" --prior-artifact "<run>/dino_prior.json" --device cuda
python -m nnunetv2.phase3.cli train --config dino_glcp_full_gdl --prepared "<run>/C/prepared.json" --resume --device cuda
python -m nnunetv2.phase3.cli predict --model-dir "<model-dir>" --mode external --image "<case>.nii.gz" --device cuda --precision fp32 --output "<run>/external"
```

`<model-dir>` 是包含 `plans.json` 和 `fold_0/` 的父目录。最佳模型按原始物理网格的 `validation_group_dice` 选取。续训使用已保存的完整网络、优化器、RNG、数据载入器与 AMP 状态。

## GLCP 真实 CUDA 验收

用已获授权的本地 3DINO 权重和同一整例 FDK NIfTI，在同一张卡上测 A/B/C 三组。选一例至少一轴超过测试 patch、与训练 spacing 一致的 FDK 数据用于实际滑窗。容量测试使用合成训练分组，分别运行两次更新、续训及整例重载预测。报告逐步记录耗时、显存峰值和 C 组动态目标耗时。

```powershell
$env:PHASE3_GPU_TESTS = "1"
$env:PHASE3_3DINO_WEIGHTS = (Resolve-Path "<download>/3dino_vit_weights.pth").Path
$env:PHASE3_GLCP_SMOKE_VOLUME = (Resolve-Path "<data>/whole_fdk_case.nii.gz").Path
$env:PHASE3_3DINO_PATCH = "128"
$env:PHASE3_3DINO_BATCH = "2"
$env:PHASE3_3DINO_REPORT_DIR = "<run>/gpu-reports"
python -m pytest -c pytest-phase3.ini tests/phase3/test_gpu_capacity.py -m gpu -k glcp -rs --basetemp "<run>/gpu-smoke-128-b2"
```

三份 `glcp_gpu_*.json` 都需为 `passed` 才可登记共同容量。显存不足时统一调低三组的 batch 或三轴 patch 后重测。

2026-12-04 在 RTX 4070 Ti SUPER 上用固定上游 revision、随机冻结 ViT 和合成数据运行 C 组全网。以 `32³ × 1` 完成两次 AMP 更新，分别耗时 1.87 和 0.43 秒，目标构造约 13 和 14 毫秒，最高 allocated 和 reserved 分别为 2.24 和 2.38 GiB。合成整例 `21 × 27 × 33` 滑窗完成。正式共同容量和 A/B/C 结果待授权权重及真实病例验收。

## GLCP 正式配对

| 组别 | 配置 | 全分辨率输出端 |
| --- | --- | --- |
| A | 从 `dino_full_gdl` 关闭 `tubular.enabled` | 原分割头 |
| B | `dino_full_gdl` | 原管状细化 |
| C | `dino_glcp_full_gdl` | 骨架头、断点头和 3D 邻域细化 |

以通过容量验收的 patch 和 batch 生成三份 resolved 配置。三组共享物理来源划分、上游权重 artifact、种子、采样和预算。每组使用独立的 dataset ID、prepared 和模型目录。理想 mask FDK 与预测 mask FDK 分开运行。

```powershell
python -m nnunetv2.phase3.glcp_experiment configs --patch <D> <H> <W> --batch-size <N> --spacing-mm 0.2 0.2 0.2 --seed 2026 --output "<run>/configs"
python -m nnunetv2.phase3.cli prepare --config "<run>/configs/<arm>.json" --manifest "<data>/manifest.json" --splits "<data>/splits.json" --source-fold 0 --dataset-id <id> --output "<run>/<arm>"
python -m nnunetv2.phase3.cli train --config "<run>/configs/<arm>.json" --prepared "<run>/<arm>/prepared.json" --prior-artifact "<run>/dino_prior.json" --device cuda
python -m nnunetv2.phase3.cli predict --mode experimental --model-dir "<model-dir>" --checkpoint checkpoint_best.pth --manifest "<data>/manifest.json" --splits "<data>/splits.json" --source-fold 0 --split-name test --device cuda --output "<run>/predictions/<arm>"
python -m nnunetv2.phase3.cli evaluate --predictions "<run>/predictions/<arm>" --manifest "<data>/manifest.json" --splits "<data>/splits.json" --source-fold 0 --split-name test --skeleton-tolerance-mm 0.4 --output "<run>/metrics/<arm>"
python -m nnunetv2.phase3.glcp_experiment compare --metrics-root "<run>/metrics" --model-dirs "<model-A>" "<model-B>" "<model-C>" --output "<run>/paired.json"
```

将 `<arm>` 依次替换为 A、B、C，`<id>` 使用三个空闲 ID。最佳 checkpoint 按验证组 Dice 选取。预测阈值为 0.5。配对命令校验三组的病例、物理分组、源文件哈希、测试折、checkpoint 和 3DINO 权重身份，再输出病例及物理来源差值。评价命令逐例校验仿射。正式报告在同一组预登记病例上以相同视角展示断裂与误连桥。C 的采用门槛是 C−B 组均骨架召回提高，Dice 和骨架精确率各下降至多 0.005，并通过共同容量验收。

## 原 3DINO 六组配对

1. 冻结物理来源分组、文件身份、标签语义、fold、上游拟合/校准数据、种子和毫米容差。优先登记标称杆件半径；无标称值时登记队列最大轴向体素间距。把理想 mask FDK 与预测 mask FDK 当成独立队列。先取得真实权重的 GPU 冒烟结果，确定所有组可共用的 patch 和 batch。
2. 生成 A/B/C/D/D-cat/E 的 resolved JSON：`python -m nnunetv2.phase3.dino_experiment configs --patch D H W --batch-size N --spacing-mm D H W --seed 2026 --output "<run>/configs"`。默认是 17,500 步、250 步/轮、前景采样 0.9；运行不同队列时预先登记共同预算。B/E 用 Swin artifact，D/D-cat 用 3DINO artifact，A/C 不传。每组用独立输出目录和 dataset ID。
3. 用 `predict --mode experimental --manifest ... --splits ... --source-fold 0 --split-name test` 预测锁定测试病例。`evaluate` 各组使用同一个 `--skeleton-tolerance-mm <tolerance>`，分别输出到 `<metrics-root>/A` 等六个目录。
4. `python -m nnunetv2.phase3.dino_experiment compare --metrics-root "<metrics-root>" --output "<run>/paired.json"`。比较入口拒绝无原始文件哈希、强度统计身份、已匹配的最佳 checkpoint 或正确分组配置的结果。输出包含 D 与每组的病例差值、各物理来源的差值、有效分母以及等权均值。空距离不当作零。仅当 D−E 的 Dice、骨架召回均提高、假阳性体积未提高，且满足预登记硬件预算时，才建议替换。另列普通 nnU-Net，不混入六组配对。

## 原 3DINO 验收记录（2026-12-02）

- 已用轻量适配器走通公开 CLI：新 SSL 训练在第 2 步写入 `checkpoint_latest.pth` 后中断，移开 artifact 和预训练文件，恢复到第 4 步；对非整 patch 的无标签 NIfTI 比较两次 FP32 重载预测，并核对原始网格。
- 已用固定上游代码在 RTX 4070 Ti SUPER 上完成真实适配器的 `32×64×96` 非立方前向（核对 `f2`）。`32³ × 1` 的随机冻结 3DINO 适配器 + 融合模块 AMP 探针完成反传和一次 SGD 更新；峰值 allocated 约 2.01 GiB、reserved 约 2.21 GiB。此探针不是整网或正式预算验收。
- **尚未验收**：未在工作区找到获授权的官方权重或已锁定的正式 FDK 队列；未实测正式 patch/batch 的 SSL 恢复与预测，也没有六组结果或替换结论。获得文件后运行：

```powershell
$env:PHASE3_GPU_TESTS = "1"
$env:PHASE3_3DINO_WEIGHTS = (Resolve-Path "<download>/3dino_vit_weights.pth").Path
python -m pytest -c pytest-phase3.ini tests/phase3/test_prior_artifact.py -m prior_artifact -k dino -rs
python -m pytest -c pytest-phase3.ini tests/phase3/test_gpu_capacity.py -m gpu -k dino -rs
```

GPU 验收默认候选 `192³ × 2`，可用 `PHASE3_3DINO_PATCH` / `PHASE3_3DINO_BATCH` 提供已登记的共同预算。必须实际执行并通过；跳过不算验收。容量报告写到 `PHASE3_3DINO_REPORT_DIR`（默认仓库的 `tmp/phase3_nnunet`），逐步记录耗时及 allocated/reserved 峰值。
