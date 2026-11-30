# CoroSAM

复用 Ferrari 等的 [作者代码](https://github.com/mife-git/corosam)，不改写模型或评测。先读 [上游与资产](upstream.md)、[配置审计](config-audit.md) 和 [运行记录](results-summary.md)。

1. 将作者库检出到独立目录并切到 `a4cb222dcebb3b0750658494a3ad5b6c01068434`。安装作者依赖，将两个权重放到 [资产表](upstream.md) 的相对路径；推荐用 Python 3.12 的隔离环境。
2. 下载并解压官方 ARCADE，保留原始 `syntax`。以下路径示例假设在本方法目录运行，上游与数据的相对路径以各自 YAML 和工作目录为准。
3. 通过封装调用官方转换和测试：

```powershell
python prepare_arcade.py --upstream ../.local/corosam-upstream --syntax ../.local/arcade-raw/arcade/syntax --dest ../.local/arcade-ready-all/syntax
python run.py --upstream ../.local/corosam-upstream --action audit
python run.py --upstream ../.local/corosam-upstream --config configs/test.yaml
```

冒烟只取 4 张时，为准备命令加 `--smoke 4` 并另存配置，调整 `test_path` 和 `results_path`。测试来自 GT 骨架模拟提示，不是人工点。对完整数据与多折训练，原 test 在模型选择之外；只有确实生成并核过 `kf_split` 后才运行 `python run.py --upstream <作者检出> --action train --config configs/train.yaml`。执行作者的增强和分折脚本前，按其 README 配置当次预处理目录；不要把原 test 传给 `val_path`。
