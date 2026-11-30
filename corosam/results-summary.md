# CoroSAM 运行记录

用 [锁定提交](upstream.md) 和作者发布权重完成 ARCADE SYNTAX 的 4 张图冒烟验证。通过作者 COCO 转换脚本生成的完整目录已核对图像/掩膜配对：train 1,000、val 200、test 300。冒烟取原 test 文件名排序的前 4 个：`1.png`、`10.png`、`100.png`、`101.png`，在冒烟目录转换为 `ARCADE_1.png` 至 `ARCADE_4.png`。沿用作者的 GT 模拟双通道点，不是手工点。

| 转换后图名 | Dice | Precision | Recall |
| --- | ---: | ---: | ---: |
| ARCADE_1.png | 0.8847 | 0.8610 | 0.9097 |
| ARCADE_2.png | 0.9292 | 0.9025 | 0.9575 |
| ARCADE_3.png | 0.8475 | 0.8900 | 0.8089 |
| ARCADE_4.png | 0.9576 | 0.9489 | 0.9664 |
| **平均** | **0.9047** | **0.9006** | **0.9106** |

实际运行了 `prepare_arcade.py --smoke 4` 和 `run.py --config <冒烟配置> --threads 4`；冒烟配置与 `configs/test.yaml` 的模型、种子、提示字段相同，只改 test 路径和结果目录。作者入口导出逐图预测和比较图、逐图 CSV 及逐像素分数。完整 300 张评测按用户要求未继续，五折、五种子和 DCA1/XCAD 均未跑。冒烟样本均值不可与论文五种子 Dice 0.8719±0.0008 比较。
