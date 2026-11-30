# CoroSAM 上游与资产

- 论文：[10.1016/j.cmpb.2025.109172](https://doi.org/10.1016/j.cmpb.2025.109172)
- 作者仓库：[mife-git/corosam](https://github.com/mife-git/corosam)，MIT，实跑 [锁定提交](https://github.com/mife-git/corosam/tree/a4cb222dcebb3b0750658494a3ad5b6c01068434)
- ARCADE：[Zenodo 10390295](https://zenodo.org/records/10390295)，`arcade.zip` 的官方 MD5 为 `c5b1973ade06f7dff210f878161e1a76`，下载后已核对。

| 来源 | 在作者库内的路径 | 实测 SHA-256 |
| --- | --- | --- |
| [CoroSAM 发布权重](https://drive.google.com/file/d/1wgZ4ZojzC9bea92EVavQDGaH8ijGcawC/view) | `checkpoints/CoroSAM/CoroSAM_Final_Training.pt` | `f7d9eefb09be58b62e336302581c2c1625440df40b77bc9e6e9ac77e70e26d94` |
| [LiteMedSAM 基础权重](https://drive.google.com/file/d/18Zed-TUTsmr2zc5CHUWd5Tu13nb6vq6z/view) | `checkpoints/Pretrained/lite_medsam.pth` | `79d8c9dca6db4d69d3f905579e5250af05e859fff9c1f543e89a513c3028ce76` |

运行环境：Windows、Python 3.14.3、PyTorch 2.11.0+CPU、MONAI 1.6.2、OpenCV 5.1.0.95、PlantCV 4.11.3、NumPy 2.4.4、SciPy 1.17.1。作者推荐 PyTorch 2.6.0+cu124；该机的 RTX 4070 Ti SUPER 在本次 CPU PyTorch 环境未使用。本地 Altair 5.5.0 的 `TypedDict` 导入改用 `typing_extensions.TypedDict` 以处理 Python 3.14 的 `closed=` 兼容问题，仅改本地依赖，不改作者源码或模型。预处理使用相对路径减少 Windows OpenCV 的非 ASCII 路径问题。
