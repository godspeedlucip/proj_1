"""Detector geometry and the residual network's 400_6 architecture only."""

N = 1056
CROP = (320, 192)


def plan():
    """Build the 400_6 refiner without reading the dataset or a scout checkpoint."""
    widths = [24, 48, 96, 160, 192]
    levels = len(widths)
    return {
        "patch_size": list(CROP),
        "architecture": {
            "network_class_name": "dynamic_network_architectures.architectures.unet.PlainConvUNet",
            "arch_kwargs": {
                "n_stages": levels,
                "features_per_stage": widths,
                "conv_op": "torch.nn.modules.conv.Conv2d",
                "kernel_sizes": [[3, 3] for _ in widths],
                "strides": [[1, 1]] + [[2, 2] for _ in widths[1:]],
                "n_conv_per_stage": [2] * levels,
                "n_conv_per_stage_decoder": [2] * (levels - 1),
                "conv_bias": True,
                "norm_op": "torch.nn.modules.instancenorm.InstanceNorm2d",
                "norm_op_kwargs": {"eps": 1e-5, "affine": True},
                "dropout_op": None,
                "dropout_op_kwargs": None,
                "nonlin": "torch.nn.LeakyReLU",
                "nonlin_kwargs": {"inplace": True},
            },
            "_kw_requires_import": ["conv_op", "norm_op", "dropout_op", "nonlin"],
        },
    }
