# Included source distributions

The marker experiment uses the complete nnU-Net v2 source tree and the network architecture package in this directory. Both are kept byte-for-byte, including their original whitespace.

* [nnU-Net](https://github.com/MIC-DKFZ/nnUNet/tree/86606c53ef9f556d6f024a304b52a48378453641), version 2.6.2, is from Git object 86606c53ef9f556d6f024a304b52a48378453641. The nnunetv2 package, documentation, build files, readme and [Apache 2.0 license](nnUNet/LICENSE) are included. The repository's CI files and Git metadata are omitted.
* [dynamic-network-architectures](https://github.com/MIC-DKFZ/dynamic-network-architectures), version 0.4.4, includes all Python modules from the installed wheel and its [Apache 2.0 license](dynamic_network_architectures/LICENSE). The neural network uses its PlainConvUNet encoder, decoder, building blocks and initialization.

All adaptations are outside the upstream packages, in marker_depth.
