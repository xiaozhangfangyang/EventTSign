# Third-party notices

## ConvNeXt V2

`models/backbones/convnextv2_backbone.py` contains a local adaptation of the ConvNeXt V2 architecture, including its block, LayerNorm, and global response normalization.

- Upstream: [facebookresearch/ConvNeXt-V2](https://github.com/facebookresearch/ConvNeXt-V2).
- Copyright (c) Meta Platforms, Inc. and affiliates.
- Source definitions: [models/convnextv2.py](https://github.com/facebookresearch/ConvNeXt-V2/blob/main/models/convnextv2.py) and [models/utils.py](https://github.com/facebookresearch/ConvNeXt-V2/blob/main/models/utils.py).
- The upstream README identifies code as MIT-licensed and ImageNet pretrained/fine-tuned weights as CC BY-NC. See the [upstream license section](https://github.com/facebookresearch/ConvNeXt-V2#license).
- The upstream [LICENSE](https://github.com/facebookresearch/ConvNeXt-V2/blob/main/LICENSE), including both notices, is retained in `licenses/ConvNeXt-V2-LICENSE.txt` (retrieved 2026-10-04).

Local changes expose stage-3 and global features, use the Nano architecture, and preserve checkpoint-compatible parameter names. Stochastic depth is an identity during inference and is omitted here. No upstream weights are redistributed here.

PyTorch, torchvision, Pillow, PyYAML, and tqdm are installed dependencies and retain their own licenses. Their source packages are not vendored in this release.

The [project license](LICENSE) governs the original EventTSign code to the extent the authors hold the relevant rights. Its restriction on use by Anthropic applies only to that code. Upstream notices and the separately licensed pretrained weights retain their original terms.
