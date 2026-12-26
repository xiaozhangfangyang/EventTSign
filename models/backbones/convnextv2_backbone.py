# ConvNeXt V2 components adapted from Meta's official implementation.
# See THIRD_PARTY_NOTICES.md and licenses/ConvNeXt-V2-LICENSE.txt.
from __future__ import annotations

import torch
import torch.nn as nn


class LayerNorm(nn.Module):
    """LayerNorm supporting channels_last and channels_first tensors."""

    def __init__(self, normalized_shape: int, eps: float = 1e-6, data_format: str = "channels_last"):
        super().__init__()
        if data_format not in {"channels_last", "channels_first"}:
            raise ValueError(f"Unsupported data_format: {data_format}")
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.normalized_shape = (normalized_shape,)
        self.eps = eps
        self.data_format = data_format

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.data_format == "channels_last":
            return nn.functional.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        mean = x.mean(1, keepdim=True)
        var = (x - mean).pow(2).mean(1, keepdim=True)
        x = (x - mean) / torch.sqrt(var + self.eps)
        return self.weight[:, None, None] * x + self.bias[:, None, None]


class GRN(nn.Module):
    """Global Response Normalization from ConvNeXtV2."""

    def __init__(self, dim: int):
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(1, 1, 1, dim))
        self.beta = nn.Parameter(torch.zeros(1, 1, 1, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gx = torch.norm(x, p=2, dim=(1, 2), keepdim=True)
        nx = gx / (gx.mean(dim=-1, keepdim=True) + 1e-6)
        return self.gamma * (x * nx) + self.beta + x


class Block(nn.Module):
    """ConvNeXtV2 block adapted from the official implementation."""

    def __init__(self, dim: int):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm = LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, 4 * dim)
        self.act = nn.GELU()
        self.grn = GRN(4 * dim)
        self.pwconv2 = nn.Linear(4 * dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        x = self.dwconv(x)
        x = x.permute(0, 2, 3, 1)
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.grn(x)
        x = self.pwconv2(x)
        x = x.permute(0, 3, 1, 2)
        return identity + x


class ConvNeXtV2(nn.Module):
    """ConvNeXtV2 Nano parameters, retaining official checkpoint names."""

    def __init__(self):
        super().__init__()
        depths = [2, 2, 8, 2]
        dims = [80, 160, 320, 640]
        self.downsample_layers = nn.ModuleList()
        self.downsample_layers.append(nn.Sequential(
            nn.Conv2d(3, dims[0], kernel_size=4, stride=4),
            LayerNorm(dims[0], eps=1e-6, data_format="channels_first"),
        ))
        for i in range(3):
            self.downsample_layers.append(nn.Sequential(
                LayerNorm(dims[i], eps=1e-6, data_format="channels_first"),
                nn.Conv2d(dims[i], dims[i + 1], kernel_size=2, stride=2),
            ))
        self.stages = nn.ModuleList(
            nn.Sequential(*(Block(dim) for _ in range(depth)))
            for dim, depth in zip(dims, depths)
        )
        self.norm = nn.LayerNorm(dims[-1], eps=1e-6)
        # Keep these parameters for strict checkpoint compatibility.
        self.head = nn.Linear(dims[-1], 1000)


class ConvNeXtV2Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = ConvNeXtV2()
        self.stem = self.model.downsample_layers[0]
        self.downsample_layers = self.model.downsample_layers
        self.stages = self.model.stages
        self.norm = self.model.norm
        self.out_dim = 640
        self.feature_dims = {"stage3_feat": 320, "feat_map": 640}

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        shallow = self.stem(x)
        x = self.stages[0](shallow)
        stage3_feat = None
        for i in range(1, 4):
            x = self.downsample_layers[i](x)
            x = self.stages[i](x)
            if i == 2:
                stage3_feat = x
        pooled = self.norm(x.mean(dim=(-2, -1)))
        return {"stage3_feat": stage3_feat, "pooled": pooled}
