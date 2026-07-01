"""StructViG model definitions.

This file provides the public StructViG entry points used by the training
and evaluation scripts. The implementation follows the paper design:
Graded Field Similarity Adjustment (GFSA) and Progressive Message
Enhancer (PME) with progressive modulation.
"""
from dataclasses import dataclass
from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Sequential as Seq

try:
    from timm.layers import DropPath
except Exception:  # pragma: no cover
    from timm.models.layers import DropPath

try:
    from timm.models import register_model
except Exception:  # pragma: no cover
    from timm.models.registry import register_model

from timm.data import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD

from gcn_lib import Grapher, act_layer


def _cfg(url: str = '', **kwargs):
    return {
        'url': url,
        'num_classes': 16,
        'input_size': (3, 224, 224),
        'pool_size': None,
        'crop_pct': 0.9,
        'interpolation': 'bicubic',
        'mean': IMAGENET_DEFAULT_MEAN,
        'std': IMAGENET_DEFAULT_STD,
        'first_conv': 'stem.convs.0',
        'classifier': 'prediction.3',
        **kwargs,
    }


default_cfgs = {
    'structvig_224_gelu': _cfg(),
}


@dataclass
class StructViGConfig:
    """Configuration used to build a StructViG model."""

    blocks: List[int]
    channels: List[int]
    num_classes: int = 16
    k: int = 7
    gfsa_groups: int = 3
    lambda_dis: float = 0.5
    act: str = 'gelu'
    norm: str = 'batch'
    conv: str = 'PME'
    bias: bool = True
    epsilon: float = 0.2
    use_stochastic: bool = False
    dropout: float = 0.0
    drop_path: float = 0.0
    emb_dims: int = 1024


class FFN(nn.Module):
    """Point-wise feed-forward block used after each graph block."""

    def __init__(self, in_features, hidden_features=None, out_features=None, act='relu', drop_path=0.0):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Sequential(
            nn.Conv2d(in_features, hidden_features, 1),
            nn.BatchNorm2d(hidden_features),
        )
        self.act = act_layer(act)
        self.fc2 = nn.Sequential(
            nn.Conv2d(hidden_features, out_features, 1),
            nn.BatchNorm2d(out_features),
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0 else nn.Identity()

    def forward(self, x):
        shortcut = x
        x = self.fc1(x)
        x = self.act(x)
        x = self.fc2(x)
        return self.drop_path(x) + shortcut


class SobelPrior(nn.Module):
    """Extract graded field strength and local orientation."""

    def __init__(self, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32)
        sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32)
        self.register_buffer('weight_x', sobel_x.view(1, 1, 3, 3), persistent=False)
        self.register_buffer('weight_y', sobel_y.view(1, 1, 3, 3), persistent=False)

    def forward(self, x):
        gray = x.mean(1, keepdim=True)
        gx = F.conv2d(gray, self.weight_x, padding=1)
        gy = F.conv2d(gray, self.weight_y, padding=1)
        mag = torch.sqrt(gx.square() + gy.square())
        direction = torch.cat([gx / (mag + self.eps), gy / (mag + self.eps)], dim=1)
        return mag, direction


class Stem(nn.Module):
    """Image to patch-level visual embedding."""

    def __init__(self, in_dim=3, out_dim=48, act='gelu'):
        super().__init__()
        self.convs = nn.Sequential(
            nn.Conv2d(in_dim, out_dim // 2, 3, stride=2, padding=1),
            nn.BatchNorm2d(out_dim // 2),
            act_layer(act),
            nn.Conv2d(out_dim // 2, out_dim, 3, stride=2, padding=1),
            nn.BatchNorm2d(out_dim),
            act_layer(act),
            nn.Conv2d(out_dim, out_dim, 3, stride=1, padding=1),
            nn.BatchNorm2d(out_dim),
        )

    def forward(self, x):
        return self.convs(x)


class Downsample(nn.Module):
    """Spatial downsampling between StructViG stages."""

    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_dim, out_dim, 3, stride=2, padding=1),
            nn.BatchNorm2d(out_dim),
        )

    def forward(self, x):
        return self.conv(x)


class StructViG(nn.Module):
    """StructViG for soil species recognition."""

    def __init__(self, cfg: StructViGConfig):
        super().__init__()
        self.cfg = cfg
        self.n_blocks = sum(cfg.blocks)
        reduce_ratios = [4, 2, 1, 1]
        drop_path_rates = [x.item() for x in torch.linspace(0, cfg.drop_path, self.n_blocks)]
        num_knn = [cfg.k for _ in range(self.n_blocks)]
        max_dilation = max(1, 49 // max(num_knn))

        self.sobel = SobelPrior()
        self.stem = Stem(out_dim=cfg.channels[0], act=cfg.act)
        self.pos_embed = nn.Parameter(torch.zeros(1, cfg.channels[0], 224 // 4, 224 // 4))

        hw = 224 // 4 * 224 // 4
        blocks = []
        block_idx = 0
        for stage_idx, num_blocks in enumerate(cfg.blocks):
            if stage_idx > 0:
                blocks.append(Downsample(cfg.channels[stage_idx - 1], cfg.channels[stage_idx]))
                hw = hw // 4
            for _ in range(num_blocks):
                blocks.append(
                    Grapher(
                        cfg.channels[stage_idx],
                        num_knn[block_idx],
                        min(block_idx // 4 + 1, max_dilation),
                        cfg.conv,
                        cfg.act,
                        cfg.norm,
                        cfg.bias,
                        cfg.use_stochastic,
                        cfg.epsilon,
                        reduce_ratios[stage_idx],
                        n=hw,
                        drop_path=drop_path_rates[block_idx],
                        relative_pos=True,
                        stage=stage_idx,
                        gfsa_groups=cfg.gfsa_groups,
                        lambda_dis=cfg.lambda_dis,
                    )
                )
                blocks.append(FFN(cfg.channels[stage_idx], cfg.channels[stage_idx] * 4, act=cfg.act, drop_path=drop_path_rates[block_idx]))
                block_idx += 1
        self.backbone = Seq(*blocks)

        self.prediction = Seq(
            nn.Conv2d(cfg.channels[-1], cfg.emb_dims, 1, bias=True),
            nn.BatchNorm2d(cfg.emb_dims),
            act_layer(cfg.act),
            nn.Dropout(cfg.dropout),
            nn.Conv2d(cfg.emb_dims, cfg.num_classes, 1, bias=True),
        )
        self._init_weights()

    def _init_weights(self):
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def _align_prior(self, mag, direction, size):
        mag = F.interpolate(mag, size=size, mode='bilinear', align_corners=False)
        direction = F.interpolate(direction, size=size, mode='bilinear', align_corners=False)
        direction = F.normalize(direction, p=2.0, dim=1, eps=1e-6)
        return mag, direction

    def forward(self, inputs):
        mag, direction = self.sobel(inputs)
        x = self.stem(inputs) + self.pos_embed
        mag = F.avg_pool2d(mag, 3, 1, 1)
        curr_mag, curr_dir = self._align_prior(mag, direction, (x.shape[2], x.shape[3]))

        for layer in self.backbone:
            if isinstance(layer, Grapher):
                x = layer(x, mag=curr_mag, direction=curr_dir)
            elif isinstance(layer, Downsample):
                x = layer(x)
                curr_mag, curr_dir = self._align_prior(curr_mag, curr_dir, (x.shape[2], x.shape[3]))
            else:
                x = layer(x)

        x = F.adaptive_avg_pool2d(x, 1)
        return self.prediction(x).squeeze(-1).squeeze(-1)


def _build_structvig(blocks, channels, pretrained=False, **kwargs):
    if pretrained:
        raise ValueError('Pretrained weights are not provided in this release.')
    cfg = StructViGConfig(
        blocks=blocks,
        channels=channels,
        num_classes=kwargs.get('num_classes', 16),
        k=kwargs.get('k', 7),
        gfsa_groups=kwargs.get('gfsa_groups', 3),
        lambda_dis=kwargs.get('lambda_dis', 0.5),
        drop_path=kwargs.get('drop_path_rate', kwargs.get('drop_path', 0.0)),
        dropout=kwargs.get('dropout', 0.0),
    )
    model = StructViG(cfg)
    model.default_cfg = default_cfgs['structvig_224_gelu']
    return model


@register_model
def structvig_ti_224_gelu(pretrained=False, **kwargs):
    """StructViG-Ti."""
    return _build_structvig([2, 2, 6, 2], [48, 96, 240, 384], pretrained=pretrained, **kwargs)


@register_model
def structvig_s_224_gelu(pretrained=False, **kwargs):
    """StructViG-S."""
    return _build_structvig([2, 2, 6, 2], [80, 160, 400, 640], pretrained=pretrained, **kwargs)
