"""torchnetaug: Network Augmentation (NetAug) for tiny neural networks in plain PyTorch.

Reference: Han Cai, Chuang Gan, Ji Lin, Song Han. "Network Augmentation for Tiny Deep
Learning". ICLR 2022. https://arxiv.org/abs/2110.08890
"""

from .depth import DepthStack
from .graph import ChannelGraph, GroupInfo, LayerRole, TraceError, analyze, check_plain
from .layers import DynamicBatchNorm, DynamicConv2d, DynamicLinear, DynamicModule
from .netaug import NetAugModel
from .train import (
    inner_only_graph,
    inplace_distill_step,
    netaug_step,
    recalibrate_bn,
    sort_channels_by_bn_gamma,
)

__all__ = [
    "ChannelGraph",
    "DepthStack",
    "DynamicBatchNorm",
    "DynamicConv2d",
    "DynamicLinear",
    "DynamicModule",
    "GroupInfo",
    "LayerRole",
    "NetAugModel",
    "TraceError",
    "analyze",
    "check_plain",
    "inner_only_graph",
    "inplace_distill_step",
    "netaug_step",
    "recalibrate_bn",
    "sort_channels_by_bn_gamma",
]

__version__ = "0.1.0"
