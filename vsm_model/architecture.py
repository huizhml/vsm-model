"""The VSM network: a fully convolutional Xception-style model with no downsampling.

Same layers and parameter names as the training code (models.xception_s2.XceptionS2MixOrder
with nonlinear_order='inbetween'), so the trained state_dict loads with strict=True.
A pixel's prediction depends on its 15 x 15 neighbourhood (seven 3 x 3 convolutions).
"""
from typing import Sequence

import torch.nn as nn


def _conv1x1(in_channels, out_channels):
    return nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=True)


class SeparableConv2d(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, groups=in_channels, bias=False)
        self.pointwise = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)

    def forward(self, x):
        return self.pointwise(self.depthwise(x))


class PointwiseBlock(nn.Module):
    """1 x 1 convolutions from the input channels to the working width, with a projection shortcut."""

    def __init__(self, in_channels, filters: Sequence[int], out_channels):
        super().__init__()
        channels = [in_channels, *filters]
        self.layers = nn.Sequential()
        for i in range(len(channels) - 1):
            self.layers.add_module(f'ConvNormActivation{i}', nn.Sequential(
                _conv1x1(channels[i], channels[i + 1]), nn.BatchNorm2d(channels[i + 1]), nn.ReLU()))
        self.layers.add_module('ConvNorm', nn.Sequential(
            _conv1x1(channels[-1], out_channels), nn.BatchNorm2d(out_channels)))
        self.shortcut = nn.Sequential()
        if in_channels != out_channels:
            self.shortcut.add_module('conv_shortcut', _conv1x1(in_channels, out_channels))
            self.shortcut.add_module('bn_shortcut', nn.BatchNorm2d(out_channels))

    def forward(self, x):
        return self.layers(x) + self.shortcut(x)


class _DoubleBlock(nn.Module):
    """Pre-activation residual block: (ReLU, conv, BN) twice plus the identity."""

    def _conv(self, channels):
        raise NotImplementedError

    def __init__(self, channels):
        super().__init__()
        self.activation = nn.ReLU()
        self.sepconv1 = self._conv(channels)
        self.bn1 = nn.BatchNorm2d(channels)
        self.sepconv2 = self._conv(channels)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        out = self.bn1(self.sepconv1(self.activation(x)))
        out = self.bn2(self.sepconv2(self.activation(out)))
        return out + x


class DoubleSepConvBlock(_DoubleBlock):
    """Two 3 x 3 separable convolutions."""

    def _conv(self, channels):
        return SeparableConv2d(channels, channels)


class DoubleConvBlock(_DoubleBlock):
    """Two 1 x 1 convolutions."""

    def _conv(self, channels):
        return nn.Conv2d(channels, channels, kernel_size=1, bias=False)


class SepConvBlockSkip(nn.Module):
    """One 3 x 3 separable convolution plus the identity."""

    def __init__(self, channels):
        super().__init__()
        self.layers = nn.Sequential(nn.ReLU(), SeparableConv2d(channels, channels), nn.BatchNorm2d(channels))

    def forward(self, x):
        return self.layers(x) + x


class VSMNet(nn.Module):
    """Input (n, in_channels, h, w) -> output (n, out_channels, h, w), same height and width."""

    def __init__(self, in_channels: int = 15, out_channels: int = 315,
                 entry_block_filters: Sequence[int] = (128, 256), num_filters: int = 512,
                 num_sepconv_blocks: int = 3):
        super().__init__()
        self.entry_block = PointwiseBlock(in_channels, entry_block_filters, num_filters)
        self.layers = nn.Sequential()
        for i in range(num_sepconv_blocks):
            self.layers.add_module(f'nonlin_block{i}', DoubleConvBlock(num_filters))
            self.layers.add_module(f'sepconv_block{i}', DoubleSepConvBlock(num_filters))
        self.layers.add_module(f'nonlin_block{num_sepconv_blocks}', DoubleConvBlock(num_filters))
        self.layers.add_module('mid_block', SepConvBlockSkip(num_filters))
        self.last_conv = _conv1x1(num_filters, out_channels)

    def forward(self, x):
        x = self.entry_block(x)
        x = self.layers(x) + x
        return self.last_conv(x)
