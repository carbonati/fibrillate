from typing import Literal, Optional, Tuple, Union

import torch.nn as nn

from fibrillate.models.layers._registry import LAYER_MAP
from fibrillate.models.layers.activations import _act
from fibrillate.models.layers.drop import _drop
from fibrillate.models.layers.pool import AvgPool2d, MaxPool2d


def _resolve_layer(layer):
    """Return a class from LAYER_MAP if layer is a string, else return it as-is.

    Parameters
    ----------
    layer : str or type
        Layer name or class.

    Returns
    -------
    type
    """
    if isinstance(layer, str):
        return LAYER_MAP[layer]
    return layer


class ResidualBottleneck(nn.Module):
    """ResNet-50-style bottleneck residual block.

    Architecture: 1×1 conv → k×k conv → 1×1 conv, with an optional skip
    downsample when stride > 1 or in_channels != out_channels.

    Parameters
    ----------
    conv_layer : str or type
        Convolutional layer class (key in LAYER_MAP or a class).
    in_channels : int
    out_channels : int
    kernel_size : int or tuple of int
        Kernel size for the middle convolution.
    act : str
        Activation name.
    stride : int or tuple of int
        Stride for the middle convolution (and skip downsample).
    norm : str or None
        Normalisation name.
    downsample : nn.Module or None
        Override the auto-built skip connection.
    avg_down : bool
        Use avg-pool + 1×1 conv for the skip downsample (ResNet-D style).
    avd_layer : str
        Pooling layer name used when avg_down=True.
    setting : {"original", "preact"}
        "original" applies the activation after the addition;
        "preact" applies it inside each conv block (pre-activation).
    drop : str or None
        Drop layer name (e.g. "drop_path").
    drop_rate : float
        Drop probability.
    bottleneck_factor : int
        Divides out_channels to get the hidden dimension.
    cardinality : int
        Number of groups for the middle convolution (ResNeXt style).
    width : int
        Width per group (ResNeXt style, used when cardinality > 1).
    **kwargs
        Additional keyword arguments ignored silently.
    """

    def __init__(
        self,
        conv_layer,
        in_channels: int,
        out_channels: int,
        kernel_size,
        act: str,
        stride=1,
        norm=None,
        downsample=None,
        avg_down: bool = False,
        avd_layer: str = "avg_2d",
        setting: Literal["original", "preact"] = "original",
        drop="drop_path",
        drop_rate: float = 0.0,
        bottleneck_factor: int = 4,
        cardinality: int = 1,
        width: int = 4,
        **kwargs,
    ):
        super().__init__()
        self._conv_layer = _resolve_layer(conv_layer)
        self._in_channels = in_channels
        self._out_channels = out_channels
        self._kernel_size = kernel_size
        self._stride = stride
        self._act = act
        self._norm = norm
        self._extra_params: dict = {"bias": False, "padding": "same"}
        if norm is not None:
            self._extra_params["norm"] = norm

        hidden_dim = (
            width * cardinality
            if cardinality > 1
            else int(out_channels // bottleneck_factor)
        )

        self.conv1 = self._conv_layer(
            in_channels, hidden_dim, 1, stride=1, act=act, **self._extra_params
        )
        self.conv2 = self._conv_layer(
            hidden_dim,
            hidden_dim,
            kernel_size,
            stride=stride,
            act=act,
            groups=cardinality,
            **self._extra_params,
        )
        self.conv3 = self._conv_layer(
            hidden_dim,
            out_channels,
            1,
            act=None if setting == "original" else act,
            **self._extra_params,
        )

        self.apply_downsample = stride != 1 or in_channels != out_channels
        if downsample is None and self.apply_downsample:
            if avg_down and stride != 1:
                avd = _resolve_layer(avd_layer)
                self.downsample = nn.Sequential(
                    avd(
                        kernel_size=stride,
                        stride=stride,
                        ceil_mode=False,
                        count_include_pad=False,
                    ),
                    self._conv_layer(
                        in_channels,
                        out_channels,
                        1,
                        stride=1,
                        act=None,
                        **self._extra_params,
                    ),
                )
            else:
                self.downsample = self._conv_layer(
                    in_channels,
                    out_channels,
                    kernel_size,
                    stride=stride,
                    act=None,
                    **self._extra_params,
                )
        else:
            self.downsample = downsample

        self.drop = _drop(drop, drop_rate)
        self.act = _act(act) if setting == "original" else nn.Identity()

    def forward(self, x):
        shortcut = x
        out = self.conv1(x)
        out = self.conv2(out)
        out = self.conv3(out)
        out = self.drop(out)
        if self.apply_downsample:
            shortcut = self.downsample(shortcut)
        out = out + shortcut
        return self.act(out)


class SEResidualBottleneck(ResidualBottleneck):
    """SE-ResNet bottleneck: ResidualBottleneck with a channel attention gate.

    Parameters
    ----------
    *args
        Positional arguments forwarded to ResidualBottleneck.
    se : str or type
        SE module name or class (default "se_2d").
    se_factor : int
        Channel reduction ratio for the SE bottleneck.
    se_method : {"standard", "pre", "post", "identity"}
        Where in the residual path the SE gate is applied.

        * "standard" — after the third conv, before the skip addition.
        * "pre" — before the first conv (applied to the input).
        * "post" — after the skip addition (output recalibration).
        * "identity" — SE gate applied to the skip branch instead.
    **kwargs
        Forwarded to ResidualBottleneck.
    """

    def __init__(
        self,
        *args,
        se: str = "se_2d",
        se_factor: int = 8,
        se_method: str = "standard",
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.se_method = se_method
        se_dim = (
            self._out_channels
            if se_method in ("standard", "post")
            else self._in_channels
        )
        hidden_dim = max(1, se_dim // se_factor)
        se_cls = _resolve_layer(se)
        self.se = se_cls(se_dim, hidden_dim)

    def forward(self, x):
        shortcut = x

        if self.se_method == "standard":
            out = self.conv1(x)
            out = self.conv2(out)
            out = self.conv3(out)
            out = self.se(out)
            out = self.drop(out)
            if self.apply_downsample:
                shortcut = self.downsample(shortcut)
            return self.act(out + shortcut)

        if self.se_method == "pre":
            out = self.se(x)
            out = self.conv1(out)
            out = self.conv2(out)
            out = self.conv3(out)
            out = self.drop(out)
            if self.apply_downsample:
                shortcut = self.downsample(shortcut)
            return self.act(out + shortcut)

        if self.se_method == "post":
            out = self.conv1(x)
            out = self.conv2(out)
            out = self.conv3(out)
            out = self.drop(out)
            if self.apply_downsample:
                shortcut = self.downsample(shortcut)
            return self.se(self.act(out + shortcut))

        # identity: SE gate applied to the skip branch
        out = self.conv1(x)
        out = self.conv2(out)
        out = self.conv3(out)
        out = self.drop(out)
        skip = self.se(x)
        if self.apply_downsample:
            skip = self.downsample(skip)
        return self.act(out + skip)


class ConvStemLead(nn.Module):
    """Lead-preserving convolutional stem for 2-D ECG encoders.

    Applies a Conv2dNormAct with kernel (1, 7) and stride (1, 2)
    so the lead dimension is untouched while the temporal dimension is halved,
    followed by a 2-D max-pool with the same kernel and stride.

    Parameters
    ----------
    conv_layer : str or type
        Convolutional layer class.
    in_channels : int
        Number of input channels (1 for the lead-wise encoding).
    out_channels : int
        Number of output channels (stem channels).
    act : str
        Activation name.
    norm : str or None
        Normalisation name.
    kernel_size : tuple of int
        Default (1, 7).
    stride : tuple of int
        Default (1, 2).
    **kwargs
        Forwarded to the conv layer.
    """

    def __init__(
        self,
        conv_layer,
        in_channels: int,
        out_channels: int,
        act: str,
        norm=None,
        kernel_size: Tuple[int, int] = (1, 7),
        stride: Tuple[int, int] = (1, 2),
        **kwargs,
    ):
        super().__init__()
        conv_cls = _resolve_layer(conv_layer)
        extra: dict = {"bias": False, "padding": "same"}
        if norm is not None:
            extra["norm"] = norm
        self.conv = conv_cls(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            act=act,
            **extra,
        )
        self.pool = MaxPool2d(kernel_size=kernel_size, stride=stride)

    def forward(self, x):
        x = self.conv(x)
        return self.pool(x)


LAYER_MAP.update(
    {
        "residual_bottle": ResidualBottleneck,
        "se_residual_bottle": SEResidualBottleneck,
        "stem_leadwise": ConvStemLead,
    }
)
