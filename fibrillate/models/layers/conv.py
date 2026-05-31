from typing import List, Tuple, Union

import torch.nn as nn
import torch.nn.functional as F

from fibrillate.models.layers._registry import LAYER_MAP
from fibrillate.models.layers.activations import _act
from fibrillate.models.layers.norm import _get_norm_parameters, _norm
from fibrillate.models.layers.pool import _pad_same_1d, _pad_same_2d


class Conv1d(nn.Conv1d):
    """1-D convolution with optional same-padding.

    Parameters
    ----------
    *args
        Positional arguments forwarded to nn.Conv1d.
    bias : bool
        Include bias term (default False).
    padding : str or int
        "same" computes padding to maintain temporal length;
        any integer is forwarded directly to nn.Conv1d.
    **kwargs
        Additional keyword arguments forwarded to nn.Conv1d.
    """

    def __init__(
        self, *args, bias: bool = False, padding: Union[str, int] = "same", **kwargs
    ):
        super().__init__(*args, bias=bias, **kwargs)
        self.padding = padding

    def forward(self, x):
        if self.padding == "same":
            x = _pad_same_1d(x, self.kernel_size[0], self.stride[0])
        return F.conv1d(
            x, self.weight, self.bias, self.stride, 0, self.dilation, self.groups
        )


class Conv2d(nn.Conv2d):
    """2-D convolution with optional same-padding.

    Parameters
    ----------
    *args
        Positional arguments forwarded to nn.Conv2d.
    bias : bool
        Include bias term (default False).
    padding : str or int
        "same" computes padding; "valid" applies no padding;
        any integer is forwarded directly to nn.Conv2d.
    **kwargs
        Additional keyword arguments forwarded to nn.Conv2d.
    """

    def __init__(
        self, *args, bias: bool = False, padding: Union[str, int] = "same", **kwargs
    ):
        super().__init__(*args, bias=bias, **kwargs)
        self.padding = padding

    def forward(self, x):
        if self.padding == "same":
            x = _pad_same_2d(x, self.kernel_size, self.stride)
        return F.conv2d(
            x, self.weight, self.bias, self.stride, 0, self.dilation, self.groups
        )


class Conv1dNormAct(nn.Module):
    """1-D Conv → Norm → Activation fused block.

    Parameters
    ----------
    in_channels : int
    out_channels : int
    kernel_size : int
    act : str or None
        Activation name (key in ACTIVATION_MAP) or None.
    norm : str or None
        Normalisation name (key in NORM_MAP) or None.
    padding : str or int
    **kwargs
        Forwarded to Conv1d and _norm.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        act,
        norm=None,
        padding: Union[str, int] = "same",
        **kwargs
    ):
        super().__init__()
        self.conv = Conv1d(
            in_channels, out_channels, kernel_size, padding=padding, **kwargs
        )
        self.norm = _norm(norm, out_channels, **_get_norm_parameters(**kwargs))
        self.act = _act(act)

    def forward(self, x):
        x = self.conv(x)
        if self.norm is not None:
            x = self.norm(x)
        if self.act is not None:
            x = self.act(x)
        return x


class Conv2dNormAct(nn.Module):
    """2-D Conv → Norm → Activation fused block.

    Parameters
    ----------
    in_channels : int
    out_channels : int
    kernel_size : int or tuple of int
    act : str or None
    norm : str or None
    padding : str or int
    **kwargs
        Forwarded to Conv2d and _norm.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size,
        act,
        norm=None,
        padding: Union[str, int] = "same",
        **kwargs
    ):
        super().__init__()
        self.conv = Conv2d(
            in_channels, out_channels, kernel_size, padding=padding, **kwargs
        )
        self.norm = _norm(norm, out_channels, **_get_norm_parameters(**kwargs))
        self.act = _act(act)

    def forward(self, x):
        x = self.conv(x)
        if self.norm is not None:
            x = self.norm(x)
        if self.act is not None:
            x = self.act(x)
        return x


class NormActConv2d(nn.Module):
    """Norm → Activation → 2-D Conv pre-activation block.

    Used by the pre-activation SE-ResNet-50 (senetv2_50) variant.

    Parameters
    ----------
    in_channels : int
    out_channels : int
    kernel_size : int or tuple of int
    act : str or None
    norm : str or None
    padding : str or int
    **kwargs
        Forwarded to Conv2d and _norm.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size,
        act,
        norm=None,
        padding: Union[str, int] = "same",
        **kwargs
    ):
        super().__init__()
        self.norm = _norm(norm, in_channels, **_get_norm_parameters(**kwargs))
        self.act = _act(act)
        self.conv = Conv2d(
            in_channels, out_channels, kernel_size, padding=padding, **kwargs
        )

    def forward(self, x):
        if self.norm is not None:
            x = self.norm(x)
        if self.act is not None:
            x = self.act(x)
        return self.conv(x)


def downsample_2d(in_channels: int, out_channels: int, stride) -> nn.Sequential:
    """Build a 1×1 Conv + BN downsampling shortcut for residual blocks.

    Parameters
    ----------
    in_channels : int
    out_channels : int
    stride : int or tuple of int

    Returns
    -------
    nn.Sequential
    """
    return nn.Sequential(
        Conv2d(in_channels, out_channels, kernel_size=1, stride=stride),
        nn.BatchNorm2d(out_channels),
    )


LAYER_MAP.update(
    {
        "conv_1d": Conv1d,
        "conv_2d": Conv2d,
        "conv_norm_act_1d": Conv1dNormAct,
        "conv_norm_act_2d": Conv2dNormAct,
        "norm_act_conv_2d": NormActConv2d,
        "downsample_2d": downsample_2d,
    }
)
