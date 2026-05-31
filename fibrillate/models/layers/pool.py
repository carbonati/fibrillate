from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from fibrillate.models.layers._registry import POOL_MAP


@torch.jit.script
def _pad_same_1d(x: torch.Tensor, kernel_size: int, stride: int) -> torch.Tensor:
    """Pad a 1-D tensor so that conv(stride=s) produces ceil(T/s) outputs.

    Parameters
    ----------
    x : torch.Tensor
        Shape (B, C, T).
    kernel_size : int
    stride : int

    Returns
    -------
    torch.Tensor
    """
    in_dim = x.shape[-1]
    out_dim = (in_dim + stride - 1) // stride
    p = max(0, (out_dim - 1) * stride + kernel_size - in_dim)
    return F.pad(x, (p // 2, p - p // 2), "constant", 0.0)


@torch.jit.script
def _pad_same_2d(
    x: torch.Tensor,
    kernel_size: Tuple[int, int],
    stride: Tuple[int, int],
) -> torch.Tensor:
    """Pad a 2-D tensor so that conv(stride=s) produces ceil(H/s) outputs.

    Parameters
    ----------
    x : torch.Tensor
        Shape (B, C, H, W).
    kernel_size : tuple of int
    stride : tuple of int

    Returns
    -------
    torch.Tensor
    """
    h, w = int(x.shape[-2]), int(x.shape[-1])
    out_h = (h + stride[0] - 1) // stride[0]
    out_w = (w + stride[1] - 1) // stride[1]
    pad_h = max(0, (out_h - 1) * stride[0] + kernel_size[0] - h)
    pad_w = max(0, (out_w - 1) * stride[1] + kernel_size[1] - w)
    return F.pad(
        x,
        (pad_w // 2, pad_w - pad_w // 2, pad_h // 2, pad_h - pad_h // 2),
        "constant",
        0.0,
    )


class MaxPool1d(nn.MaxPool1d):
    """1-D max pooling with same-padding (output length = ceil(T / stride))."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = _pad_same_1d(x, self.kernel_size[0], self.stride[0])
        return F.max_pool1d(x, self.kernel_size, self.stride, ceil_mode=self.ceil_mode)


class MaxPool2d(nn.MaxPool2d):
    """2-D max pooling with same-padding."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if isinstance(self.kernel_size, int):
            self.kernel_size = (self.kernel_size, self.kernel_size)
        if isinstance(self.stride, int):
            self.stride = (self.stride, self.stride)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = _pad_same_2d(x, self.kernel_size, self.stride)
        return F.max_pool2d(x, self.kernel_size, self.stride, ceil_mode=self.ceil_mode)


class AvgPool2d(nn.AvgPool2d):
    """2-D average pooling with same-padding."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if isinstance(self.kernel_size, int):
            self.kernel_size = (self.kernel_size, self.kernel_size)
        if isinstance(self.stride, int):
            self.stride = (self.stride, self.stride)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = _pad_same_2d(x, self.kernel_size, self.stride)
        return F.avg_pool2d(
            x,
            self.kernel_size,
            self.stride,
            ceil_mode=self.ceil_mode,
            count_include_pad=self.count_include_pad,
        )


class GlobalAvgPool1d(nn.AdaptiveAvgPool1d):
    """Global average pooling over the temporal axis → shape (B, C, 1)."""


class GlobalAvgPool2d(nn.AdaptiveAvgPool2d):
    """Global average pooling over both spatial axes → shape (B, C, 1, 1)."""


POOL_MAP.update(
    {
        "max_1d": MaxPool1d,
        "max_2d": MaxPool2d,
        "avg_1d": AvgPool2d,
        "avg_2d": AvgPool2d,
        "global_avg_1d": GlobalAvgPool1d,
        "global_avg_2d": GlobalAvgPool2d,
    }
)
