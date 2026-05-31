import torch.nn as nn

from fibrillate.models.layers._registry import LAYER_MAP
from fibrillate.models.layers.activations import _act


class SqueezeExcitation1D(nn.Module):
    """1-D Squeeze-and-Excitation channel attention block.

    Global average pools the temporal axis, projects to a bottleneck, then
    rescales each channel with a learned sigmoid gate.

    Parameters
    ----------
    in_channels : int
        Number of input (and output) channels.
    hidden_dim : int
        Bottleneck dimension (in_channels // se_factor).
    act : str
        Activation between the two 1×1 convolutions (default "swish").
    """

    def __init__(self, in_channels: int, hidden_dim: int, act: str = "swish"):
        super().__init__()
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Conv1d(in_channels, hidden_dim, 1, bias=False),
            _act(act),
            nn.Conv1d(hidden_dim, in_channels, 1, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.se(x)


class SqueezeExcitation2D(nn.Module):
    """2-D Squeeze-and-Excitation channel attention block.

    Global average pools both spatial axes, projects to a bottleneck, then
    rescales each channel with a learned sigmoid gate.

    Parameters
    ----------
    in_channels : int
        Number of input (and output) channels.
    hidden_dim : int
        Bottleneck dimension (in_channels // se_factor).
    act : str
        Activation between the two 1×1 convolutions (default "swish").
    """

    def __init__(self, in_channels: int, hidden_dim: int, act: str = "swish"):
        super().__init__()
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, hidden_dim, 1, bias=False),
            _act(act),
            nn.Conv2d(hidden_dim, in_channels, 1, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.se(x)


LAYER_MAP.update(
    {
        "se_1d": SqueezeExcitation1D,
        "se_2d": SqueezeExcitation2D,
    }
)
