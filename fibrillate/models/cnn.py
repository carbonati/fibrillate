from dataclasses import dataclass
from typing import Dict, List, Optional, Union

import torch
import torch.nn as nn

from fibrillate.models.layers import INITIALIZER_MAP, LAYER_MAP, POOL_MAP


def _resolve(registry: dict, obj):
    """Look up obj in registry if it is a string, otherwise return it.

    Parameters
    ----------
    registry : dict
        A layer/pool/initializer registry dict.
    obj : str or type
        A registry key or a class/function.

    Returns
    -------
    type or callable
    """
    if isinstance(obj, str):
        return registry[obj]
    return obj


@dataclass
class CNNConfig:
    """Configuration dataclass for the CNN backbone.

    Parameters
    ----------
    block : type or str
        Residual block class or registry key (e.g. SEResidualBottleneck).
    conv_layer : type or str
        Convolutional layer class used inside each block.
    layers : list of int
        Number of blocks per stage (e.g. [3, 4, 6, 3] for ResNet-50).
    filters : list of int
        Output channels per stage.
    kernel_sizes : list of int or tuple
        Kernel size per stage.
    strides : list of int or tuple
        Stride applied at the first block of each stage.
    act : str
        Activation name (default "relu").
    norm : str or None
        Normalisation name (default None).
    drop : str or None
        Drop layer name for stochastic depth.
    drop_rate : float
        Drop probability.
    num_channels : int
        Input channels (1 for 2-D lead-wise encoding).
    bottleneck_factor : int
        Bottleneck reduction factor (0 = use block default).
    cardinality : int
        Number of groups for ResNeXt-style grouped convolutions.
    width_per_group : int
        Width multiplier per group.
    stem : str or None
        Stem module registry key.
    stem_channels : int
        Number of output channels of the stem.
    stem_conv_layer : type or str or None
        Conv layer used inside the stem.
    avg_down : bool
        Use avg-pool downsampling in skip connections (ResNet-D).
    se : str or None
        SE block registry key.
    se_factor : float
        Channel reduction ratio for SE blocks.
    global_pool : str or None
        Global pooling registry key. Applied after all stages when set.
    include_head : bool
        Attach a linear classification head after global pooling.
    num_classes : int
        Number of output classes for the optional head.
    weight_init : str or None
        Initializer registry key applied with model.apply(init_fn).
    block_params : dict or list of dict or None
        Extra keyword arguments forwarded to block constructors.
    stem_params : dict or None
        Extra keyword arguments forwarded to the stem constructor.
    """

    block: object
    conv_layer: object
    layers: List[int]
    filters: List[int]
    kernel_sizes: List[object]
    strides: List[object]
    act: str = "relu"
    norm: object = None
    drop: object = None
    drop_rate: float = 0.0
    num_channels: int = 1
    bottleneck_factor: int = 0
    cardinality: int = 1
    width_per_group: int = 1
    stem: Optional[str] = None
    stem_channels: int = 64
    stem_conv_layer: object = None
    avg_down: bool = False
    se: object = None
    se_factor: float = 8
    global_pool: Optional[str] = None
    include_head: bool = False
    num_classes: int = 1
    weight_init: Optional[str] = None
    block_params: object = None
    stem_params: object = None

    @property
    def num_features(self) -> int:
        """Output channel count of the last stage."""
        return self.filters[-1]


class CNN(nn.Module):
    """Generic CNN (ResNet / SENet / …) backbone built from a CNNConfig.

    Parameters
    ----------
    config : CNNConfig
        Full architecture specification.
    """

    def __init__(self, config: CNNConfig):
        super().__init__()
        self.config = config

        blocks = (
            config.block
            if isinstance(config.block, list)
            else [config.block] * len(config.layers)
        )
        conv_layers = (
            config.conv_layer
            if isinstance(config.conv_layer, list)
            else [config.conv_layer] * len(config.layers)
        )
        self._blocks = [_resolve(LAYER_MAP, b) for b in blocks]
        self._conv_layers = [_resolve(LAYER_MAP, c) for c in conv_layers]

        if config.block_params is None:
            self._block_params = [{}] * len(config.layers)
        elif isinstance(config.block_params, dict):
            self._block_params = [config.block_params] * len(config.layers)
        else:
            self._block_params = list(config.block_params)

        self.stem: Optional[nn.Module] = None
        self.stages: Optional[nn.ModuleDict] = None
        self.global_pool: Optional[nn.Module] = None
        self.classifier: Optional[nn.Module] = None

        self._make_layers()

    def _make_layers(self) -> None:
        """Assemble stem, stages, optional global pool, and optional head."""
        if self.config.stem is not None:
            self._make_stem()
        self._make_stages()
        if self.config.global_pool:
            pool_cls = _resolve(POOL_MAP, self.config.global_pool)
            self.global_pool = pool_cls(1)
        if self.config.include_head:
            self.classifier = nn.Sequential(
                nn.Dropout(self.config.drop_rate),
                nn.Linear(
                    self.config.num_features, self.config.num_classes, bias=False
                ),
            )
        if self.config.weight_init:
            init_fn = _resolve(INITIALIZER_MAP, self.config.weight_init)
            self.apply(init_fn)

    def _make_stem(self) -> None:
        """Instantiate and store the input stem module."""
        stem_cls = _resolve(LAYER_MAP, self.config.stem)
        stem_conv = _resolve(LAYER_MAP, self.config.stem_conv_layer)
        stem_params = self.config.stem_params or {}
        self.stem = stem_cls(
            conv_layer=stem_conv,
            in_channels=self.config.num_channels,
            out_channels=self.config.stem_channels,
            act=self.config.act,
            norm=self.config.norm,
            **stem_params,
        )

    def _make_stages(self) -> None:
        """Build all residual stages into self.stages (ModuleDict)."""
        if self.stem is not None:
            in_ch_list = [self.config.stem_channels] + self.config.filters
        else:
            in_ch_list = [self.config.num_channels] + self.config.filters

        self.stages = nn.ModuleDict()
        width_per_group = self.config.width_per_group

        for i, num_blocks in enumerate(self.config.layers):
            block = self._blocks[i]
            block_params = dict(self._block_params[i])

            layer_params: Dict = {
                "conv_layer": self._conv_layers[i],
                "in_channels": in_ch_list[i],
                "out_channels": in_ch_list[i + 1],
                "kernel_size": self.config.kernel_sizes[i],
                "stride": self.config.strides[i],
                "drop": self.config.drop,
                "drop_rate": self.config.drop_rate,
            }
            if self.config.act:
                layer_params["act"] = self.config.act
            if self.config.norm:
                layer_params["norm"] = self.config.norm
            if self.config.bottleneck_factor > 0:
                block_params["bottleneck_factor"] = self.config.bottleneck_factor
            if self.config.cardinality > 1:
                layer_params["cardinality"] = self.config.cardinality
            if width_per_group > 1:
                width_per_group = 2 * width_per_group if i > 0 else width_per_group
                layer_params["width"] = width_per_group
            if self.config.se:
                layer_params["se"] = self.config.se
                layer_params["se_factor"] = self.config.se_factor

            self.stages.add_module(
                f"stage_{i}_0", block(**layer_params, **block_params)
            )

            layer_params["in_channels"] = layer_params["out_channels"]
            layer_params["stride"] = 1
            for j in range(1, num_blocks):
                self.stages.add_module(
                    f"stage_{i}_{j}", block(**layer_params, **block_params)
                )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run a forward pass through stem → stages → pool → head.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor. Expected shape depends on the stem:
            (B, 1, num_leads, T) for the lead-wise 2-D encoding.

        Returns
        -------
        torch.Tensor
            Feature tensor or logits (when include_head=True).
        """
        if self.stem is not None:
            x = self.stem(x)
        for module in self.stages.values():
            x = module(x)
        if self.global_pool is not None:
            x = self.global_pool(x).view(x.size(0), -1)
        if self.classifier is not None:
            x = self.classifier(x)
        return x
