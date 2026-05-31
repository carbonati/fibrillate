from typing import Dict, List, Optional, Tuple, Union

import torch.nn as nn

from fibrillate.models.cnn import CNN, CNNConfig
from fibrillate.models.einthoven import EinthovenNet
from fibrillate.models.layers.conv import Conv2dNormAct, NormActConv2d
from fibrillate.models.layers.resnet import ConvStemLead, SEResidualBottleneck


def get_encoder_2d(
    encoder: str,
    num_channels: int = 1,
    strides: Optional[List] = None,
    kernel_sizes: Optional[List] = None,
    se_method: Optional[str] = None,
    weight_init: str = "kaiming",
    width: float = 1.0,
    drop_rate: float = 0.2,
    stem: str = "stem_leadwise",
    **kwargs,
) -> Tuple[nn.Module, str]:
    """Build a 2D CNN encoder by name.

    Supports: senetv2_50 (preactivation SE-ResNet-50).
    """
    block_params: Dict = {}
    if se_method:
        block_params["se_method"] = se_method

    strides = strides or [(1, 4), (1, 4), (1, 4), (1, 4)]
    kernel_sizes = kernel_sizes or [(1, 7), (1, 7), (1, 7), (1, 7)]
    width = float(width)

    base_params = {
        "conv_layer": "conv_norm_act_2d",
        "norm": "bn_2d",
        "num_channels": num_channels,
        "drop_rate": drop_rate,
        "block_params": block_params,
        "stem": stem,
        "stem_channels": int(width * 64),
        "stem_conv_layer": "conv_norm_act_2d",
        **kwargs,
    }

    if encoder in ("senetv2_50", "senetv2_50d"):
        if encoder.endswith("50d"):
            block_params.update({"avg_down": True, "avd_layer": "avg_2d"})
        base_params["conv_layer"] = "norm_act_conv_2d"
        block_params.update({"setting": "preact"})
        encoder_config = CNNConfig(
            block=SEResidualBottleneck,
            conv_layer="norm_act_conv_2d",
            layers=[3, 4, 6, 3],
            filters=[int(width * v) for v in [256, 512, 1024, 2048]],
            kernel_sizes=kernel_sizes,
            strides=strides,
            act="relu",
            norm="bn_2d",
            se="se_2d",
            drop="drop_path",
            bottleneck_factor=4,
            stem=stem,
            stem_channels=int(width * 64),
            stem_conv_layer="conv_norm_act_2d",
            num_channels=num_channels,
            drop_rate=drop_rate,
            block_params=block_params,
        )
    elif encoder in ("senet50", "senet50d"):
        if encoder.endswith("50d"):
            block_params.update({"avg_down": True, "avd_layer": "avg_2d"})
        encoder_config = CNNConfig(
            block=SEResidualBottleneck,
            conv_layer="conv_norm_act_2d",
            layers=[3, 4, 6, 3],
            filters=[int(width * v) for v in [256, 512, 1024, 2048]],
            kernel_sizes=kernel_sizes,
            strides=strides,
            act="relu",
            norm="bn_2d",
            se="se_2d",
            drop="drop_path",
            bottleneck_factor=4,
            stem=stem,
            stem_channels=int(width * 64),
            stem_conv_layer="conv_norm_act_2d",
            num_channels=num_channels,
            drop_rate=drop_rate,
            block_params=block_params,
        )
    else:
        raise ValueError(f"Unsupported encoder: {encoder!r}")

    enc = CNN(encoder_config)
    return enc, weight_init


def get_encoder_1d(
    encoder: str,
    num_channels: int = 12,
    strides: Optional[List] = None,
    kernel_sizes: Optional[List] = None,
    se_method: Optional[str] = None,
    weight_init: str = "kaiming",
    width: float = 1.0,
    drop_rate: float = 0.2,
    **kwargs,
) -> Tuple[nn.Module, str]:
    """Build a 1D CNN encoder by name.

    Input shape: (B, num_channels, T) — leads treated as input channels.
    Supports: senet50_1d (standard SE-ResNet-50 with 1D convolutions).
    """
    block_params: Dict = {}
    if se_method:
        block_params["se_method"] = se_method

    strides = strides or [4, 4, 3, 3]
    kernel_sizes = kernel_sizes or [7, 7, 3, 3]
    width = float(width)

    if encoder == "senet50":
        encoder_config = CNNConfig(
            block=SEResidualBottleneck,
            conv_layer="conv_norm_act_1d",
            layers=[3, 4, 6, 3],
            filters=[int(width * v) for v in [256, 512, 1024, 2048]],
            kernel_sizes=kernel_sizes,
            strides=strides,
            act="relu",
            norm="bn_1d",
            se="se_1d",
            drop="drop_path",
            bottleneck_factor=4,
            num_channels=num_channels,
            drop_rate=drop_rate,
            block_params=block_params,
        )
    else:
        raise ValueError(f"Unsupported 1D encoder: {encoder!r}")

    enc = CNN(encoder_config)
    return enc, weight_init


def get_model_2d(
    encoder: str = "senetv2_50",
    num_channels: int = 1,
    num_leads: int = 12,
    num_classes: int = 1,
    num_aux_features: int = 0,
    width: float = 1.0,
    drop_rate: float = 0.2,
    fc_drop_rate: float = 0.5,
    global_pool: str = "global_avg_1d",
    weight_init: str = "kaiming",
    strides: Optional[List] = None,
    kernel_sizes: Optional[List] = None,
    **kwargs,
) -> EinthovenNet:
    """Build the FIBRILLATE AI-ECG model.

    Returns an EinthovenNet wrapping a 2D SE-ResNet-50 encoder with
    lead-preserving convolutions.

    Parameters
    ----------
    encoder : str
        Encoder name (default "senetv2_50").
    num_channels : int
        Input channels for the encoder (1 for lead-wise 2D encoding).
    num_leads : int
        Number of ECG leads (12).
    num_classes : int
        Number of output logits (1 for binary VF prediction).
    num_aux_features : int
        Number of auxiliary scalar inputs appended before the FC head.
    width : float
        Width multiplier applied to all filter counts.
    drop_rate : float
        Dropout rate within residual blocks.
    fc_drop_rate : float
        Dropout rate applied between FC layers.
    global_pool : str
        Global pooling type.
    strides, kernel_sizes : list, optional
        Per-stage strides and kernel sizes for the 2D encoder.
    """
    enc, weight_init = get_encoder_2d(
        encoder=encoder,
        num_channels=num_channels,
        strides=strides,
        kernel_sizes=kernel_sizes,
        weight_init=weight_init,
        width=width,
        drop_rate=drop_rate,
        **kwargs,
    )
    return EinthovenNet(
        encoder=enc,
        num_leads=num_leads,
        num_classes=num_classes,
        global_pool=global_pool,
        weight_init=weight_init,
        num_aux_features=num_aux_features,
        drop_rate=fc_drop_rate,
    )


def get_pretrain_model(
    task_config: Dict[str, int],
    encoder: str = "senetv2_50",
    num_channels: int = 1,
    num_leads: int = 12,
    width: float = 1.0,
    drop_rate: float = 0.2,
    fc_drop_rate: float = 0.5,
    strides: Optional[List] = None,
    kernel_sizes: Optional[List] = None,
    use_lead_convs: bool = True,
    **kwargs,
) -> "PretrainModel":
    """Build the multi-task pretraining model.

    Parameters
    ----------
    task_config : dict mapping task_name -> num_outputs
        E.g. {"demographic": 1, "ecg_finding": 34, "survival": 4}.
    use_lead_convs : bool
        If True (default), leads are the spatial height dimension with a
        dedicated aggregation conv.  If False, leads are input channels
        (height=1), which is faster but skips lead-wise inductive bias.
    """
    from fibrillate.models.pretrain import PretrainModel

    if use_lead_convs:
        enc, weight_init = get_encoder_2d(
            encoder=encoder,
            num_channels=1,
            strides=strides,
            kernel_sizes=kernel_sizes,
            width=width,
            drop_rate=drop_rate,
            **kwargs,
        )
    else:
        enc, weight_init = get_encoder_1d(
            encoder=encoder,
            num_channels=num_leads,
            strides=strides,
            kernel_sizes=kernel_sizes,
            width=width,
            drop_rate=drop_rate,
            **kwargs,
        )
    return PretrainModel(
        encoder=enc,
        task_config=task_config,
        num_leads=num_leads,
        drop_rate=fc_drop_rate,
        weight_init=weight_init,
        use_lead_convs=use_lead_convs,
    )
