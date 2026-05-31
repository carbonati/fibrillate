import torch.nn as nn

from fibrillate.models.layers._registry import INITIALIZER_MAP, NORM_MAP


def kaiming(m: nn.Module) -> None:
    """Apply Kaiming He initialisation to a single module in-place.

    Rules
    -----
    * Conv1d / Conv2d — kaiming_normal_ with fan_out and
      relu nonlinearity.
    * Linear — kaiming_normal_ with fan_in and relu; bias zeroed when present.
    * BatchNorm / GroupNorm / LayerNorm — weight to 1, bias to 0.

    Parameters
    ----------
    m : nn.Module
        Module to initialise. Called via model.apply(kaiming).
    """
    if isinstance(m, (nn.Conv1d, nn.Conv2d)):
        nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
    elif isinstance(m, nn.Linear):
        nn.init.kaiming_normal_(m.weight, mode="fan_in", nonlinearity="relu")
        if m.bias is not None:
            nn.init.zeros_(m.bias)
    elif isinstance(m, tuple(v for v in NORM_MAP.values() if isinstance(v, type))):
        if hasattr(m, "weight") and m.weight is not None:
            nn.init.constant_(m.weight, 1)
        if hasattr(m, "bias") and m.bias is not None:
            nn.init.zeros_(m.bias)


INITIALIZER_MAP["kaiming"] = kaiming
