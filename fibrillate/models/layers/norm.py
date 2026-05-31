from typing import Any, Dict

import torch.nn as nn

from fibrillate.models.layers._registry import NORM_MAP

NORM_MAP.update(
    {
        "bn_1d": nn.BatchNorm1d,
        "bn_2d": nn.BatchNorm2d,
        "gn": nn.GroupNorm,
        "ln": nn.LayerNorm,
    }
)

_BATCH_NORMS = {
    "BatchNorm1d",
    "BatchNorm2d",
    "BatchNorm3d",
    "InstanceNorm1d",
    "InstanceNorm2d",
}

_NORM_KWARG_NAMES = {"groups", "eps", "momentum", "affine", "track_running_stats"}


def _get_norm_parameters(**kwargs) -> Dict[str, Any]:
    """Filter kwargs to those accepted by normalisation constructors.

    Parameters
    ----------
    **kwargs
        Arbitrary keyword arguments from a block constructor.

    Returns
    -------
    dict
        Subset of kwargs whose keys are in _NORM_KWARG_NAMES.
    """
    return {k: v for k, v in kwargs.items() if k in _NORM_KWARG_NAMES}


def _norm(norm, out_channels: int, momentum: float = 0.1, eps: float = 1e-5, **kwargs):
    """Instantiate a normalisation layer.

    Parameters
    ----------
    norm : str, nn.Module, or None
        Norm name (key in NORM_MAP), a pre-instantiated module, or
        None to skip normalisation.
    out_channels : int
        Number of output channels / features.
    momentum : float
        Momentum for BatchNorm running statistics.
    eps : float
        Numerical stability term.
    **kwargs
        Additional arguments; groups is forwarded to GroupNorm.

    Returns
    -------
    nn.Module or None
    """
    if norm is None or isinstance(norm, nn.Module):
        return norm
    cls = NORM_MAP[norm] if isinstance(norm, str) else norm
    if cls.__name__ in _BATCH_NORMS:
        return cls(num_features=out_channels, momentum=momentum, eps=eps)
    if cls.__name__ == "GroupNorm":
        groups = kwargs.get("groups", 32)
        return cls(num_groups=groups, num_channels=out_channels, eps=eps)
    if cls.__name__ == "LayerNorm":
        return cls(normalized_shape=out_channels, eps=eps)
    raise ValueError(f"Unrecognised normalisation layer: {cls}")
