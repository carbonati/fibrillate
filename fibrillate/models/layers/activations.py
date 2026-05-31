import inspect

import torch.nn as nn

from fibrillate.models.layers._registry import ACTIVATION_MAP

ACTIVATION_MAP.update(
    {
        "relu": nn.ReLU,
        "silu": nn.SiLU,
        "swish": nn.SiLU,
        "gelu": nn.GELU,
        "sigmoid": nn.Sigmoid,
        "tanh": nn.Tanh,
    }
)


def _act(act):
    """Instantiate an activation layer from a name string or class.

    Parameters
    ----------
    act : str, type, or None
        Activation name (key in ACTIVATION_MAP), a class, or None
        to return no activation.

    Returns
    -------
    nn.Module or None
    """
    if act is None:
        return None
    cls = ACTIVATION_MAP[act] if isinstance(act, str) else act
    if cls is None:
        return None
    return cls() if inspect.isclass(cls) else cls
