import torch
import torch.nn as nn

from fibrillate.models.layers._registry import LAYER_MAP


def drop_path(
    x: torch.Tensor,
    survival_prob: float = 1.0,
    scale_by_survival: bool = True,
) -> torch.Tensor:
    """Apply stochastic depth to a batch of residual paths.

    Each sample in the batch is independently dropped with probability
    1 - survival_prob.

    Parameters
    ----------
    x : torch.Tensor
        Input tensor of shape (B, ...).
    survival_prob : float
        Probability of keeping a sample (default 1.0 = no drop).
    scale_by_survival : bool
        Divide the kept values by survival_prob to maintain expected
        activation magnitude.

    Returns
    -------
    torch.Tensor
        Same shape as x.
    """
    shape = (x.size(0),) + (1,) * (x.ndim - 1)
    mask = x.new_empty(shape).bernoulli_(survival_prob)
    if survival_prob > 0.0 and scale_by_survival:
        mask.div_(survival_prob)
    return x * mask


class DropPath(nn.Module):
    """Stochastic depth regularisation applied per sample.

    Parameters
    ----------
    drop_rate : float
        Probability of dropping a residual path (default 0.0).
    scale_by_survival : bool
        Scale surviving paths by 1 / (1 - drop_rate) to preserve
        expected activation magnitude.
    """

    def __init__(self, drop_rate: float = 0.0, scale_by_survival: bool = True):
        super().__init__()
        self.drop_rate = drop_rate
        self.scale_by_survival = scale_by_survival
        self._survival_prob = 1 - drop_rate

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.drop_rate == 0:
            return x
        return drop_path(x, self._survival_prob, self.scale_by_survival)


def _drop(drop, drop_rate: float = 0.0, **kwargs) -> nn.Module:
    """Instantiate a drop layer from a name string, class, or module.

    Parameters
    ----------
    drop : str, type, nn.Module, or None
        "drop_path", "dropout", a class, a pre-built module, or
        None to use an identity layer.
    drop_rate : float
        Drop probability forwarded to the constructor.
    **kwargs
        Additional keyword arguments for the layer constructor.

    Returns
    -------
    nn.Module
    """
    if drop is None or drop_rate == 0:
        return nn.Identity()
    if isinstance(drop, nn.Module):
        return drop
    cls = LAYER_MAP[drop] if isinstance(drop, str) else drop
    return cls(drop_rate, **kwargs)


LAYER_MAP["drop_path"] = DropPath
LAYER_MAP["dropout"] = nn.Dropout
