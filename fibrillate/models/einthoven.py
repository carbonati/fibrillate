from typing import Optional, Tuple, Union

import torch
import torch.nn as nn
from einops.layers.torch import Rearrange

from fibrillate.models.layers import INITIALIZER_MAP, POOL_MAP
from fibrillate.models.layers.conv import Conv2dNormAct


class EinthovenNet(nn.Module):
    """Lead-wise 2-D SE-ResNet encoder with a two-layer FC classifier.

    Each ECG lead is treated as a row in a 2-D image.  The input is
    rearranged from (B, L, T) → (B, 1, L, T) before the 2-D CNN,
    then lead dimension is collapsed with a (num_leads, 1) Conv2d.

    Parameters
    ----------
    encoder : CNN
        Fully configured 2-D CNN backbone.
    num_classes : int
        Number of output logits (1 for binary VF prediction).
    num_leads : int
        Number of ECG leads (default 12).
    drop_rate : float
        Dropout probability applied between FC layers.
    num_aux_features : int
        Number of scalar auxiliary features concatenated to the pooled
        representation before the FC head (e.g. standardised age).
    global_pool : str
        Global pooling type from POOL_MAP (default "global_avg_1d").
    weight_init : str
        Weight initialiser name from INITIALIZER_MAP.
    """

    def __init__(
        self,
        encoder: nn.Module,
        num_classes: int = 1,
        num_leads: int = 12,
        drop_rate: float = 0.5,
        num_aux_features: int = 0,
        global_pool: str = "global_avg_1d",
        weight_init: str = "kaiming",
    ):
        super().__init__()
        self._num_encoder_features = encoder.config.num_features
        self._num_aux_features = num_aux_features

        self.encoder = nn.Sequential(Rearrange("b c t -> b 1 c t"), encoder)
        self.conv_lead = Conv2dNormAct(
            self._num_encoder_features,
            self._num_encoder_features,
            kernel_size=(num_leads, 1),
            stride=1,
            padding="valid",
            norm="bn_2d",
            act="relu",
        )

        hidden_dim = self._num_encoder_features + num_aux_features
        pool_cls = POOL_MAP[global_pool]
        self.global_pool = pool_cls(1)

        self.classifier = nn.Sequential(
            nn.Dropout(drop_rate),
            nn.Linear(hidden_dim, hidden_dim, bias=False),
            nn.ReLU(),
            nn.Dropout(drop_rate),
            nn.Linear(hidden_dim, num_classes, bias=False),
        )

        init_fn = INITIALIZER_MAP[weight_init]
        self.apply(init_fn)

    def forward(
        self,
        x: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
    ) -> torch.Tensor:
        """Run a forward pass.

        Parameters
        ----------
        x : torch.Tensor or tuple of (torch.Tensor, torch.Tensor)
            Either a raw ECG tensor of shape (B, num_leads, T) or a
            tuple (ecg, aux_features) where aux_features has shape
            (B, num_aux_features).

        Returns
        -------
        torch.Tensor
            Logits of shape (B, num_classes).
        """
        x, x_aux = x if isinstance(x, (tuple, list)) else (x, None)
        x = self.encoder(x)  # (B, C, num_leads, T_enc)
        x = self.conv_lead(x).squeeze(2)  # (B, C, 1, T_enc) → (B, C, T_enc)
        x = self.global_pool(x).squeeze(-1)  # (B, C)
        if x_aux is not None:
            x = torch.cat((x, x_aux), dim=1)
        return self.classifier(x)
