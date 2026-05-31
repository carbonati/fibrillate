from typing import Dict, Optional

import torch
import torch.nn as nn
from einops.layers.torch import Rearrange

from fibrillate.models.layers import INITIALIZER_MAP, POOL_MAP
from fibrillate.models.layers.conv import Conv2dNormAct


class PretrainModel(nn.Module):
    """Multi-task 2-D SE-ResNet with masked BCE / L1 losses.

    Shares the EinthovenNet backbone but replaces the single classifier
    with per-task prediction heads.

    Tasks used in FIBRILLATE pretraining
    -------------------------------------
    * demographic — age regression (1 output, L1 loss).
    * ecg_finding — 34-way multi-label classification (BCE loss).
    * survival — all-cause mortality endpoints (BCE loss).

    Labels missing for a given sample are represented as NaN and masked
    out during loss computation, so datasets with partial annotations
    can be mixed freely.

    Parameters
    ----------
    encoder : CNN
        2-D encoder backbone (e.g. senetv2_50).
    task_config : dict mapping str to int
        {task_name: num_outputs} — e.g.
        {"demographic": 1, "ecg_finding": 34, "survival": 4}.
    num_leads : int
        Number of ECG leads (default 12).
    drop_rate : float
        Dropout probability applied before task heads.
    weight_init : str
        Weight initialiser name from INITIALIZER_MAP.
    use_lead_convs : bool
        If True (default), leads are treated as the spatial height dimension
        and a (num_leads, 1) conv aggregates across leads after encoding.
        If False, leads are treated as input channels (height=1), which is
        faster but loses the lead-preserving inductive bias.
    """

    def __init__(
        self,
        encoder: nn.Module,
        task_config: Dict[str, int],
        num_leads: int = 12,
        drop_rate: float = 0.5,
        weight_init: str = "kaiming",
        use_lead_convs: bool = True,
    ):
        super().__init__()
        self.task_config = task_config
        self.use_lead_convs = use_lead_convs
        self.pos_weights: Dict[str, torch.Tensor] = (
            {}
        )  # set externally after construction
        num_features = encoder.config.num_features

        if use_lead_convs:
            self.encoder = nn.Sequential(Rearrange("b c t -> b 1 c t"), encoder)
            self.conv_lead = Conv2dNormAct(
                num_features,
                num_features,
                kernel_size=(num_leads, 1),
                stride=1,
                padding="valid",
                norm="bn_2d",
                act="relu",
            )
        else:
            # 1D path: leads are input channels, encoder receives (B, num_leads, T) directly
            self.encoder = encoder
            self.conv_lead = None

        pool_cls = POOL_MAP["global_avg_1d"]
        self.global_pool = pool_cls(1)

        self.dropout = nn.Dropout(drop_rate)
        self.heads = nn.ModuleDict(
            {
                task: nn.Linear(num_features, n_out, bias=False)
                for task, n_out in task_config.items()
            }
        )

        init_fn = INITIALIZER_MAP[weight_init]
        self.apply(init_fn)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Encode an ECG batch into a pooled feature vector.

        Parameters
        ----------
        x : torch.Tensor
            Shape (B, num_leads, T).

        Returns
        -------
        torch.Tensor
            Shape (B, num_features) after dropout.
        """
        x = self.encoder(x)
        if self.conv_lead is not None:
            x = self.conv_lead(x)
        x = x.squeeze(2)
        x = self.global_pool(x).squeeze(-1)
        return self.dropout(x)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Run all task heads on the encoded representation.

        Parameters
        ----------
        x : torch.Tensor
            Shape (B, num_leads, T).

        Returns
        -------
        dict mapping task name -> logit tensor
        """
        features = self.encode(x)
        return {task: head(features) for task, head in self.heads.items()}

    def compute_loss(
        self,
        predictions: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """Compute the mean masked multi-task loss.

        Uses L1 loss for the demographic (age) task and masked BCE with
        logits for all classification tasks.  NaN entries in targets are
        masked out: their loss contribution is zeroed via sample weights
        and the mean is taken only over valid (non-NaN) elements.  This
        guarantees the returned tensor always has a grad_fn, even when an
        entire batch has no valid labels for a task.

        Parameters
        ----------
        predictions : dict mapping str to torch.Tensor
            Output of forward.
        targets : dict mapping str to torch.Tensor
            Ground-truth labels; NaN indicates a missing label.

        Returns
        -------
        torch.Tensor
            Scalar mean loss averaged over active tasks.
        """
        total_loss = torch.zeros(1, device=next(self.parameters()).device).squeeze()
        n_tasks = 0

        for task, pred in predictions.items():
            if task not in targets:
                continue
            y = targets[task]
            mask = ~torch.isnan(y)
            n_valid = mask.sum()

            if task == "demographic":
                if n_valid == 0:
                    continue
                loss = nn.functional.l1_loss(pred[mask], y[mask])
            else:
                pw = self.pos_weights.get(task)
                if pw is not None:
                    pw = pw.to(pred.device)
                loss = nn.functional.binary_cross_entropy_with_logits(
                    pred.masked_fill(~mask, 0),
                    y.masked_fill(~mask, 0),
                    weight=mask.float(),
                    pos_weight=pw,
                    reduction="sum",
                ) / n_valid.clamp(min=1)

            total_loss = total_loss + loss
            n_tasks += 1

        return total_loss / max(n_tasks, 1)

    def get_encoder_weights(self) -> nn.Module:
        """Return the backbone CNN for fine-tuning initialisation."""
        if self.use_lead_convs:
            return self.encoder[1]  # skip the Rearrange wrapper
        return self.encoder
