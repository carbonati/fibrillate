from typing import Union

import numpy as np
import torch
import torch.nn as nn


class IntegratedGradients:
    """Integrated Gradients attribution method.

    Attributes of the ECG most influential for the model's prediction are
    identified by integrating the gradient of the output score with respect
    to the input along a straight path from a zero baseline to the input.

    Parameters
    ----------
    model : nn.Module
        Trained EinthovenNet.
    n_steps : int
        Number of integration steps along the interpolation path (default 50).
        Higher values give more accurate approximations at greater cost.
    baseline : str or torch.Tensor
        Baseline input. "zeros" (default) uses an all-zero tensor;
        alternatively, supply a torch.Tensor of the same shape as the
        input.
    """

    def __init__(
        self,
        model: nn.Module,
        n_steps: int = 50,
        baseline: Union[str, torch.Tensor] = "zeros",
    ):
        self.model = model
        self.n_steps = n_steps
        self.baseline = baseline

    def _get_baseline(self, x: torch.Tensor) -> torch.Tensor:
        """Return the baseline tensor, moving it to the same device as x.

        Parameters
        ----------
        x : torch.Tensor

        Returns
        -------
        torch.Tensor
        """
        if isinstance(self.baseline, torch.Tensor):
            return self.baseline.to(x.device)
        return torch.zeros_like(x)

    @torch.enable_grad()
    def __call__(
        self,
        x: torch.Tensor,
        class_idx: int = 0,
    ) -> np.ndarray:
        """Compute integrated gradients for a single ECG.

        Parameters
        ----------
        x : torch.Tensor
            Shape (1, num_leads, T).
        class_idx : int
            Output neuron index (0 for the binary VF logit).

        Returns
        -------
        np.ndarray
            Shape (num_leads, T). Positive values indicate features that
            increase the VF score relative to the baseline.
        """
        self.model.eval()
        baseline = self._get_baseline(x)

        alphas = torch.linspace(0, 1, self.n_steps + 1, device=x.device)
        integrated_grads = torch.zeros_like(x)

        for alpha in alphas:
            x_interp = (baseline + alpha * (x - baseline)).requires_grad_(True)
            logits = self.model(x_interp)
            score = logits[:, class_idx] if logits.ndim > 1 else logits.squeeze()
            self.model.zero_grad()
            score.backward()
            integrated_grads = integrated_grads + x_interp.grad.detach()

        avg_grads = integrated_grads / (self.n_steps + 1)
        attributions = (x - baseline).detach() * avg_grads
        return attributions.squeeze().cpu().numpy()

    def compute_convergence_delta(
        self,
        x: torch.Tensor,
        attributions: np.ndarray,
        class_idx: int = 0,
    ) -> float:
        """Estimate the approximation error (convergence delta).

        The completeness axiom states that the sum of attributions should
        equal F(x) - F(baseline). The delta measures how far the
        numerical integral deviates from this ideal.

        Parameters
        ----------
        x : torch.Tensor
            Shape (1, num_leads, T).
        attributions : np.ndarray
            Output of :meth:`__call__`.
        class_idx : int

        Returns
        -------
        float
            |sum(attributions) - (F(x) - F(baseline))|.
        """
        baseline = self._get_baseline(x)
        with torch.no_grad():
            f_x = self.model(x)
            f_base = self.model(baseline)

        score_x = f_x[:, class_idx].item() if f_x.ndim > 1 else f_x.squeeze().item()
        score_b = (
            f_base[:, class_idx].item() if f_base.ndim > 1 else f_base.squeeze().item()
        )

        expected = score_x - score_b
        actual = float(np.sum(attributions))
        return abs(actual - expected)
