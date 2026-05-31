from typing import List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class GradCAM:
    """Grad-CAM saliency maps for EinthovenNet.

    Parameters
    ----------
    model : nn.Module
        The trained VF prediction model (EinthovenNet).
    target_layer : nn.Module, optional
        Layer to attach hooks to. If None, the last stage module of the
        encoder CNN is used automatically.
    """

    def __init__(self, model: nn.Module, target_layer: Optional[nn.Module] = None):
        self.model = model
        self.target_layer = target_layer or self._find_last_conv(model)
        self._gradients: Optional[torch.Tensor] = None
        self._activations: Optional[torch.Tensor] = None
        self._hooks: List = []
        self._register_hooks()

    def _find_last_conv(self, model: nn.Module) -> nn.Module:
        """Return the last block in the encoder's stage ModuleDict.

        Parameters
        ----------
        model : nn.Module
            EinthovenNet; encoder is Sequential(Rearrange, CNN).

        Returns
        -------
        nn.Module
        """
        cnn = model.encoder[1]
        last = None
        for module in cnn.stages.values():
            last = module
        return last

    def _register_hooks(self) -> None:
        """Attach forward and backward hooks to self.target_layer."""

        def _save_activation(module, input, output):
            self._activations = output.detach()

        def _save_gradient(module, grad_input, grad_output):
            self._gradients = grad_output[0].detach()

        self._hooks.append(self.target_layer.register_forward_hook(_save_activation))
        # register_full_backward_hook supersedes the deprecated register_backward_hook
        self._hooks.append(
            self.target_layer.register_full_backward_hook(_save_gradient)
        )

    def remove_hooks(self) -> None:
        """Remove all registered forward and backward hooks."""
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

    @torch.enable_grad()
    def __call__(
        self,
        x: torch.Tensor,
        class_idx: int = 0,
    ) -> np.ndarray:
        """Compute the Grad-CAM saliency map for a single ECG.

        Parameters
        ----------
        x : torch.Tensor
            Shape (1, num_leads, T).
        class_idx : int
            Output neuron index (0 for the binary VF logit).

        Returns
        -------
        np.ndarray
            Shape (num_leads, T) — saliency map normalised to [0, 1].
        """
        self.model.eval()
        x = x.requires_grad_(True)

        logits = self.model(x)
        score = logits[:, class_idx] if logits.ndim > 1 else logits.squeeze()

        self.model.zero_grad()
        score.backward()

        acts = self._activations  # (1, C, leads, T_feat) or (1, C, T_feat)
        grads = self._gradients

        # Global average-pool gradients over spatial dims → channel weights
        weights = grads.mean(dim=tuple(range(2, grads.ndim)), keepdim=True)

        cam = (weights * acts).sum(dim=1, keepdim=True)  # (1, 1, ...)
        cam = F.relu(cam)

        target_size = (x.shape[-2], x.shape[-1])
        if cam.ndim == 4:
            cam_up = F.interpolate(
                cam, size=target_size, mode="bilinear", align_corners=False
            )
        else:
            cam_up = F.interpolate(
                cam, size=target_size[-1:], mode="linear", align_corners=False
            )

        cam_np = cam_up.squeeze().cpu().numpy()

        cam_min, cam_max = cam_np.min(), cam_np.max()
        if cam_max > cam_min:
            cam_np = (cam_np - cam_min) / (cam_max - cam_min)
        return cam_np
