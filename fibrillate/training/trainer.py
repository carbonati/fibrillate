"""Trainer for pretraining and fine-tuning ECG models."""

import json
import logging
from contextlib import nullcontext
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from fibrillate.evaluation.metrics import compute_auroc

logger = logging.getLogger(__name__)


class Trainer:
    """Multi-task trainer for pretraining and fine-tuning.

    Handles:
    - Masked multi-task loss (NaN labels are ignored per sample)
    - AMP (autocast + GradScaler) on CUDA
    - ReduceLROnPlateau scheduler monitored on val AUROC
    - Checkpoint of best epoch by macro AUROC
    - Early stopping

    Parameters
    ----------
    model : nn.Module
        Must implement ``forward(x) -> dict[task, logits]`` and
        ``compute_loss(predictions, targets) -> scalar``.
    optimizer : torch.optim.Optimizer
    device : str or torch.device
    task_target_names : dict[str, list[str]]
        Maps task name to the ordered list of label column names for
        that task.  Must match the flat label vector order produced by
        the dataset (all tasks concatenated in dict-insertion order).
        Example::

            {
                "demographic": ["age_std"],
                "ecg_finding": ECG_FINDING_LABELS,
                "survival":    ["mortality_30d"],
            }

    scheduler : torch.optim.lr_scheduler, optional
        If a ReduceLROnPlateau scheduler is passed, it is stepped after
        each validation epoch using the macro AUROC.
    patience : int
        Early-stopping patience in epochs (default 12).
    output_dir : Path or str, optional
        Directory to write ``best.pt`` checkpoint and ``history.json``.
    amp : bool
        Enable automatic mixed precision on CUDA (default False).
    grad_clip : float
        Gradient clipping norm; 0 disables clipping (default 0).
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        device: str,
        task_target_names: Dict[str, List[str]],
        scheduler=None,
        patience: int = 12,
        output_dir: Optional[Path] = None,
        amp: bool = False,
        grad_clip: float = 0.0,
    ):
        self.model = model
        self.optimizer = optimizer
        self.device = torch.device(device)
        self.task_target_names = task_target_names
        self.scheduler = scheduler
        self.patience = patience
        self.output_dir = Path(output_dir) if output_dir else None
        self.grad_clip = grad_clip

        self._use_amp = amp and self.device.type == "cuda"
        self._ctx = (
            torch.amp.autocast(device_type="cuda") if self._use_amp else nullcontext()
        )
        self._scaler = torch.amp.GradScaler(enabled=self._use_amp)

        # flat ordered column list matching the dataset label vector
        self._all_columns: List[str] = [
            col for names in task_target_names.values() for col in names
        ]
        # per-task slice indices into the flat label vector
        self._task_slices: Dict[str, List[int]] = {}
        offset = 0
        for task, names in task_target_names.items():
            self._task_slices[task] = list(range(offset, offset + len(names)))
            offset += len(names)

        self.history: List[Dict] = []

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        num_epochs: int,
    ) -> None:
        """Train for up to num_epochs, applying early stopping."""
        if self.output_dir:
            self.output_dir.mkdir(parents=True, exist_ok=True)

        best_auroc = -1.0
        epochs_without_improvement = 0

        epoch_bar = tqdm(range(1, num_epochs + 1), desc="Epochs", unit="epoch")
        for epoch in epoch_bar:
            train_loss = self._train_epoch(train_loader, epoch, num_epochs)
            val_loss, val_metrics = self._val_epoch(val_loader, epoch, num_epochs)
            val_auroc = val_metrics.get("auroc", 0.0)

            epoch_bar.set_postfix(
                train_loss=f"{train_loss:.4f}",
                val_loss=f"{val_loss:.4f}",
                auroc=f"{val_auroc:.4f}",
            )

            log_parts = [
                f"[{epoch}/{num_epochs}]",
                f"train_loss {train_loss:.4f}",
                f"val_loss {val_loss:.4f}",
            ]
            log_parts += [f"val_{k} {v:.4f}" for k, v in val_metrics.items()]
            logger.info("  ".join(log_parts))

            row = {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                **{f"val_{k}": v for k, v in val_metrics.items()},
            }
            self.history.append(row)

            if self.output_dir:
                with open(self.output_dir / "history.json", "w") as f:
                    json.dump(self.history, f, indent=2)

            if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                self.scheduler.step(val_loss)
            elif self.scheduler is not None:
                self.scheduler.step()

            if val_auroc > best_auroc:
                best_auroc = val_auroc
                epochs_without_improvement = 0
                self._save_checkpoint(epoch, val_auroc)
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= self.patience:
                    logger.info(
                        "No improvement for %d epochs — stopping early (best val AUROC %.4f)",
                        self.patience,
                        best_auroc,
                    )
                    break

        self.model.train()

    def _split_targets(self, y_flat: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Slice a flat label tensor into per-task tensors."""
        return {
            task: y_flat[:, indices].to(self.device)
            for task, indices in self._task_slices.items()
        }

    def _train_epoch(self, loader: DataLoader, epoch: int, num_epochs: int) -> float:
        self.model.train()
        total_loss = 0.0
        n = 0
        pbar = tqdm(
            loader, desc=f"Train {epoch}/{num_epochs}", leave=False, unit="batch"
        )
        for x, y_flat in pbar:
            x = x.to(self.device)
            targets = self._split_targets(y_flat)

            self.optimizer.zero_grad(set_to_none=True)
            with self._ctx:
                preds = self.model(x)
                loss = self.model.compute_loss(preds, targets)

            self._scaler.scale(loss).backward()
            if self.grad_clip > 0:
                self._scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            self._scaler.step(self.optimizer)
            self._scaler.update()

            total_loss += loss.item()
            n += 1
            pbar.set_postfix(loss=f"{total_loss / n:.4f}")
        return total_loss / max(n, 1)

    def _val_epoch(self, loader: DataLoader, epoch: int, num_epochs: int):
        # Set model to eval to disable dropout, but keep BatchNorm layers in
        # train mode so they use batch statistics rather than running statistics.
        # Running stats need many batches to converge; using them too early
        # causes activation collapse (all-zero encoder outputs) in eval mode.
        self.model.eval()
        for m in self.model.modules():
            if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
                m.train()

        all_targets: Dict[str, List] = {t: [] for t in self.task_target_names}
        all_preds: Dict[str, List] = {t: [] for t in self.task_target_names}
        total_loss = 0.0
        n = 0

        with torch.no_grad():
            for x, y_flat in tqdm(
                loader, desc=f"Val   {epoch}/{num_epochs}", leave=False, unit="batch"
            ):
                x = x.to(self.device)
                targets = self._split_targets(y_flat)
                with self._ctx:
                    preds = self.model(x)
                    loss = self.model.compute_loss(preds, targets)
                total_loss += loss.item()
                n += 1
                for task in self.task_target_names:
                    if task not in preds:
                        continue
                    all_targets[task].append(targets[task].cpu())
                    all_preds[task].append(preds[task].cpu())

        active = [t for t in self.task_target_names if all_preds[t]]
        y_task = {t: torch.cat(all_targets[t]) for t in active}
        p_task = {t: torch.cat(all_preds[t]) for t in active}
        val_loss = total_loss / max(n, 1)
        return val_loss, self._compute_metrics(y_task, p_task)

    def _compute_metrics(
        self,
        y_task: Dict[str, torch.Tensor],
        pred_task: Dict[str, torch.Tensor],
    ) -> Dict[str, float]:
        metrics: Dict[str, float] = {}
        auroc_values: List[float] = []

        for task, target_names in self.task_target_names.items():
            if task not in pred_task:
                continue
            y = y_task[task].numpy()
            p = torch.sigmoid(pred_task[task]).numpy()

            if task == "demographic":
                # MAE for continuous targets (age_std)
                mask = ~np.isnan(y[:, 0])
                if mask.sum() > 0:
                    metrics["mae_age"] = float(np.abs(p[mask, 0] - y[mask, 0]).mean())
                continue

            pred_std = float(p.std())
            if pred_std < 1e-4:
                logger.warning(
                    "Task '%s' predictions have near-zero std (%.2e) — model may be outputting constants in eval mode.",
                    task,
                    pred_std,
                )

            for i, name in enumerate(target_names):
                mask = ~np.isnan(y[:, i])
                if mask.sum() < 2:
                    continue
                auc = compute_auroc(y[mask, i], p[mask, i])
                if auc is not None:
                    metrics[f"{name}_auroc"] = auc
                    auroc_values.append(auc)

        if auroc_values:
            metrics["auroc"] = float(np.mean(auroc_values))
        return metrics

    def _save_checkpoint(self, epoch: int, val_auroc: float) -> None:
        if self.output_dir is None:
            return
        state_dict = (
            self.model._orig_mod.state_dict()
            if hasattr(self.model, "_orig_mod")
            else self.model.state_dict()
        )
        ckpt = {
            "state_dict": state_dict,
            "optimizer": self.optimizer.state_dict(),
            "epoch": epoch,
            "val_auroc": val_auroc,
        }
        torch.save(ckpt, self.output_dir / "best.pt")
        logger.info("  Saved checkpoint (epoch %d, val AUROC %.4f)", epoch, val_auroc)
