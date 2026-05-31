import argparse
import logging
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader, RandomSampler

from fibrillate.models.factory import get_pretrain_model
from fibrillate.pretrain.dataset import PretrainDataset
from fibrillate.training.trainer import Trainer

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_task_config(task_cfg_raw: dict) -> tuple[dict, dict]:
    """Parse the YAML task_config block into two dicts.

    Parameters
    ----------
    task_cfg_raw : dict
        YAML value of model.task_config.  Each entry must be a dict with a
        ``target_names`` list, e.g.::

            ecg_finding:
              target_names: [AF, RBBB]

    Returns
    -------
    task_target_names : dict[str, list[str]]
        Maps task name → ordered list of label column names.
        Passed to Trainer and PretrainDataset.
    model_task_config : dict[str, int]
        Maps task name → number of model outputs (len(target_names)).
        Passed to get_pretrain_model.
    """
    task_target_names = {}
    model_task_config = {}
    for task, cfg in task_cfg_raw.items():
        if not isinstance(cfg, dict) or "target_names" not in cfg:
            raise ValueError(
                f"task_config.{task} must be a dict with a 'target_names' list, got: {cfg!r}"
            )
        names = cfg["target_names"]
        task_target_names[task] = names
        model_task_config[task] = len(names)
    return task_target_names, model_task_config


def build_loaders(
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    task_columns: list,
    config: dict,
    augmentor=None,
    device: str = "cpu",
) -> tuple[DataLoader, DataLoader]:
    data_config = config.get("data", {})
    batch_size = config["training"].get("batch_size", 64)
    num_workers = config["training"].get("num_workers", 4)
    pin_memory = device == "cuda"

    train_ds = PretrainDataset(
        df_train,
        task_columns=task_columns,
        temporal_dim=data_config.get("temporal_dim", 5000),
        mv_per_unit=data_config.get("mv_per_unit", 1.0),
        augmentor=augmentor,
    )
    val_ds = PretrainDataset(
        df_val,
        task_columns=task_columns,
        temporal_dim=data_config.get("temporal_dim", 5000),
        mv_per_unit=data_config.get("mv_per_unit", 1.0),
    )

    train_loader = DataLoader(
        train_ds,
        sampler=RandomSampler(train_ds),
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    logger.info("Train: %d  Val: %d", len(train_ds), len(val_ds))
    return train_loader, val_loader


def compute_pos_weights(
    df_train: pd.DataFrame,
    task_target_names: dict,
    max_weight: float = 50.0,
) -> dict:
    """Compute per-target positive class weights from the training split.

    For each binary target col, weight = n_negative / n_positive, clamped to
    [1, max_weight].  Demographic tasks (regression) are skipped.  Used as
    pos_weight in BCEWithLogitsLoss to counteract class imbalance.
    """
    pos_weights = {}
    for task, target_names in task_target_names.items():
        if task == "demographic":
            continue
        weights = []
        for col in target_names:
            if col in df_train.columns:
                valid = df_train[col].dropna()
                n_pos = float((valid == 1).sum())
                n_neg = float((valid == 0).sum())
                w = min(n_neg / max(n_pos, 1.0), max_weight)
            else:
                w = 1.0
            weights.append(w)
        pos_weights[task] = torch.tensor(weights, dtype=torch.float32)
        logger.info("pos_weights[%s]: %s", task, dict(zip(target_names, weights)))
    return pos_weights


def build_augmentor(aug_config: dict):
    if not aug_config:
        return None
    from fibrillate.data.augmentation import Augmentor

    return Augmentor(transforms=aug_config["transforms"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/pretrain.yaml")
    parser.add_argument("--cohort_csv", default="data/preprocessed/pretrain_cohort.csv")
    parser.add_argument("--output_dir", default="checkpoints/pretrain")
    parser.add_argument(
        "--device", default=None, help="Override device (cuda / mps / cpu)."
    )
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    seed = config.get("training", {}).get("seed", 42)
    set_seed(seed)

    if args.device:
        device = args.device
    elif torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    logger.info("Device: %s", device)

    # Derive task structure from config — single source of truth.
    model_config = config["model"]
    task_target_names, model_task_config = parse_task_config(
        model_config["task_config"]
    )
    all_target_cols = [col for names in task_target_names.values() for col in names]
    logger.info("Tasks: %s", {t: len(n) for t, n in task_target_names.items()})

    df_cohort = pd.read_csv(args.cohort_csv, low_memory=False)
    target_cols_present = [c for c in all_target_cols if c in df_cohort.columns]
    if target_cols_present:
        before = len(df_cohort)
        df_cohort = df_cohort[df_cohort[target_cols_present].notna().any(axis=1)]
        logger.info(
            "Label filter: %d → %d records (dropped %d all-NaN rows)",
            before,
            len(df_cohort),
            before - len(df_cohort),
        )
    df_train = df_cohort[df_cohort["split"] == "train"].reset_index(drop=True)
    df_val = df_cohort[df_cohort["split"] == "val"].reset_index(drop=True)

    aug_config = config.get("data", {}).get("augmentor")
    augmentor = build_augmentor(aug_config)

    train_loader, val_loader = build_loaders(
        df_train, df_val, all_target_cols, config, augmentor, device
    )

    model = get_pretrain_model(
        task_config=model_task_config,
        encoder=model_config.get("encoder", "senetv2_50"),
        use_lead_convs=model_config.get("use_lead_convs", True),
        num_channels=model_config.get("num_channels", 1),
        num_leads=model_config.get("num_leads", 12),
        width=model_config.get("width", 0.25),
        drop_rate=model_config.get("drop_rate", 0.2),
        fc_drop_rate=model_config.get("fc_drop_rate", 0.5),
        strides=model_config.get("strides"),
        kernel_sizes=model_config.get("kernel_sizes"),
    ).to(device)
    logger.info("Parameters: %s", f"{sum(p.numel() for p in model.parameters()):,}")

    model.pos_weights = compute_pos_weights(df_train, task_target_names)

    opt_config = config.get("optimizer", {})
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=opt_config.get("lr", 3e-4),
        betas=tuple(opt_config.get("betas", [0.9, 0.999])),
        weight_decay=opt_config.get("weight_decay", 1e-4),
    )

    train_config = config.get("training", {})
    num_epochs = train_config.get("epochs", 100)
    sched_config = config.get("scheduler", {})
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=sched_config.get("factor", 0.1),
        patience=sched_config.get("lr_patience", 3),
        min_lr=sched_config.get("min_lr", 1e-6),
    )

    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        device=device,
        task_target_names=task_target_names,
        scheduler=scheduler,
        patience=train_config.get("patience", 12),
        output_dir=args.output_dir,
        amp=(device == "cuda"),
        grad_clip=train_config.get("grad_clip", 0.0),
    )

    trainer.fit(train_loader, val_loader, num_epochs=num_epochs)
    logger.info("Pretraining complete. Outputs: %s", args.output_dir)


if __name__ == "__main__":
    main()
