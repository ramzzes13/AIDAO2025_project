#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from typing import Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, random_split

from src.config import TrainingConfig
from src.data import (
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    DataTransforms,
    FrameDataset,
    build_sequences,
    load_full_dataframe,
    save_metadata,
)
from src.models import MultiHeadTransformer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train transformer forecaster")
    parser.add_argument("--config", type=str, default=None, help="Optional JSON config")
    parser.add_argument("--test", action="store_true", help="Use small subset for smoke test")
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def setup_cfg(args: argparse.Namespace) -> TrainingConfig:
    cfg = TrainingConfig()
    if args.config:
        with open(args.config, "r", encoding="utf-8") as f:
            overrides = json.load(f)
        for key, value in overrides.items():
            setattr(cfg, key, value)

    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda" and device.index is not None:
        torch.cuda.set_device(device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    cfg.ensure_dirs()
    return cfg


def maybe_subset(
    sequences: np.ndarray, targets: np.ndarray, ratio: float = 0.1
) -> Tuple[np.ndarray, np.ndarray]:
    if ratio >= 1.0:
        return sequences, targets
    n_samples = len(sequences)
    idx = np.random.choice(n_samples, int(n_samples * ratio), replace=False)
    return sequences[idx], targets[idx]


def main() -> None:
    args = parse_args()
    cfg = setup_cfg(args)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    print("Loading data...")
    df = load_full_dataframe(cfg)

    sequences, targets, id_index = build_sequences(
        df,
        history=cfg.history_length,
        feature_cols=FEATURE_COLUMNS,
        target_col=TARGET_COLUMN,
    )

    if args.test:
        sequences, targets = maybe_subset(sequences, targets, ratio=0.05)

    transforms = DataTransforms.fit(sequences.copy(), targets.copy())
    sequences, targets = transforms.transform(sequences, targets)

    dataset = FrameDataset(sequences.astype(np.float32), targets.astype(np.float32))
    n_val = max(len(dataset) // 10, 1)
    n_train = len(dataset) - n_val
    train_ds, val_ds = random_split(
        dataset,
        lengths=[n_train, n_val],
        generator=torch.Generator().manual_seed(cfg.seed),
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=True,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = MultiHeadTransformer(
        num_features=len(FEATURE_COLUMNS),
        d_model=cfg.d_model,
        n_heads=cfg.n_heads,
        num_layers=cfg.num_layers,
        dim_feedforward=cfg.dim_feedforward,
        dropout=cfg.dropout,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(cfg.max_epochs - cfg.warmup_epochs, 1)
    )
    criterion = torch.nn.MSELoss()

    best_val = float("inf")
    patience = 0

    for epoch in range(cfg.max_epochs):
        model.train()
        train_loss = 0.0
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            optimizer.zero_grad(set_to_none=True)
            preds = model(batch_x)
            loss = criterion(preds, batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip_norm)
            optimizer.step()
            train_loss += loss.item() * batch_x.size(0)

        train_loss /= len(train_loader.dataset)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x = batch_x.to(device)
                batch_y = batch_y.to(device)
                preds = model(batch_x)
                loss = criterion(preds, batch_y)
                val_loss += loss.item() * batch_x.size(0)
        val_loss /= len(val_loader.dataset)

        if epoch >= cfg.warmup_epochs:
            scheduler.step()

        print(
            f"Epoch {epoch+1}/{cfg.max_epochs} - train {train_loss:.6f} - val {val_loss:.6f}",
            flush=True,
        )

        if val_loss < best_val:
            best_val = val_loss
            patience = 0
            torch.save(model.state_dict(), cfg.model_path)
        else:
            patience += 1
            if patience >= cfg.early_stopping_patience:
                print("Early stopping triggered")
                break

    transforms.save(cfg)
    save_metadata(cfg, FEATURE_COLUMNS, id_index)


if __name__ == "__main__":
    main()

