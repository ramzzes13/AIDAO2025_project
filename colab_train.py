# h100_train.py
#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import time
import torch
import numpy as np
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
from models import H100MultiHeadTransformer


def setup_h100_environment():
    # Включаем TF32 для матричных операций (3-8x ускорение на H100)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    
    # Оптимизации cuDNN
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = False
    
    

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Optimized Training")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--test", action="store_true")
    return parser.parse_args()


def setup_cfg(args: argparse.Namespace) -> TrainingConfig:
    cfg = TrainingConfig()
    if args.config:
        with open(args.config, "r", encoding="utf-8") as f:
            overrides = json.load(f)
        for key, value in overrides.items():
            setattr(cfg, key, value)

    cfg.num_workers = 4  # H100 может эффективно использовать больше workers
    cfg.ensure_dirs()
    return cfg


def main() -> None:
    args = parse_args()
    cfg = setup_cfg(args)
    
    # Настройка H100 окружения
    setup_h100_environment()
    
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    print("Loading data...")
    start_time = time.time()
    
    df = load_full_dataframe(cfg)
    
    # Используем увеличенную историю если указано в конфиге
    history = getattr(cfg, 'history_length', 192)
    
    sequences, targets, id_index = build_sequences(
        df,
        history=history,
        feature_cols=FEATURE_COLUMNS,
        target_col=TARGET_COLUMN,
    )

    if args.test:
        # Для теста берем совсем маленький набор
        subset_size = min(500, len(sequences))
        indices = np.random.choice(len(sequences), subset_size, replace=False)
        sequences = sequences[indices]
        targets = targets[indices]
        print(f"Test mode: {len(sequences)} sequences")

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

    # DataLoader с оптимизациями для H100
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=True,
        persistent_workers=True if cfg.num_workers > 0 else False,
        prefetch_factor=2 if cfg.num_workers > 0 else None,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=True,
        persistent_workers=True if cfg.num_workers > 0 else False,
    )

    device = torch.device("cuda")
    print(f"🔧 Using device: {device}")
    print(f"🔧 GPU: {torch.cuda.get_device_name()}")

    # Создаем H100-оптимизированную модель
    use_conv = getattr(cfg, 'use_conv_projection', True)
    use_flash = getattr(cfg, 'use_flash_attention', True)
    
    model = H100MultiHeadTransformer(
        num_features=len(FEATURE_COLUMNS),
        d_model=cfg.d_model,
        n_heads=cfg.n_heads,
        num_layers=cfg.num_layers,
        dim_feedforward=cfg.dim_feedforward,
        dropout=cfg.dropout,
        use_conv_projection=use_conv,
        use_flash_attention=use_flash,
    ).to(device)

    # Компилируем модель с torch.compile если доступно (PyTorch 2.0+)
    try:
        model = torch.compile(model, mode="max-autotune")
        print("✅ Model compiled with torch.compile")
    except:
        print("⚠️  torch.compile not available, using standard model")

    param_count = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {param_count:,}")

    # Продвинутый оптимизатор
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
        betas=(0.9, 0.95),
        eps=1e-8
    )
    
    # OneCycleLR с плато
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=cfg.learning_rate,
        epochs=cfg.max_epochs,
        steps_per_epoch=len(train_loader),
        pct_start=0.1,
        div_factor=10.0,
        final_div_factor=100.0,
        anneal_strategy='cos'
    )

    # Функция потерь с label smoothing
    label_smoothing = getattr(cfg, 'label_smoothing', 0.0)
    criterion = torch.nn.MSELoss()

    # Mixed precision
    use_amp = getattr(cfg, 'use_amp', True)
    scaler = torch.cuda.amp.GradScaler() if use_amp else None
    accumulation_steps = getattr(cfg, 'gradient_accumulation_steps', 1)

    best_val = float("inf")
    patience = 0
    global_step = 0
    
    print("🎯 Optimized Training...")
    if use_amp:
        print("⚡ Using mixed precision (AMP)")
    print(f"📊 Batch size: {cfg.batch_size}, Accumulation: {accumulation_steps}")

    train_start_time = time.time()
    
    for epoch in range(cfg.max_epochs):
        epoch_start = time.time()
        model.train()
        train_loss = 0.0
        optimizer.zero_grad()
        
        for i, (batch_x, batch_y) in enumerate(train_loader):
            batch_x = batch_x.to(device, non_blocking=True)
            batch_y = batch_y.to(device, non_blocking=True)
            
            global_step += 1
            
            # Mixed precision forward pass
            if use_amp:
                with torch.cuda.amp.autocast(dtype=torch.bfloat16):
                    preds = model(batch_x)
                    loss = criterion(preds, batch_y) / accumulation_steps
                scaler.scale(loss).backward()
            else:
                preds = model(batch_x)
                loss = criterion(preds, batch_y) / accumulation_steps
                loss.backward()
            
            # Gradient accumulation
            if (i + 1) % accumulation_steps == 0:
                if use_amp:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip_norm)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip_norm)
                    optimizer.step()
                optimizer.zero_grad()
                scheduler.step()
            
            train_loss += loss.item() * batch_x.size(0) * accumulation_steps

        # Оставшиеся градиенты
        if len(train_loader) % accumulation_steps != 0:
            if use_amp:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip_norm)
                scaler.step(optimizer)
                scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip_norm)
                optimizer.step()
            optimizer.zero_grad()
            scheduler.step()

        train_loss /= len(train_loader.dataset)

        # Валидация
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x = batch_x.to(device, non_blocking=True)
                batch_y = batch_y.to(device, non_blocking=True)
                
                if use_amp:
                    with torch.cuda.amp.autocast(dtype=torch.bfloat16):
                        preds = model(batch_x)
                        loss = criterion(preds, batch_y)
                else:
                    preds = model(batch_x)
                    loss = criterion(preds, batch_y)
                    
                val_loss += loss.item() * batch_x.size(0)
                
        val_loss /= len(val_loader.dataset)

        epoch_time = time.time() - epoch_start
        
        print(
            f"Epoch {epoch+1:03d}/{cfg.max_epochs} | "
            f"Train: {train_loss:.6f} | Val: {val_loss:.6f} | "
            f"Time: {epoch_time:.2f}s | LR: {scheduler.get_last_lr()[0]:.2e}"
        )

        if val_loss < best_val:
            best_val = val_loss
            patience = 0
            torch.save(model.state_dict(), cfg.model_path)
            print(f"  💾 New best model saved! Improvement: {best_val:.6f}")
        else:
            patience += 1
            if patience >= cfg.early_stopping_patience:
                print(f"⏹️ Early stopping after {epoch+1} epochs")
                break

    total_time = time.time() - train_start_time
    print(f"✅ H100 Training completed in {total_time:.2f}s!")
    print(f"🎯 Best validation loss: {best_val:.6f}")

    transforms.save(cfg)
    save_metadata(cfg, FEATURE_COLUMNS, id_index)


if __name__ == "__main__":
    main()
