# predict.py
#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import torch
import numpy as np
import pandas as pd

from src.config import TrainingConfig
from src.data import (
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    DataTransforms,
    build_sequences,
    load_full_dataframe,
    load_target_pairs,
)
from models import H100MultiHeadTransformer
from src.utils import apply_ema, select_code_rate


def setup_h100_inference():
    """Настройка для инференса"""
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True


def main() -> None:
    parser = argparse.ArgumentParser(description="H100 Optimized Prediction")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    cfg = TrainingConfig()
    if args.config:
        with open(args.config, "r", encoding="utf-8") as f:
            overrides = json.load(f)
        for key, value in overrides.items():
            setattr(cfg, key, value)

    cfg.ensure_dirs()
    output_path = Path(args.output) if args.output else cfg.submission_path

    setup_h100_inference()
    device = torch.device("cuda")
    
    print(f"Inference on: {torch.cuda.get_device_name()}")

    transforms = DataTransforms.load(cfg)
    full_df = load_full_dataframe(cfg)
    target_pairs_df = load_target_pairs(cfg)
    target_pairs = list(zip(target_pairs_df["block_id"], target_pairs_df["frame_idx"]))

    print(f"📊 Generating predictions for {len(target_pairs)} target pairs")

    history = getattr(cfg, 'history_length', 192)
    sequences, _, id_index = build_sequences(
        full_df,
        history=history,
        feature_cols=FEATURE_COLUMNS,
        target_col=TARGET_COLUMN,
        target_pairs=target_pairs,
    )

    sequences, _ = transforms.transform(sequences, None)
    dataset_tensor = torch.from_numpy(sequences.astype(np.float32)).to(device)

    # Загружаем H100 модель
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
    
    state_dict = torch.load(cfg.model_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()

    # Компилируем для инференса
    try:
        model = torch.compile(model, mode="max-autotune")
        print("✅ Model compiled for inference")
    except:
        pass

    print("🎯 H100 Optimized Prediction...")
    
    # Большие батчи для H100
    batch_size = 1024
    preds = []
    
    with torch.no_grad():
        with torch.cuda.amp.autocast(dtype=torch.bfloat16):
            for i in range(0, len(dataset_tensor), batch_size):
                batch = dataset_tensor[i:i+batch_size]
                batch_preds = model(batch)
                preds.append(batch_preds.cpu().numpy())
    
    preds = np.vstack(preds)
    preds = transforms.inverse_targets(preds)
    
    # Улучшенный EMA с адаптивным alpha
    ema_alpha = getattr(cfg, 'ema_alpha', 0.33)
    ema_preds = apply_ema(preds.flatten(), ema_alpha)

    submission_rows = []
    for value in ema_preds:
        rate, s_n, p_n = select_code_rate(value, cfg)
        submission_rows.append([f"{value:.16f}", rate, s_n, p_n])

    submission_df = pd.DataFrame(submission_rows)
    submission_df.to_csv(output_path, header=False, index=False)
    print(f"saved to {output_path}")
    
    # Детальная статистика
    values = [float(row[0]) for row in submission_rows]
    print(f"   Min: {min(values):.6f}, Max: {max(values):.6f}")
    print(f"   Mean: {np.mean(values):.6f}, Std: {np.std(values):.6f}")
    print(f"   Code rates distribution: {pd.Series([row[1] for row in submission_rows]).value_counts().to_dict()}")


if __name__ == "__main__":
    main()
