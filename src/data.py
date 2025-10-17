from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler
import torch
from torch.utils.data import Dataset

try:
    from config import TrainingConfig
except ImportError:
    from src.config import TrainingConfig


FEATURE_COLUMNS: List[str] = [
    "E_mu_Z",
    "E_mu_X",
    "E_nu1_X",
    "E_nu2_X",
    "E_nu1_Z",
    "E_nu2_Z",
    "N_mu_X",
    "N_mu_Z",
    "N_nu1_X",
    "N_nu1_Z",
    "N_nu2_X",
    "N_nu2_Z",
    "M_mu_XX",
    "M_mu_XZ",
    "M_mu_X",
    "M_mu_ZZ",
    "M_mu_Z",
    "M_nu1_XX",
    "M_nu1_X",
    "M_nu1_ZZ",
    "M_nu1_Z",
    "M_nu2_XX",
    "M_nu2_X",
    "M_nu2_ZZ",
    "M_nu2_Z",
    "bayesImVoltage",
    "opticalPower",
    "polarizerVoltages[0]",
    "polarizerVoltages[1]",
    "polarizerVoltages[2]",
    "polarizerVoltages[3]",
    "temp_1",
    "biasVoltage_1",
    "temp_2",
    "biasVoltage_2",
    "nTot",
    "synErr",
    "N_EC_rounds",
]


TARGET_COLUMN = "E_mu_Z"


def load_full_dataframe(cfg: TrainingConfig) -> pd.DataFrame:
    column_names = [
        "block_id",
        "frame_idx",
        "E_mu_Z",
        "E_mu_phys_est",
        "E_mu_X",
        "E_nu1_X",
        "E_nu2_X",
        "E_nu1_Z",
        "E_nu2_Z",
        "N_mu_X",
        "M_mu_XX",
        "M_mu_XZ",
        "M_mu_X",
        "N_mu_Z",
        "M_mu_ZZ",
        "M_mu_Z",
        "N_nu1_X",
        "M_nu1_XX",
        "M_nu1_XZ",
        "M_nu1_X",
        "N_nu1_Z",
        "M_nu1_ZZ",
        "M_nu1_Z",
        "N_nu2_X",
        "M_nu2_XX",
        "M_nu2_XZ",
        "M_nu2_X",
        "N_nu2_Z",
        "M_nu2_ZZ",
        "M_nu2_Z",
        "nTot",
        "bayesImVoltage",
        "opticalPower",
        "polarizerVoltages[0]",
        "polarizerVoltages[1]",
        "polarizerVoltages[2]",
        "polarizerVoltages[3]",
        "temp_1",
        "biasVoltage_1",
        "temp_2",
        "biasVoltage_2",
        "synErr",
        "N_EC_rounds",
        "maintenance_flag",
        "estimator_name",
        "f_EC",
        "E_mu_Z_est",
        "R",
        "s",
        "p",
    ]

    df = pd.read_csv(cfg.data_path, header=None, names=column_names)
    df = df.sort_values(["block_id", "frame_idx"]).reset_index(drop=True)

    for col in FEATURE_COLUMNS:
        df[col] = df.groupby("block_id")[col].transform(lambda group: group.ffill().bfill())

    df[FEATURE_COLUMNS] = df[FEATURE_COLUMNS].fillna(0.0)
    return df


def load_target_pairs(cfg: TrainingConfig) -> pd.DataFrame:
    column_names = ["block_id", "frame_idx"] + [f"col_{i}" for i in range(48)]
    target_df = pd.read_csv(cfg.target_path, header=None, names=column_names)
    return target_df[["block_id", "frame_idx"]]


def build_sequences(
    df: pd.DataFrame,
    history: int,
    feature_cols: Sequence[str],
    target_col: str,
    target_pairs: Sequence[Tuple[int, int]] | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    
    if target_pairs is not None:
        order_map = {tuple(pair): idx for idx, pair in enumerate(target_pairs)}
        sequences = [None] * len(target_pairs)
        targets = [None] * len(target_pairs)
        id_index = [None] * len(target_pairs)
    else:
        sequences = []
        targets = []
        id_index = []

    # Предварительно вычисляем общее количество последовательностей
    total_sequences = 0
    for block_id, block_df in df.groupby("block_id", sort=False):
        total_sequences += len(block_df)
    
    # Предварительно аллоцируем массивы (более эффективно чем append)
    if target_pairs is None:
        sequences = np.zeros((total_sequences, history, len(feature_cols)), dtype=np.float32)
        targets = np.zeros((total_sequences, 1), dtype=np.float32)
        id_index = np.zeros((total_sequences, 2), dtype=np.int32)
        current_idx = 0

    for block_id, block_df in df.groupby("block_id", sort=False):
        block_df = block_df.sort_values("frame_idx")
        block_features = block_df[feature_cols].to_numpy(dtype=np.float32)
        block_target = block_df[target_col].to_numpy(dtype=np.float32)

        if block_features.shape[0] == 0:
            continue

        # Кэшируем паддинг для этого блока
        padding_cache = {}
        
        for i in range(len(block_df)):
            start_idx = max(0, i - history)
            window = block_features[start_idx : i + 1]
            
            if window.shape[0] < history:
                # Используем кэш для паддинга
                cache_key = (start_idx, window.shape[0])
                if cache_key not in padding_cache:
                    pad_row = (
                        block_features[start_idx : start_idx + 1]
                        if start_idx < block_features.shape[0]
                        else block_features[0:1]
                    )
                    if pad_row.shape[0] == 0:
                        pad_row = block_features[0:1]
                    pad = np.repeat(pad_row, history - window.shape[0], axis=0)
                    padding_cache[cache_key] = pad
                else:
                    pad = padding_cache[cache_key]
                window = np.vstack([pad, window])
            window = window[-history:]

            row = block_df.iloc[i]
            pair = (int(row.block_id), int(row.frame_idx))

            if target_pairs is not None:
                idx = order_map.get(pair)
                if idx is None:
                    continue
                sequences[idx] = window
                targets[idx] = block_target[i : i + 1]
                id_index[idx] = pair
            else:
                sequences[current_idx] = window
                targets[current_idx] = block_target[i : i + 1]
                id_index[current_idx] = pair
                current_idx += 1

    # ... остальной код без изменений

    if target_pairs is not None:
        if any(seq is None for seq in sequences):
            missing = [target_pairs[i] for i, seq in enumerate(sequences) if seq is None]
            raise ValueError(f"Missing sequences for target pairs: {missing[:5]}")
        sequences_np = np.stack(sequences, axis=0)  # type: ignore[arg-type]
        targets_np = np.stack(targets, axis=0)  # type: ignore[arg-type]
        id_index_np = np.array(id_index, dtype=np.int64)  # type: ignore[arg-type]
        return sequences_np, targets_np, id_index_np

    return (
        np.stack(sequences, axis=0),
        np.stack(targets, axis=0),
        np.array(id_index, dtype=np.int64),
    )


class FrameDataset(Dataset):
    def __init__(self, sequences: np.ndarray, targets: np.ndarray):
        self.sequences = torch.from_numpy(sequences)
        self.targets = torch.from_numpy(targets)

    def __len__(self) -> int:
        return self.sequences.shape[0]

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.sequences[index], self.targets[index]


@dataclass
class DataTransforms:
    feature_scaler: RobustScaler
    target_scaler: RobustScaler

    @classmethod
    def fit(
        cls, sequences: np.ndarray, targets: np.ndarray
    ) -> "DataTransforms":
        feature_scaler = RobustScaler()
        
        # Используем каждую 10-ю последовательность для экономии памяти
        n_samples = sequences.shape[0]
        stride = max(1, n_samples // 10000)  # Используем не более 10k samples для fitting
        
        indices = np.arange(0, n_samples, stride)
        sample_sequences = sequences[indices]
        
        n_samples_sample, n_timesteps, n_features = sample_sequences.shape
        reshaped = sample_sequences.reshape(-1, n_features)
        feature_scaler.fit(reshaped)
        
        # Применяем к всем данным
        n_samples_full, n_timesteps, n_features = sequences.shape
        reshaped_full = sequences.reshape(-1, n_features)
        transformed = feature_scaler.transform(reshaped_full)
        sequences[:, :, :] = transformed.reshape(n_samples_full, n_timesteps, n_features)

        target_scaler = RobustScaler()
        # Аналогично для targets
        sample_targets = targets[indices]
        target_scaler.fit(sample_targets)
        targets[:, :] = target_scaler.transform(targets)

        return cls(feature_scaler, target_scaler)
    def transform(
        self, sequences: np.ndarray, targets: np.ndarray | None = None
    ) -> Tuple[np.ndarray, np.ndarray | None]:
        n_samples, n_timesteps, n_features = sequences.shape
        reshaped = sequences.reshape(-1, n_features)
        transformed = self.feature_scaler.transform(reshaped)
        sequences_out = transformed.reshape(n_samples, n_timesteps, n_features)

        if targets is not None:
            targets_out = self.target_scaler.transform(targets)
        else:
            targets_out = None

        return sequences_out, targets_out

    def inverse_targets(self, targets: np.ndarray) -> np.ndarray:
        return self.target_scaler.inverse_transform(targets)

    def save(self, cfg: TrainingConfig) -> None:
        with open(cfg.feature_scaler_path, "wb") as f:
            import pickle

            pickle.dump(self.feature_scaler, f)

        with open(cfg.target_scaler_path, "wb") as f:
            import pickle

            pickle.dump(self.target_scaler, f)

    @classmethod
    def load(cls, cfg: TrainingConfig) -> "DataTransforms":
        import pickle

        with open(cfg.feature_scaler_path, "rb") as f:
            feature_scaler = pickle.load(f)

        with open(cfg.target_scaler_path, "rb") as f:
            target_scaler = pickle.load(f)

        return cls(feature_scaler, target_scaler)


def save_metadata(
    cfg: TrainingConfig,
    feature_cols: Sequence[str],
    id_index: np.ndarray,
) -> None:
    cfg.ensure_dirs()
    metadata = {
        "history_length": cfg.history_length,
        "feature_columns": list(feature_cols),
        "id_index": id_index.tolist(),
    }
    metadata_path = cfg.artefact_dir / "metadata.json"
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

# В data.py добавляем новые функции

def create_advanced_features(df: pd.DataFrame) -> pd.DataFrame:
    """Создание дополнительных инженерных признаков"""
    print("🛠️ Creating advanced features...")
    
    # Создаем копию чтобы избежать предупреждений
    df = df.copy()
    
    # Временные признаки
    df['frame_velocity'] = df.groupby('block_id')['frame_idx'].diff().fillna(0)
    df['time_since_block_start'] = df.groupby('block_id')['frame_idx'].transform(
        lambda x: x - x.min()
    )
    
    # Статистические признаки по скользящему окну
    for col in ['E_mu_Z', 'E_mu_X', 'opticalPower']:
        df[f'{col}_rolling_mean_10'] = df.groupby('block_id')[col].transform(
            lambda x: x.rolling(10, min_periods=1).mean()
        )
        df[f'{col}_rolling_std_10'] = df.groupby('block_id')[col].transform(
            lambda x: x.rolling(10, min_periods=1).std().fillna(0)
        )
        df[f'{col}_trend'] = df.groupby('block_id')[col].transform(
            lambda x: x.diff(5).fillna(0)  # тренд за 5 шагов
        )
    
    # Взаимодействия признаков
    df['power_temp_interaction'] = df['opticalPower'] * df['temp_1']
    df['voltage_ratio'] = df['biasVoltage_1'] / (df['biasVoltage_2'] + 1e-8)
    
    print(f"✅ Advanced features created. New columns: {[col for col in df.columns if col not in FEATURE_COLUMNS]}")
    return df


# Обновляем FEATURE_COLUMNS чтобы включить новые признаки
ENHANCED_FEATURE_COLUMNS = FEATURE_COLUMNS + [
    'frame_velocity', 'time_since_block_start',
    'E_mu_Z_rolling_mean_10', 'E_mu_Z_rolling_std_10', 'E_mu_Z_trend',
    'E_mu_X_rolling_mean_10', 'E_mu_X_rolling_std_10', 'E_mu_X_trend',
    'opticalPower_rolling_mean_10', 'opticalPower_rolling_std_10', 'opticalPower_trend',
    'power_temp_interaction', 'voltage_ratio'
]

# Модифицируем load_full_dataframe для использования расширенных признаков
def load_full_dataframe_enhanced(cfg: TrainingConfig) -> pd.DataFrame:
    """Загрузка данных с расширенными признаками"""
    df = load_full_dataframe(cfg)  # используем существующую функцию
    df = create_advanced_features(df)  # добавляем расширенные признаки
    return df
