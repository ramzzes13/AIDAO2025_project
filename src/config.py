from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List


@dataclass(slots=True)
class TrainingConfig:
    """Configuration container for model training.

    Values here are intentionally verbose to make it explicit how the
    experiment is configured. Everything is driven from this dataclass so the
    training and inference scripts stay minimal.
    """

    # Data paths
    data_path: Path = Path("frames_errors.csv")
    target_path: Path = Path("frames_errors_target.csv")

    # Output artefacts
    artefact_dir: Path = Path("artifacts")
    model_path: Path = Path("artifacts/multitask_transformer.pt")
    feature_scaler_path: Path = Path("artifacts/feature_scaler.pkl")
    target_scaler_path: Path = Path("artifacts/target_scaler.pkl")
    submission_path: Path = Path("artifacts/submission.csv")

    # Sequence configuration
    history_length: int = 192
    prediction_horizon: int = 1

    # Model
    d_model: int = 1024
    n_heads: int = 16
    num_layers: int = 12
    dim_feedforward: int = 4096
    dropout: float = 0.1
    use_conv_projection = True

    # Optimisation
    batch_size: int = 256
    learning_rate: float = 5e-4
    weight_decay: float = 1e-6
    max_epochs: int = 300
    early_stopping_patience: int = 30
    grad_clip_norm: float = 0.5
    warmup_epochs: int = 20
    use_amp: bool = True
    use_tf32: bool = True
    use_flash_attention: bool = True
    gradient_accumulation_steps: int =  1

    label_smoothing: float = 0.05,
    stochastic_depth: float = 0.1
    
    # Distributed training
    num_workers: int = 6
    backend: str = "nccl"

    # Targets and constraints
    valid_rates: List[float] = field(
        default_factory=lambda: [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90]
    )
    parity_total: int = 4800
    frame_length: int = 32000

    # Code-rate heuristic
    ema_alpha: float = 0.33
    f_ec: float = 1.15

    # Misc
    seed: int = 42

    def ensure_dirs(self) -> None:
        self.artefact_dir.mkdir(parents=True, exist_ok=True)


