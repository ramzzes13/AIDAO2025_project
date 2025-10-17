from __future__ import annotations

from math import ceil
from typing import Iterable, List, Sequence, Tuple

import numpy as np

try:
    from config import TrainingConfig
except ImportError:
    from src.config import TrainingConfig


def binary_entropy(x: float) -> float:
    x = float(np.clip(x, 1e-8, 1 - 1e-8))
    return -x * np.log2(x) - (1 - x) * np.log2(1 - x)


def select_code_rate(
    e_mu: float,
    cfg: TrainingConfig,
) -> Tuple[float, int, int]:
    r_candidate = 1 - binary_entropy(e_mu) * cfg.f_ec
    best_rate = cfg.valid_rates[0]
    s_n = cfg.parity_total
    p_n = 0

    for rate in cfg.valid_rates:
        p_n = int(
            ceil(
                (1 - rate) * cfg.frame_length
                - (1 - r_candidate) * (cfg.frame_length - cfg.parity_total)
            )
        )
        s_n = cfg.parity_total - p_n
        if p_n >= 0 and s_n >= 0:
            best_rate = rate
            break

    return round(best_rate, 2), int(s_n), int(p_n)


def apply_ema(values: Sequence[float], alpha: float) -> np.ndarray:
    ema = []
    prev = None
    for val in values:
        val = float(val)
        if prev is None:
            prev = val
        else:
            prev = alpha * val + (1 - alpha) * prev
        ema.append(prev)
    return np.array(ema, dtype=np.float32)

