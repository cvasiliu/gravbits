"""Synthetic multichannel telemetry with known anomalies (for the demo and the tests)."""

from __future__ import annotations

import numpy as np


def regimes(n: int, seed: int = 0) -> np.ndarray:
    """3 channels switching between two operating states, plus noise."""
    rng = np.random.default_rng(seed)
    state = (np.arange(n) // 50) % 2
    base = np.where(state[:, None] == 0, [0.0, 1.0, -1.0], [2.0, -1.0, 1.0])
    return base + rng.normal(0, 0.1, (n, 3))


def joint_anomalies(seed: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """``regimes`` with three noisy 40-step segments at [2, 1, 1]: every channel's value is
    normal on its own, the combination never occurs in the train part."""
    rng = np.random.default_rng(seed)
    data, labels = regimes(3000), np.zeros(3000, dtype=bool)
    for lo in (1300, 1900, 2500):
        data[lo : lo + 40] = [2.0, 1.0, 1.0] + rng.normal(0, 0.1, (40, 3))
        labels[lo : lo + 40] = True
    return data, labels
