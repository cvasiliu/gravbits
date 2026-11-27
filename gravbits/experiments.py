"""Does the self-learning gravity model find structure worth anything? Two label-free tests.

``learn``: stream bytes through ``OnlineGravity`` and report bits/byte per batch next to
adaptive byte models (order 0, 2) and real compressors. Value = it beats them, and its
curve falls as it learns.
``anomaly``: hide foreign segments in a stream; score each window by its code length
(surprise). Value = the gravity score separates them better (AUC) than order-2 bytes.
"""

from __future__ import annotations

import time

import numpy as np

from gravbits.backend import Backend, CpuBackend
from gravbits.codelength import byte_model_bits, compressor_bits
from gravbits.online import OnlineGravity


def windows(data: bytes, dim: int) -> np.ndarray:
    """Non-overlapping ``dim``-byte vectors; the tail (< dim bytes) is dropped."""
    n = len(data) // dim
    return np.frombuffer(data[: n * dim], dtype=np.uint8).reshape(n, dim)


def learn(
    data: bytes,
    dim: int = 4,
    batch: int = 2048,
    k_max: int = 256,
    seed: int = 0,
    backend: Backend | None = None,
    screen: float = 0.25,
    softening: float = 0.05,
) -> dict:
    """Learning curve and totals. ``batch`` counts vectors (batch * dim bytes per step).
    ``softening`` and ``screen`` (fractions of the data spread) set well resolution: on smooth
    data softening dominates, and a smaller value gives more, finer wells."""
    vecs = windows(data, dim)
    if len(vecs) == 0:
        raise ValueError(f"need at least {dim} bytes, got {len(data)}")
    used = data[: len(vecs) * dim]
    model = OnlineGravity(
        dim,
        k_max=k_max,
        softening=softening,
        screen=screen,
        seed=seed,
        backend=backend or CpuBackend(),
    )
    o0 = byte_model_bits(used, 0, batch * dim)
    o2 = byte_model_bits(used, 2, batch * dim)
    curve, grav_bits, t0 = [], np.empty(len(vecs)), time.monotonic()
    for lo in range(0, len(vecs), batch):
        bits = model.step(vecs[lo : lo + batch])
        grav_bits[lo : lo + len(bits)] = bits
        span = slice(lo * dim, (lo + len(bits)) * dim)
        curve.append(
            {
                "bytes_seen": (lo + len(bits)) * dim,
                "wells": len(model.centres),
                "gravity": float(bits.sum() / (len(bits) * dim)),
                "order0": float(o0[span].mean()),
                "order2": float(o2[span].mean()),
            }
        )
    n = len(used)
    return {
        "bytes": n,
        "dim": dim,
        "seconds": round(time.monotonic() - t0, 2),
        "backend": model.backend.name,
        "curve": curve,
        "total": {
            "gravity": float(grav_bits.sum() / n),
            "order0": float(o0.mean()),
            "order2": float(o2.mean()),
            **compressor_bits(used),
        },
        "model": model,
    }


def auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Area under the ROC curve via ranks (ties averaged); 0.5 = chance, 1.0 = perfect."""
    order = np.argsort(scores, kind="stable")
    ranks = np.empty(len(scores))
    ranks[order] = np.arange(1, len(scores) + 1)
    for v in np.unique(scores):  # average ranks of ties
        tie = scores == v
        ranks[tie] = ranks[tie].mean()
    pos = labels.astype(bool)
    n_pos, n_neg = int(pos.sum()), int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        raise ValueError("need both normal and anomalous windows")
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def inject(data: bytes, foreign: bytes, window: int, rate: float, seed: int = 0):
    """Replace a ``rate`` fraction of ``window``-byte windows with slices of ``foreign``."""
    rng = np.random.default_rng(seed)
    n = len(data) // window
    if n < 2 or len(foreign) < window:
        raise ValueError("data needs >= 2 windows and foreign >= 1 window")
    labels = np.zeros(n, dtype=bool)
    labels[rng.choice(n, size=max(1, int(rate * n)), replace=False)] = True
    buf = bytearray(data[: n * window])
    for w in np.flatnonzero(labels):
        start = int(rng.integers(0, len(foreign) - window + 1))
        buf[w * window : (w + 1) * window] = foreign[start : start + window]
    return bytes(buf), labels


def anomaly(
    data: bytes,
    foreign: bytes,
    dim: int = 4,
    window: int = 256,
    rate: float = 0.05,
    batch_windows: int = 16,
    seed: int = 0,
    backend: Backend | None = None,
) -> dict:
    """AUC of per-window surprise (code length) and foreignness (code length minus the
    window's own entropy), gravity vs order-2 bytes.

    One causal pass: each batch of windows is scored by the model learned so far, then
    learned from, so an anomaly is judged before the model has seen it."""
    if window % dim:
        raise ValueError(f"window ({window}) must be a multiple of dim ({dim})")
    mixed, labels = inject(data, foreign, window, rate, seed)
    model = OnlineGravity(dim, seed=seed, backend=backend or CpuBackend())
    vecs = windows(mixed, dim)
    step = batch_windows * (window // dim)
    bits = np.concatenate([model.step(vecs[lo : lo + step]) for lo in range(0, len(vecs), step)])
    grav = bits.reshape(len(labels), window // dim).sum(axis=1) / window
    o2 = byte_model_bits(mixed, 2, step * dim).reshape(len(labels), window).mean(axis=1)
    own = np.array([self_bits(mixed[i * window : (i + 1) * window]) for i in range(len(labels))])
    return {
        "windows": len(labels),
        "anomalous": int(labels.sum()),
        "auc_gravity": auc(grav, labels),
        "auc_order2": auc(o2, labels),
        "auc_gravity_foreign": auc(grav - own, labels),
        "auc_order2_foreign": auc(o2 - own, labels),
    }


def self_bits(window: bytes) -> float:
    """Empirical order-0 entropy of a window itself (bits/byte). Code length minus this is
    "foreignness": a low-entropy anomaly (zeros in text) is cheap to code yet foreign."""
    c = np.bincount(np.frombuffer(window, dtype=np.uint8), minlength=256)
    p = c[c > 0] / max(len(window), 1)
    return float(-(p * np.log2(p)).sum())
