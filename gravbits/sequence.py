"""Sequence models over well ids: the long-range memory the order-1 well model lacks.

The gravity wells are the vocabulary; a sequence model predicts the next well from the
previous ones. Generation = sample well ids from the sequence model, then render each well
as bytes (``WellModel.render``). Every model here exposes the same three calls:
    fit(ids)            learn from a training sequence
    bits(ids) -> array  causal code length of each id (the model keeps learning as it goes)
    sample(n, rng, history) -> ids
``ContextModel`` (numpy, exact, online) blends contexts of order 0..K Witten-Bell style;
``gravbits.neural.GRUModel`` (PyTorch, fp32) learns longer patterns. Compare them with
``evaluate`` on held-out bits and on statistics of what they generate.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np


class ContextModel:
    """Witten-Bell interpolated context model over an alphabet of ``n_ids`` symbols:
    p_k(s) = (c_k(s) + u_k * p_{k-1}(s)) / (n_k + u_k), with c_k the counts after the
    last k ids, n_k their total and u_k the number of distinct symbols seen there; p_{-1}
    is uniform. Exact and causal: ``bits`` scores each id before counting it."""

    def __init__(self, n_ids: int, order: int = 4) -> None:
        if n_ids < 1 or order < 0:
            raise ValueError(f"need n_ids >= 1 and order >= 0, got {n_ids}, {order}")
        self.n, self.order = n_ids, order
        self.counts: list[defaultdict[tuple[int, ...], np.ndarray]] = [
            defaultdict(lambda: np.zeros(self.n)) for _ in range(order + 1)
        ]
        self.history: list[int] = []

    def _dist(self, history: list[int]) -> np.ndarray:
        p = np.full(self.n, 1.0 / self.n)
        for k in range(0, min(self.order, len(history)) + 1):
            ctx = tuple(history[len(history) - k :]) if k else ()
            c = self.counts[k].get(ctx)
            if c is None:
                break  # longer contexts are unseen too
            total, distinct = c.sum(), np.count_nonzero(c)
            p = (c + distinct * p) / (total + distinct)
        return p

    def _count(self, history: list[int], s: int) -> None:
        for k in range(0, min(self.order, len(history)) + 1):
            ctx = tuple(history[len(history) - k :]) if k else ()
            self.counts[k][ctx][s] += 1

    def fit(self, ids: np.ndarray) -> ContextModel:
        self.bits(ids)
        return self

    def bits(self, ids: np.ndarray) -> np.ndarray:
        out = np.empty(len(ids))
        for t, s in enumerate(np.asarray(ids, dtype=np.int64)):
            if not 0 <= s < self.n:
                raise ValueError(f"id {s} outside 0..{self.n - 1}")
            out[t] = -np.log2(self._dist(self.history)[s])
            self._count(self.history, int(s))
            self.history.append(int(s))
            self.history = self.history[-self.order :] if self.order else []
        return out

    def sample(
        self, n: int, rng: np.random.Generator, history: list[int] | None = None
    ) -> np.ndarray:
        h = list(self.history if history is None else history)[-self.order :] if self.order else []
        out = np.empty(n, dtype=np.int64)
        for t in range(n):
            out[t] = s = int(rng.choice(self.n, p=self._dist(h)))
            if self.order:
                h = (h + [s])[-self.order :]
        return out


def autocorr(x: np.ndarray, lag: int) -> float:
    x = np.asarray(x, dtype=np.float64) - np.mean(x)
    return float((x[:-lag] * x[lag:]).mean() / x.var()) if x.var() > 0 else 0.0


def stats(vecs: np.ndarray, lags: tuple[int, ...]) -> dict[str, float]:
    """Statistics generation must reproduce: per-moment, cross-channel, rhythm, jerkiness."""
    v = np.asarray(vecs, dtype=np.float64)
    out = {
        "mean": float(v.mean()),
        "std": float(v.std()),
        "jerk": float(np.abs(np.diff(v[:, 0])).mean()),
    }
    if v.shape[1] > 1:
        out["corr01"] = float(np.corrcoef(v[:, 0], v[:, 1])[0, 1])
    for lag in lags:
        out[f"ac{lag}"] = autocorr(v[:, 0], lag)
    return out
