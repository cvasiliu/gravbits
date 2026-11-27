"""Compare sequence models over gravity wells: held-out bits and what they generate.

Pipeline: learn wells on the first ``train`` fraction of the data (``OnlineGravity`` via
``learn``), freeze them, map every vector to its nearest well id, fit each sequence model
on the training ids, then on the held-out tail report (a) bits per id and (b) statistics
of a generated stream of the same length against the real tail (``sequence.stats``).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from gravbits.experiments import learn, windows
from gravbits.gravity import nearest
from gravbits.sequence import ContextModel, stats


def evaluate(
    data: bytes,
    dim: int = 3,
    orders: tuple[int, ...] = (1, 4, 8),
    neural: bool = False,
    train: float = 0.8,
    lags: tuple[int, ...] = (1, 10, 50, 157),
    seed: int = 0,
    neural_kwargs: dict[str, Any] | None = None,
    screen: float = 0.25,
    softening: float = 0.05,
) -> dict[str, Any]:
    vecs = windows(data, dim)
    cut = int(len(vecs) * train)
    if cut < 2 or len(vecs) - cut < max(lags) + 2:
        raise ValueError(f"need more data: {len(vecs)} vectors for train={train}, lags={lags}")
    res = learn(vecs[:cut].tobytes(), dim=dim, seed=seed, screen=screen, softening=softening)
    wells = res["model"]
    ids_train = nearest(vecs[:cut].astype(float), wells.centres)
    ids_test = nearest(vecs[cut:].astype(float), wells.centres)
    rng = np.random.default_rng(seed)

    models: dict[str, Any] = {f"context-{k}": ContextModel(len(wells.centres), k) for k in orders}
    if neural:
        from gravbits.neural import GRUModel  # optional extra: uv sync --extra nn

        models["gru"] = GRUModel(len(wells.centres), seed=seed, **(neural_kwargs or {}))
    rows = {"real": stats(vecs[cut:], lags)}
    bits: dict[str, float] = {}
    for name, m in models.items():
        m.fit(ids_train)
        bits[name] = float(np.mean(m.bits(ids_test)))
        gen_ids = m.sample(len(ids_test), rng, history=list(ids_train[-64:]))
        rows[name] = stats(wells.model.render(gen_ids, wells.centres, rng), lags)
    return {
        "wells": len(wells.centres),
        "test_ids": len(ids_test),
        "bits_per_id": bits,
        "stats": rows,
    }
