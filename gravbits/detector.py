"""Use gravbits on your own telemetry: fit on a normal period, then score live rows.

    det = Detector().fit(train)          # (T, C) floats from a mostly normal period
    res = det.score(new_rows)            # call again with the next rows: state carries over
    res.score, res.alert, res.top, res.top_z, res.parts
    det.save("model.npz"); Detector.load("model.npz")

This is the benchmark's ``trained`` mode, made live. Two things differ from the benchmark,
because a live detector cannot see the future:
- the byte scale comes from the training period only, not the whole series;
- the moving average is trailing (the last ``smooth`` steps), not centred.

The alert threshold is the ``quantile`` of the smoothed scores on the last ``calib`` part of
the training rows, held out from learning, so about 1 - quantile of new normal steps alert.
Each score splits into per-channel bits; ``top`` is the channel most above its level on
those held-out rows, which is the explanation for an alert.
Models are saved as plain numpy arrays (``.npz``, no pickle), so loading cannot run code.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from gravbits.online import OnlineGravity

FORMAT = 1  # saved-model layout version


@dataclass
class Result:
    score: np.ndarray  # (N,) smoothed surprise, bits per step
    alert: np.ndarray  # (N,) bool: score above the fitted threshold
    top: np.ndarray  # (N,) int: channel most above its training-period level
    top_z: np.ndarray  # (N,) how far above, in training-period standard deviations
    parts: np.ndarray  # (N, C) per-channel bits (the well-transition cost is in score only)


@dataclass
class Detector:
    k_max: int = 64
    softening: float = 0.05
    screen: float = 0.25
    batch: int = 64  # rows learned per step while fitting
    smooth: int = 100  # trailing moving average over this many steps
    clip: float = 4.0  # +-sigma range mapped onto the 256 byte levels
    quantile: float = 0.999  # alert threshold: this quantile of the calibration scores
    calib: float = 0.2  # last fraction of the training rows, held out to set the threshold
    mu: np.ndarray = field(init=False, repr=False)
    sd: np.ndarray = field(init=False, repr=False)
    threshold: float = field(init=False, default=float("nan"))
    _model: OnlineGravity | None = field(init=False, default=None, repr=False)
    _ref: np.ndarray = field(init=False, repr=False)  # per-channel (mean, std) of train bits
    _tail: np.ndarray = field(init=False, repr=False)  # last smooth-1 raw scores
    # smoothed scores of the held-out calibration rows (after fit; not saved), so a caller can
    # set its own threshold on post-processed scores (ESA-ADB's rolling-baseline check)
    calib_score: np.ndarray = field(init=False, repr=False)

    def to_bytes(self, x: np.ndarray) -> np.ndarray:
        z = (x - self.mu) / self.sd
        return np.rint((np.clip(z, -self.clip, self.clip) + self.clip) / (2 * self.clip) * 255)

    def fit(self, train: np.ndarray) -> Detector:
        """Learn wells from the first (1 - calib) of ``train``; set the threshold from the
        held-out rest, which the model has not seen. A threshold set on rows the model
        learned is too low, and new normal data would then alert too often."""
        x = _check(train, None)
        n_fit = int(round(len(x) * (1 - self.calib)))
        need = max(2 * self.batch, self.smooth + 1)
        if not 0 < self.calib < 1 or n_fit < need or len(x) - n_fit < need:
            raise ValueError(
                f"need at least {need} rows to fit and {need} to calibrate (calib={self.calib}),"
                f" got {len(x)} training rows"
            )
        if not 0.5 <= self.quantile < 1:
            raise ValueError(f"quantile must be in [0.5, 1), got {self.quantile}")
        sd = x[:n_fit].std(axis=0)
        self.mu, self.sd = x[:n_fit].mean(axis=0), np.where(sd > 0, sd, 1.0)  # flat -> 128
        q = self.to_bytes(x)
        m = OnlineGravity(
            x.shape[1], k_max=self.k_max, softening=self.softening, screen=self.screen
        )
        for lo in range(0, n_fit, self.batch):
            m.step(q[lo : min(lo + self.batch, n_fit)])
        self._model = m
        self._tail = np.zeros(0)
        bits = self._bits(q[n_fit:])  # held out: scored by the finished, frozen model
        self._ref = np.stack([bits[:, 1:].mean(axis=0), bits[:, 1:].std(axis=0)])
        s = self.calib_score = self._smooth(bits.sum(axis=1))
        self.threshold = float(np.quantile(s[self.smooth - 1 :], self.quantile))
        return self

    def score(self, rows: np.ndarray) -> Result:
        """Score the next rows. Causal and stateful: scoring rows in several calls gives the
        same result as one call over all of them."""
        if self._model is None:
            raise ValueError("fit or load the detector first")
        bits = self._bits(self.to_bytes(_check(rows, len(self.mu))))
        s = self._smooth(bits.sum(axis=1))
        z = (bits[:, 1:] - self._ref[0]) / np.maximum(self._ref[1], 1e-6)
        top = z.argmax(axis=1)
        return Result(s, s > self.threshold, top, z[np.arange(len(z)), top], bits[:, 1:])

    def _bits(self, q: np.ndarray) -> np.ndarray:
        assert self._model is not None
        out = []
        for lo in range(0, len(q), self.batch):
            b = q[lo : lo + self.batch]
            out.append(self._model.code(b, per_dim=True))
            self._model.follow(b)
        return np.vstack(out) if out else np.zeros((0, 1 + len(self.mu)))

    def _smooth(self, raw: np.ndarray) -> np.ndarray:
        """Trailing mean over ``smooth`` steps, continued across calls (warm-up: fewer).
        Each output sums the same values in the same order however the rows are chunked,
        so chunked scoring is bit-identical to one call."""
        w, full = self.smooth, np.concatenate([self._tail, raw])
        idx = np.arange(len(self._tail), len(full))
        out = np.empty(len(raw))
        warm = idx < w - 1  # fewer than w values seen in total (start of the stream only)
        out[warm] = [full[: i + 1].sum() / (i + 1) for i in idx[warm]]
        if (~warm).any():
            win = np.lib.stride_tricks.sliding_window_view(full, w)  # win[j] = full[j:j+w]
            out[~warm] = win[idx[~warm] - w + 1].sum(axis=1) / w
        self._tail = full[-(w - 1) :] if w > 1 else np.zeros(0)
        return out

    def save(self, path: str | Path) -> None:
        m = self._model
        if m is None:
            raise ValueError("nothing to save: fit the detector first")
        params = {k: getattr(self, k) for k in _PARAMS}
        meta = {"format": FORMAT, "params": params, "threshold": self.threshold}
        meta |= {"scale": m.scale, "steps": m.steps, "last": m.model.last}
        np.savez_compressed(
            path,
            meta=np.array(json.dumps(meta)),
            mu=self.mu,
            sd=self.sd,
            ref=self._ref,
            tail=self._tail,
            centres=m.centres,
            mass=m.mass,
            trans=m.model.trans,
            resid=m.model.resid,
            last_vec=m.model.last_vec,
        )

    @classmethod
    def load(cls, path: str | Path) -> Detector:
        with np.load(path, allow_pickle=False) as f:
            meta = json.loads(str(f["meta"]))
            if meta.get("format") != FORMAT:
                raise ValueError(f"{path}: unknown model format {meta.get('format')!r}")
            det = cls(**meta["params"])
            det.mu, det.sd, det._ref, det._tail = f["mu"], f["sd"], f["ref"], f["tail"]
            det.threshold = float(meta["threshold"])
            m = OnlineGravity(
                len(det.mu), k_max=det.k_max, softening=det.softening, screen=det.screen
            )
            m.centres, m.mass, m.scale, m.steps = (
                f["centres"],
                f["mass"],
                meta["scale"],
                meta["steps"],
            )
            m.model.trans, m.model.resid = f["trans"], f["resid"]
            m.model.last, m.model.last_vec = int(meta["last"]), f["last_vec"].astype(np.int64)
        det._model = m
        return det


_PARAMS = ("k_max", "softening", "screen", "batch", "smooth", "clip", "quantile", "calib")


def _check(x: np.ndarray, channels: int | None) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64)
    if a.ndim != 2 or len(a) == 0:
        raise ValueError(f"expected a non-empty (rows, channels) array, got shape {a.shape}")
    if channels is not None and a.shape[1] != channels:
        raise ValueError(f"expected {channels} channels (as fitted), got {a.shape[1]}")
    if not np.isfinite(a).all():
        r, c = np.argwhere(~np.isfinite(a))[0]
        raise ValueError(f"non-finite value at row {r}, channel {c}: fill or drop gaps first")
    return a


def read_csv(path: str | Path, time_column: str | None = None):
    """(channel names, time values or None, (rows, channels) floats) from a csv with a
    header row. Every column except ``time_column`` must be numeric; an empty or
    non-numeric cell fails loudly, naming its row and column."""
    import csv

    with open(path, newline="") as fh:
        rows = list(csv.reader(fh))
    if len(rows) < 2:
        raise ValueError(f"{path}: need a header row and at least one data row")
    head = [h.strip() for h in rows[0]]
    if time_column is not None and time_column not in head:
        raise ValueError(f"{path}: no column {time_column!r}; columns are {head}")
    t = head.index(time_column) if time_column is not None else None
    names = [h for i, h in enumerate(head) if i != t]
    data = np.empty((len(rows) - 1, len(names)))
    times = []
    for r, row in enumerate(rows[1:], start=2):
        if len(row) != len(head):
            raise ValueError(f"{path}:{r}: {len(row)} cells, header has {len(head)}")
        vals = [v for i, v in enumerate(row) if i != t]
        for c, v in enumerate(vals):
            try:
                data[r - 2, c] = float(v)
            except ValueError:
                raise ValueError(
                    f"{path}:{r}: column {names[c]!r} is not a number: {v!r}"
                ) from None
        if t is not None:
            times.append(row[t])
    return names, (times if t is not None else None), data


def write_scores(path, res: Result, names: list[str], times: list[str] | None, start: int) -> None:
    """One csv row per scored step: row (1-based data row), [time], score, alert, top, top_z."""
    import csv
    import sys

    fh = sys.stdout if str(path) == "-" else open(path, "w", newline="")
    try:
        w = csv.writer(fh)
        w.writerow(["row", *(["time"] if times else []), "score", "alert", "top_channel", "top_z"])
        for i in range(len(res.score)):
            t = [times[start + i]] if times else []
            w.writerow(
                [
                    start + i + 1,
                    *t,
                    f"{res.score[i]:.4f}",
                    int(res.alert[i]),
                    names[res.top[i]],
                    f"{res.top_z[i]:.2f}",
                ]
            )
    finally:
        if fh is not sys.stdout:
            fh.close()
