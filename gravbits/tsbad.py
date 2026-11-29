"""TSB-AD benchmark adapter: gravbits's code length as an anomaly score, graded by TSB-AD itself.

TSB-AD (https://thedatumorg.github.io/TSB-AD/) ranks detectors by mean VUS-PR over fixed file
lists. This module follows its multivariate protocol (``benchmark_exp/Run_Detector_M.py``):
the train length comes from the file name, the sliding window from channel 0's
autocorrelation (``find_length_rank``), and the score is graded by TSB-AD's own
``get_metrics``, imported from a checkout of its repository (``repo``). Nothing is re-implemented.

The detector: each time step is one vector of bytes (every channel z-scored on the train
part, clipped to +-``clip`` sigma, mapped to 0..255). ``OnlineGravity`` streams the whole series
once, coding each batch before learning from it, so a step's score is its code length in
bits under the model learned from everything before it: surprise, no labels.
"""

from __future__ import annotations

import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from gravbits.backend import Backend, CpuBackend
from gravbits.codelength import WellModel
from gravbits.gravity import nearest
from gravbits.online import OnlineGravity


@dataclass(frozen=True)
class HP:
    k_max: int = 64
    softening: float = 0.05
    screen: float = 0.25
    batch: int = 64  # vectors coded per step before the model learns from them
    smooth: int = 1  # centred moving average of the score over this many steps
    clip: float = 4.0  # sigma range mapped onto the 256 byte levels
    mode: str = "online"  # "online": learn all the way; "frozen": learn the train part only;
    #                       "trained": learn the train part first, then score the whole series
    #                       with that frozen model (no cold start in the scored output)
    agg: str = "sum"  # "sum": total bits; "zsum"/"zmax": per-channel bits, z-scored on train
    norm: str = "train"  # byte scale from the train part, or "all": the whole series (as the
    #                      benchmark's own baselines z-score), so test drift is not clipped
    embed: int = 1  # delay embedding: each step becomes [x_t, x_t-lag, ..., x_t-(embed-1)lag]
    lag: int = 0  # spacing of the delayed copies; 0 = the series' period / embed (TSB-AD's
    #               own period estimate), so the window spans about one cycle
    cluster: str = "gravity"  # ablation, "trained" mode only: "recount" keeps gravity's final
    #                           wells but recounts the coding statistics with them fixed;
    #                           "kmeans" swaps them for k-means++ centres (as many as gravity
    #                           found) and recounts, so only where the wells sit differs
    kmeans_k: int = 0  # with cluster="kmeans": a fixed number of centres, and gravity is not
    #                    run at all (0 = as many as gravity found)
    baseline: int = 0  # rolling baseline: subtract the median score of the previous `baseline`
    #                    steps (rolling_baseline), so a lasting change of regime stops counting
    #                    as surprise; 0 = off, the fixed reference learned on the train part

    def __post_init__(self) -> None:
        modes, aggs = ("online", "frozen", "trained"), ("sum", "zsum", "zmax")
        if self.mode not in modes or self.agg not in aggs:
            raise ValueError(f"unknown mode/agg: {self.mode!r}, {self.agg!r}")
        if self.norm not in ("train", "all"):
            raise ValueError(f"unknown norm: {self.norm!r}")
        if self.embed < 1 or self.lag < 0:
            raise ValueError(f"need embed >= 1 and lag >= 0, got {self.embed}, {self.lag}")
        if self.cluster not in ("gravity", "recount", "kmeans"):
            raise ValueError(f"unknown cluster: {self.cluster!r}")
        if self.cluster != "gravity" and self.mode != "trained":
            raise ValueError(f"cluster={self.cluster!r} needs mode='trained'")
        if self.baseline < 0:
            raise ValueError(f"need baseline >= 0 steps, got {self.baseline}")
        if self.kmeans_k < 0 or (self.kmeans_k and self.cluster != "kmeans"):
            raise ValueError(f"kmeans_k={self.kmeans_k} needs cluster='kmeans' and k >= 1")

    def tag(self) -> str:
        return "_".join(f"{k}{v}" for k, v in asdict(self).items())


def tsbad_imports(repo: Path):
    """TSB-AD's ``get_metrics`` and ``find_length_rank`` from a checkout of its repository."""
    if not (repo / "TSB_AD/evaluation/metrics.py").exists():
        raise FileNotFoundError(f"not a TSB-AD checkout: {repo}")
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    from TSB_AD.evaluation.metrics import get_metrics
    from TSB_AD.utils.slidingWindows import find_length_rank

    return get_metrics, find_length_rank


def train_length(name: str) -> int:
    """``057_SMD_id_1_Facility_tr_4529_1st_4629.csv`` -> 4529 (TSB-AD's naming)."""
    parts = Path(name).stem.split("_")
    if len(parts) < 4 or parts[-4] != "tr":
        raise ValueError(f"not a TSB-AD file name: {name}")
    return int(parts[-3])


def load(path: Path) -> tuple[np.ndarray, np.ndarray, int]:
    """(data (T, C) float, labels (T,) int, train length), as Run_Detector_M reads them."""
    import pandas as pd

    df = pd.read_csv(path).dropna()
    if "Label" not in df.columns:
        raise ValueError(f"{path}: no Label column")
    data = df.drop(columns="Label").to_numpy(dtype=float)
    return data, df["Label"].to_numpy(dtype=int), train_length(path.name)


def quantize(data: np.ndarray, n_train: int, clip: float = 4.0) -> np.ndarray:
    """Bytes per channel from the train part's mean and spread (a flat channel -> 128)."""
    if data.ndim != 2 or not 0 < n_train <= len(data):
        raise ValueError(f"need (T, C) data and 0 < train <= T, got {data.shape}, {n_train}")
    mu, sd = data[:n_train].mean(axis=0), data[:n_train].std(axis=0)
    z = (data - mu) / np.where(sd > 0, sd, 1.0)
    return np.rint((np.clip(z, -clip, clip) + clip) / (2 * clip) * 255).astype(np.uint8)


def delay_embed(data: np.ndarray, embed: int, lag: int) -> np.ndarray:
    """(T, C) -> (T, C * embed): every channel plus ``embed - 1`` delayed copies of it, so one
    time step carries a short window of its recent past. The first rows reuse the first value
    (edge padding), so the length stays T and step t only sees steps <= t."""
    if embed == 1:
        return data
    if lag < 1:
        raise ValueError(f"lag must be >= 1 when embedding, got {lag}")
    pad = (embed - 1) * lag
    x = np.concatenate([np.repeat(data[:1], pad, axis=0), data])
    T = len(data)
    return np.concatenate([x[pad - j * lag : pad - j * lag + T] for j in range(embed)], axis=1)


def score(q: np.ndarray, n_train: int, hp: HP, backend: Backend | None = None) -> np.ndarray:
    """Per-step anomaly score of byte vectors ``q`` (T, C) in one causal pass: each batch is
    coded before the model learns from it (in ``frozen`` mode, only train batches teach)."""
    model = OnlineGravity(
        q.shape[1],
        k_max=hp.k_max,
        softening=hp.softening,
        screen=hp.screen,
        backend=backend or CpuBackend(),
    )
    parts = []
    if hp.mode == "trained":  # pass 1: learn the train part; pass 2 (below) only scores
        for lo in range(0, n_train if not hp.kmeans_k else 0, hp.batch):
            model.step(q[lo : min(lo + hp.batch, n_train)])
        if hp.cluster != "gravity":
            refit(model, q[:n_train], hp)
        model.model.last, model.model.last_vec = -1, np.zeros(q.shape[1], dtype=np.int64)
    for lo in range(0, len(q), hp.batch):
        if hp.mode == "trained":
            b = q[lo : lo + hp.batch]
            parts.append(model.code(b, per_dim=True))
            model.follow(b)
            continue
        b = q[lo : lo + hp.batch]
        if hp.mode == "online" or lo < n_train or len(model.centres) == 0:
            parts.append(model.step(b, per_dim=True))
        else:
            parts.append(model.code(b, per_dim=True))
            model.follow(b)
    bits = np.vstack(parts)  # (T, 1 + C): transition cost, then each channel
    if hp.agg == "sum":
        s = bits.sum(axis=1)
    else:  # each channel's surprise relative to its normal level on the train part
        ref = bits[min(hp.batch, n_train // 2) : n_train]
        z = (bits - ref.mean(axis=0)) / np.maximum(ref.std(axis=0), 1e-6)
        s = z.sum(axis=1) if hp.agg == "zsum" else z.max(axis=1)
    if hp.baseline:
        s = s - rolling_baseline(s, hp.baseline)
    if hp.smooth > 1:
        pad = np.pad(s, (hp.smooth // 2, hp.smooth - 1 - hp.smooth // 2), mode="edge")
        s = np.convolve(pad, np.ones(hp.smooth) / hp.smooth, mode="valid")
    return s


def rolling_baseline(s: np.ndarray, window: int, updates: int = 16) -> np.ndarray:
    """Causal level of ``s``: at step t, the median of the up to ``window`` steps before t.
    Recomputed every ``window // updates`` steps (from the complete trailing window, so each
    update costs one median, not one per step); exact per step during the first update
    interval, where less history exists. The first step's level is its own value."""
    s = np.asarray(s, dtype=np.float64)
    if window < 1:
        raise ValueError(f"window must be >= 1, got {window}")
    out = np.empty(len(s))
    if not len(s):
        return out
    every = max(1, window // updates)
    head = min(every, len(s))
    out[0] = s[0]
    for t in range(1, head):
        out[t] = np.median(s[max(0, t - window) : t])
    for lo in range(head, len(s), every):
        out[lo : lo + every] = np.median(s[max(0, lo - window) : lo])
    return out


def holdout_bits(q: np.ndarray, n_train: int, hp: HP, frac: float = 0.2) -> float:
    """Mean code length (bits per row) of the last ``frac`` of the train part, under a model
    learned on the rest of it: how well this setting predicts *new normal* data. No labels;
    the smallest value is the minimum-description-length choice of settings such as k_max."""
    fit = int(n_train * (1 - frac))
    if fit < hp.batch or n_train - fit < 1:
        raise ValueError(f"train part too short for a holdout: {n_train} rows")
    model = OnlineGravity(q.shape[1], k_max=hp.k_max, softening=hp.softening, screen=hp.screen)
    for lo in range(0, fit, hp.batch):
        model.step(q[lo : min(lo + hp.batch, fit)])
    bits = []
    for lo in range(fit, n_train, hp.batch):  # frozen: code, then advance the context only
        b = q[lo : min(lo + hp.batch, n_train)]
        bits.append(model.code(b))
        model.follow(b)
    return float(np.concatenate(bits).mean())


def kmeans(points: np.ndarray, k: int, seed: int = 0, iters: int = 30) -> np.ndarray:
    """Lloyd's k-means with k-means++ seeding; deterministic for a seed. An emptied cluster
    keeps its centre. Returns (min(k, distinct points), D) float64 centres."""
    pts = np.unique(np.asarray(points, dtype=np.float64), axis=0)
    if len(pts) == 0 or k < 1:
        raise ValueError(f"kmeans needs points and k >= 1, got {len(pts)} points, k={k}")
    rng = np.random.default_rng(seed)
    centres = [pts[rng.integers(len(pts))]]
    d2 = ((pts - centres[0]) ** 2).sum(axis=1)
    for _ in range(min(k, len(pts)) - 1):
        nxt = pts[rng.choice(len(pts), p=d2 / d2.sum())]
        centres.append(nxt)
        d2 = np.minimum(d2, ((pts - nxt) ** 2).sum(axis=1))
    c = np.array(centres)
    x = np.asarray(points, dtype=np.float64)
    for _ in range(iters):
        idx = nearest(x, c)
        sums = np.zeros_like(c)
        np.add.at(sums, idx, x)
        n = np.bincount(idx, minlength=len(c))
        new = c.copy()
        new[n > 0] = sums[n > 0] / n[n > 0, None]
        if np.array_equal(new, c):
            break
        c = new
    return c


def refit(model: OnlineGravity, train: np.ndarray, hp: HP) -> None:
    """Ablation: fix the wells (gravity's, or k-means with the same count) and recount the
    transition and residual statistics over the train part, batch by batch as in training."""
    x = np.asarray(train, dtype=np.float64)
    if hp.cluster == "kmeans":
        model.centres = kmeans(x, hp.kmeans_k or len(model.centres))
    model.model = WellModel(model.dim)
    for lo in range(0, len(x), hp.batch):
        b = x[lo : lo + hp.batch]
        model.model.update(b, model.centres, nearest(b, model.centres))


def evaluate_file(path: Path, repo: Path, hp: HP, backend: Backend | None = None) -> dict:
    """Score one TSB-AD file and grade it with TSB-AD's metrics (oracle threshold, as the
    benchmark's own runner does)."""
    get_metrics, find_length_rank = tsbad_imports(repo)
    data, labels, n_train = load(path)
    window = find_length_rank(data[:, 0].reshape(-1, 1), rank=1)
    t0 = time.monotonic()
    lag = hp.lag or max(1, int(window) // hp.embed)
    data = delay_embed(data, hp.embed, lag)
    q = quantize(data, n_train if hp.norm == "train" else len(data), hp.clip)
    s = score(q, n_train, hp, backend)
    seconds = time.monotonic() - t0
    s = (s - s.min()) / max(float(s.max() - s.min()), 1e-12)  # MinMax, as TSB-AD does
    metrics = get_metrics(s, labels, slidingWindow=window)
    return {"file": path.name, "Time": round(seconds, 2), **metrics}


def file_list(repo: Path, name: str, contains: str = "") -> list[str]:
    """A TSB-AD file list (``TSB-AD-M-Eva``, ``TSB-AD-M-Tuning``, ...) or a csv path in the
    same format (header ``file_name``, e.g. ``bench/exathlon-dev.csv``), optionally filtered."""
    lst = Path(name) if name.endswith(".csv") else repo / "Datasets/File_List" / f"{name}.csv"
    if not lst.exists():
        raise FileNotFoundError(f"no file list {lst}")
    names = lst.read_text().split()[1:]  # header: file_name
    return [n for n in names if contains in n]


META = {"ts_len", "anomaly_len", "num_anomaly", "avg_anomaly_len", "anomaly_ratio"}
META |= {"point_anomaly", "seq_anomaly", "Time"}


def published(repo: Path, kind: str):
    """Every published per-file VUS-PR for ``kind`` ("multi" or "uni"): the paper's table
    plus the leaderboard additions, which come in three layouts (a method per column; one
    ``VUS-PR`` column named after the file; ``filename`` instead of ``file``). Returns a
    DataFrame indexed by file name (with .csv) with one column per method."""
    import pandas as pd

    base = repo / "benchmark_exp"
    frames = [pd.read_csv(base / f"benchmark_eval_results/{kind}_mergedTable_VUS-PR.csv")]
    prefix = {"multi": "Multi_", "uni": "Uni_"}[kind]
    extra = [base / f"leaderboard_results/CHARM_{kind}_mergedTable_VUS-PR.csv"]
    extra += sorted((base / "leaderboard_results").glob(f"{prefix}*.csv"))
    for f in extra:
        df = pd.read_csv(f).rename(columns={"filename": "file"})
        if "VUS-PR" in df.columns:
            df = df[["file", "VUS-PR"]].rename(columns={"VUS-PR": f.stem.removeprefix(prefix)})
        frames.append(df)
    out = None
    for df in frames:
        df = df.assign(file=df["file"].map(lambda n: n if n.endswith(".csv") else n + ".csv"))
        df = df.drop(columns=[c for c in df.columns if c in META]).set_index("file")
        df = df[[c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]]
        new = df[[c for c in df.columns if out is None or c not in out]]  # first copy wins
        out = new if out is None else out.join(new, how="outer")
    return out


def compare(ours: dict[str, float], table, label: str = "gravbits") -> list[tuple[str, float]]:
    """Mean VUS-PR of every method over exactly the files in ``ours`` (file -> VUS-PR),
    plus ours, best first. ``table``: a csv path or ``published()``'s DataFrame. A method
    missing any of these files is left out; files unknown to the table fail loudly."""
    import pandas as pd

    df = table if isinstance(table, pd.DataFrame) else pd.read_csv(table).set_index("file")
    missing = sorted(set(ours) - set(df.index))
    if missing:
        raise ValueError(f"files not in the published table: {missing[:3]}")
    sub = df.loc[sorted(ours), [c for c in df.columns if c not in META]]
    means = {m: float(sub[m].mean()) for m in sub.columns if sub[m].notna().all()}
    means[label] = float(np.mean([ours[f] for f in sorted(ours)]))
    return sorted(means.items(), key=lambda kv: -kv[1])


def _one(args: tuple[Path, Path, HP]) -> dict:
    path, repo, hp = args
    return evaluate_file(path, repo, hp)


def run_files(
    names: list[str], data_dir: Path, repo: Path, hp: HP, out: Path, jobs: int = 1
) -> list[dict]:
    """Evaluate ``names`` in parallel processes, appending one CSV row per file to ``out``.
    Resumable: files already in ``out`` are not run again (delete ``out`` to start over)."""
    import csv
    from concurrent.futures import ProcessPoolExecutor

    done: dict[str, dict] = {}
    if out.exists():
        with out.open() as fh:
            done = {r["file"]: r for r in csv.DictReader(fh)}
    todo = [n for n in names if n not in done]
    missing = [n for n in todo if not (data_dir / n).exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} files not in {data_dir}, e.g. {missing[0]}")
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = [done[n] for n in names if n in done]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for row in pool.map(_one, [(data_dir / n, repo, hp) for n in todo]):
            new = not out.exists() or out.stat().st_size == 0
            with out.open("a", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(row))
                if new:
                    w.writeheader()
                w.writerow(row)
            rows.append(row)
            print(f"{row['file']}: VUS-PR {float(row['VUS-PR']):.3f} ({row['Time']} s)", flush=True)
    return rows
