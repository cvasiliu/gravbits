"""GRU sequence model over well ids (PyTorch, fp32): longer memory than a context model.

Same interface as ``gravbits.sequence.ContextModel`` (fit / bits / sample). fp32 on purpose:
neural training gains nothing from fp64, and on a K80 fp64 runs at about 1/3 of fp32.
Needs ``uv sync --extra nn``. ``bits`` scores held-out ids with the trained, frozen network
(the first id costs log2(n_ids)); training is offline, unlike the always-online
context model, so compare the two on held-out data only.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn


class _Net(nn.Module):
    def __init__(self, n_ids: int, emb: int, hidden: int) -> None:
        super().__init__()
        self.emb = nn.Embedding(n_ids, emb)
        self.gru = nn.GRU(emb, hidden, batch_first=True)
        self.out = nn.Linear(hidden, n_ids)

    def forward(self, x: torch.Tensor, h: torch.Tensor | None = None):
        y, h = self.gru(self.emb(x), h)
        return self.out(y), h


class GRUModel:
    def __init__(
        self,
        n_ids: int,
        hidden: int = 64,
        emb: int = 32,
        seq: int = 128,
        epochs: int = 4,
        lr: float = 3e-3,
        batch: int = 64,
        seed: int = 0,
        device: str = "cpu",
    ) -> None:
        if n_ids < 1:
            raise ValueError(f"need n_ids >= 1, got {n_ids}")
        torch.manual_seed(seed)
        self.n, self.seq, self.epochs, self.lr, self.batch = n_ids, seq, epochs, lr, batch
        self.device = torch.device(device)
        self.net = _Net(n_ids, emb, hidden).to(self.device)
        self.seed = seed
        self.losses: list[float] = []  # mean training loss (bits/id) per epoch

    def fit(self, ids: np.ndarray) -> GRUModel:
        ids_t = torch.as_tensor(np.asarray(ids, dtype=np.int64))
        if len(ids_t) < self.seq + 1:
            raise ValueError(f"need at least seq+1={self.seq + 1} ids, got {len(ids_t)}")
        starts = torch.arange(0, len(ids_t) - self.seq - 1, self.seq // 2)
        windows = torch.stack([ids_t[s : s + self.seq + 1] for s in starts.tolist()])
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        gen = torch.Generator().manual_seed(self.seed)
        self.net.train()
        for _ in range(self.epochs):
            total, count = 0.0, 0
            for batch in windows[torch.randperm(len(windows), generator=gen)].split(self.batch):
                batch = batch.to(self.device)
                logits, _ = self.net(batch[:, :-1])
                loss = nn.functional.cross_entropy(
                    logits.reshape(-1, self.n), batch[:, 1:].reshape(-1)
                )
                opt.zero_grad()
                loss.backward()
                opt.step()
                total, count = total + loss.item() * len(batch), count + len(batch)
            self.losses.append(total / count / math.log(2))
        return self

    @torch.no_grad()
    def bits(self, ids: np.ndarray) -> np.ndarray:
        self.net.eval()
        x = torch.as_tensor(np.asarray(ids, dtype=np.int64), device=self.device)[None, :]
        logits, _ = self.net(x[:, :-1])
        logp = torch.log_softmax(logits, dim=-1)[0].gather(1, x[0, 1:, None])[:, 0]
        first = torch.tensor([-math.log(self.n)], device=self.device)
        return (-torch.cat([first, logp]) / math.log(2)).cpu().numpy()

    @torch.no_grad()
    def sample(
        self, n: int, rng: np.random.Generator, history: list[int] | None = None
    ) -> np.ndarray:
        self.net.eval()
        hist = list(history or [int(rng.integers(self.n))])
        logits, h = self.net(torch.as_tensor([hist], device=self.device))
        out = np.empty(n, dtype=np.int64)
        last = logits[0, -1]
        for t in range(n):
            p = torch.softmax(last.double(), dim=0).cpu().numpy()
            out[t] = s = int(rng.choice(self.n, p=p / p.sum()))
            logits, h = self.net(torch.as_tensor([[s]], device=self.device), h)
            last = logits[0, -1]
        return out
