# gravbits — self-learning gravity wells for multichannel telemetry

gravbits learns the **operating states** of a multichannel numeric stream without labels or
pretraining. It scores every time step by **how surprising it is**: its code length in bits
under what the model has learned. A step that is normal channel by channel, but forms a
combination of values never seen together, is expensive to code, and that is the alarm.

```sh
uv sync --extra bench
uv run gravbits tsbad --repo <TSB-AD checkout> --data <TSB-AD-M folder> --list TSB-AD-M-Eva \
  --mode trained --norm all --agg sum --smooth 100 --jobs 8 --out results/m.csv
```

## How it works

1. **Bytes.** Each channel is z-scored and mapped onto 0..255, so one time step becomes a
   point in a C-dimensional byte cube.
2. **Gravity wells.** Points attract each other with a softened, Yukawa-screened gravity, and
   probes fall to the wells of that field (`gravbits/gravity.py`). That is a gravitational form of
   mean-shift clustering. The wells are the system's recurring joint states. The screening
   length decides how far apart two states must be to stay separate.
3. **Self-learning online** (`gravbits/online.py`). As data streams in, wells spawn where data
   lands far from every well. They drift with the combined field, merge when they meet,
   fade when unused and are pruned past a budget. Each batch is coded *before* the model
   learns from it, so the code length is causal and honest: a decoder could rebuild every
   well, and nothing is transmitted.
4. **Code length = surprise** (`gravbits/codelength.py`). The cost of a step is the
   well-to-well transition, plus each channel's residual byte given the previous byte
   (Krichevsky–Trofimov counts with Witten–Bell back-off). Summed per step, smoothed, that
   is the anomaly score. The per-channel parts show *which* channel is surprising.
5. **Same model, three uses.** It is an anomaly scorer, a lossless coder (bits per byte), and
   a generator: walk the well transitions and render residuals (`gravbits/sequence.py`).

The force sums are N-body problems in fp64. `gravbits/cuda_backend.py` has a tiled CUDA kernel
(CuPy, sm_37+): 3.5·10¹⁰ pairs/s on 8 Tesla K80 dies, about 2,400× numpy on the same host.

## Where it runs

Everything in the results below ran on **CPUs** (a laptop and a 24-core EPYC server), one
process per series. At benchmark sizes each force sum is tiny (64 probes × a few hundred
points), so a GPU would not help. The CUDA kernel (validated against the CPU to 1e-9) pays
off from about 10⁸ pairs per call, for example when learning from large batches of a big
stream.

## Related work

The parts are known; no method combining them turned up in a literature search (details and
links in `docs/SOURCES.md`):
- **Gravitational clustering:** Wright 1977; Gómez et al. 2003; streaming gravitational
  clustering, Binder, Muma and Zoubir 2017.
- **Potential-field ("data field") clustering:** Wang, Gan, Li and Li 2011.
- **Gravity-based outlier detection:** GOD for sensor networks (univariate).
- **Compression as an anomaly score:** Keogh et al. 2007.
- **MDL / pattern compression:** Smets and Vreeken 2011; COMPREX 2012.
- **Online evolving clustering for anomalies:** AutoCloud, CEDAS, INCAD.
- **Mean shift:** Fukunaga and Hostetler 1975; Comaniciu and Meer 2002. gravbits's settling is a
  mean shift whose kernel is the gravitational potential.

What is new here is the combination: online gravity wells as the states of a sequential coding
model, scored by causal code length.

## Results (TSB-AD benchmark, VUS-PR, scored by TSB-AD's own code)

Settings were picked on TSB-AD's tuning lists and reported once on the held-out lists. Every
published method is compared on exactly the same files (`docs/BENCHMARKS.md`).

| Benchmark | gravbits | Rank | For reference |
|---|---|---|---|
| Exathlon (Spark cluster telemetry), held-out half, 14 series | **0.967** | **4 / 34** | CHARM-ZS 0.990 and Time-RCD 0.987 (pretrained); AxonAD 0.971 (GPU-trained transformer); PCA 0.953 |
| TSB-AD-M, all 180 multichannel series | **0.340** | **10 / 34** | above: pretrained CHARM 0.539 and TSPulse, deep AxonAD / StreamVAE / xLSTMAD, matrix-profile MMPAD 0.354 · below: Time-RCD 0.317, CNN 0.313, OmniAnomaly 0.312, PCA 0.310, USAD 0.304, KMeansAD 0.295, IForest 0.203 |
| TSB-AD-U, 350 single-channel series (older frozen setting) | 0.296 | 30 / 46 | IForest 0.298 · KMeansAD 0.366 · CHARM 0.678 |

**Where it fits:** multichannel machine and cluster telemetry with a few recurring operating
states, where anomalies are new *combinations* of readings. Its best datasets are Exathlon
(Spark, 3rd of 34 on all 25 series), SWaT (water plant, 3rd), PSM (eBay servers, 5th) and the
NASA spacecraft telemetry sets MSL (8th) and SMAP (9th). It needs no labels, no pretraining
and no GPU (the GPU only speeds up the gravity sums).

**Where it does not fit:**
- **Single-channel series.** With one channel there are no joint states, and the wells reduce
  to a histogram.
- **Server metrics with short, single-channel spikes** (SMD, 23rd of 34), and series with
  many binary channels or point anomalies (TAO, CATSv2).
- **Text.**
- **Compression of real telemetry.** On 28 SMD machines it codes 3.30 bits/byte against 2.64
  for xz and 1.89 for xz after per-channel delta.

The pretrained 2025–26 detectors lead the full benchmark by a wide margin.

## Use

```sh
./run_me.sh                              # the demo: hidden joint anomalies, AUC per mode
uv sync                                  # numpy only
uv run gravbits learn data.bin --dim 4        # bits/byte learning curve vs order-0/2, zlib, bz2, xz
uv run gravbits anomaly data.bin foreign.bin  # detection AUC of hidden foreign windows
uv run gravbits generate data.bin --n 5000 --out gen.bin
uv run --extra bench pytest              # tests (GPU: uv run --extra cuda pytest -m gpu)
```

TSB-AD data and code: <https://github.com/TheDatumOrg/TSB-AD>. To download them,
`scripts/fetch_data.sh ~/data/gravbits check|tsbad|repos|manifest` (idempotent).
Settings grid: `scripts/tsbad_grid.sh`, then `scripts/tsbad_best.py`.

## Repository layout

| Path | What it holds |
|---|---|
| `gravbits/gravity.py` | the gravitational field and wells (softened, screened mean shift), nearest-well lookup |
| `gravbits/online.py` | the self-learning model: spawn, settle, merge, decay, prune |
| `gravbits/codelength.py` | code lengths: well transitions and per-channel residual bytes |
| `gravbits/tsbad.py` | the TSB-AD adapter: bytes, scoring modes, comparison with published methods |
| `gravbits/backend.py`, `cuda_backend.py` | force sums on the CPU (numpy) and the GPU (CuPy, fp64) |
| `gravbits/sequence.py`, `generate.py`, `neural.py` | generation: context models and a GRU over well ids |
| `gravbits/experiments.py`, `cli.py` | `gravbits demo / learn / anomaly / sample / seq / generate / bench / tsbad` |
| `gravbits/synthetic.py` | synthetic telemetry with known joint anomalies (demo and tests) |
| `scripts/` | data download, settings grid and picker, the compression experiment |
| `bench/` | the grouped Exathlon dev/test split |
| `results/` | every per-series result behind the numbers above |
| `docs/BENCHMARKS.md`, `docs/SOURCES.md` | the full benchmark write-up, and related work with links |

## License

MIT, see `LICENSE`.
