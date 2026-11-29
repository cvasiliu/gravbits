# gravbits — self-learning gravity wells for multichannel telemetry

gravbits learns the **operating states** of a multichannel numeric stream without labels or
pretraining. It scores every time step by **how surprising it is**: its code length in bits
under what the model has learned. A step that is normal channel by channel, but forms a
combination of values never seen together, is expensive to code, and that is the alarm.

```sh
uv sync --extra bench
uv run gravbits tsbad --repo <TSB-AD checkout> --data <TSB-AD-M folder> --list TSB-AD-M-Eva \
  --mode trained --norm all --agg sum --smooth 100 --k-max 8 --jobs 8 --out results/m.csv
```

## How it works

In short below; every step, with the function that does it, is in
[`docs/HOW_IT_WORKS.md`](docs/HOW_IT_WORKS.md).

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

The principle is known, and so are the parts (details and links in `docs/SOURCES.md`):
- **States + transitions + likelihood as the anomaly score:** hidden Markov models; switching
  vector-autoregressive models (Melnyk et al. 2016), which also predict each signal from its
  past given the mode; a US patent (10489716) pairing k-means operating states with transition
  matrices on sensor data.
- **Compression and code length as surprise:** Keogh et al. 2007; GrammarViz (Senin et al.
  2015); atypicality (Sabeti and Høst-Madsen 2019).
- **Gravitational clustering:** Wright 1977; Gómez et al. 2003; streaming gravitational
  clustering, Binder, Muma and Zoubir 2017.
- **Potential-field ("data field") clustering:** Wang, Gan, Li and Li 2011.
- **Gravity-based outlier detection:** GOD for sensor networks (univariate).
- **Compression as an anomaly score:** Keogh et al. 2007.
- **MDL / pattern compression:** Smets and Vreeken 2011; COMPREX 2012.
- **Online evolving clustering for anomalies:** AutoCloud, CEDAS, INCAD.
- **Mean shift:** Fukunaga and Hostetler 1975; Comaniciu and Meer 2002. gravbits's settling is a
  mean shift whose kernel is the gravitational potential.

gravbits is a lean, counting-based member of that family: states found online, each channel
coded inside its state given its own previous value, scored as exact code length. An ablation
shows where the strength is: k-means centres in place of the gravity wells score as well
(0.350 vs 0.340 at cap 64, `docs/BENCHMARKS.md`). The coding model does the work; gravity is
one good way to find the states.

## Results (TSB-AD benchmark, VUS-PR, scored by TSB-AD's own code)

Settings were picked on TSB-AD's tuning lists (the well cap `--k-max 8` from a sweep of 8–512)
and reported on the held-out lists. Every published method is compared on exactly the same
files (`docs/BENCHMARKS.md`, which also covers the cap sweep and label-free MDL sizing).

| Benchmark | gravbits | Rank | For reference |
|---|---|---|---|
| Exathlon (Apache Spark cluster telemetry), all 25 series | **0.994** | **1 / 34** | CHARM-ZS 0.988 (pretrained, via an API), AxonAD 0.981 (GPU-trained transformer), PCA 0.949; effectively a tie at the top |
| TSB-AD-M, all 180 multichannel series | **0.336** (TSB-AD's runner, macOS; 0.336 on Linux) | **10 / 34** | above: pretrained CHARM 0.539 and TSPulse, deep AxonAD / StreamVAE / xLSTMAD, matrix-profile MMPAD 0.354 · below: Time-RCD 0.317, CNN 0.313, OmniAnomaly 0.312, PCA 0.310, USAD 0.304, KMeansAD 0.295, IForest 0.203 |
| TSB-AD-U, 350 single-channel series (older frozen setting) | 0.296 | 30 / 46 | IForest 0.298 · KMeansAD 0.366 · CHARM 0.678 |

**Where it fits:** multichannel machine and cluster telemetry with a few recurring operating
states, where anomalies are new *combinations* of readings. Its best datasets are Exathlon
(Spark, 1st of 34 on all 25 series) and the NASA spacecraft telemetry sets MSL (8th) and SMAP
(9th). The well cap trades places: at cap 64 it was 3rd on Exathlon but also 3rd on SWaT (water
plant) and 5th on PSM (eBay servers), which drop to 13th and 20th at cap 8. It needs no labels, no pretraining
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

## Results on application datasets (2026-11-29)

The same setting (cap 8), unchanged, on 12 more datasets against the methods each benchmark
already uses, scored by each benchmark's own code. Full analysis:
[`docs/RESULTS_ANALYSIS.md`](docs/RESULTS_ANALYSIS.md); every row: `docs/RESULTS_TABLE.md`.

| Dataset | Application | gravbits | Rank | Best other |
|---|---|---|---|---|
| SKAB | water-pump testbed | **0.918** | **1 / 12** | IForest 0.542 |
| BATADAL | city water network, attacks | **0.872** | **1 / 15** | LSTMAD 0.605 |
| TEP | chemical plant faults | **0.944** | **1 / 14** | PCA 0.867 |
| CARE | wind-turbine SCADA | **0.072** | **1 / 12** | CNN 0.071 (tie) |
| ESA-ADB Mission2, 47 channels | satellite telemetry | **0.093** | **1 / 11** | PCC 0.079 |
| ADBench smtp | network intrusion | **0.939** | **1 / 6** | COPOD 0.927 |
| ASD | application servers | 0.150 | 2 / 15 | KMeansAD 0.157 |
| ESA-ADB Mission1, 58 channels | satellite telemetry | 0.004 | 4 / 10 | Telemanom-ESA-Pruned 0.061 |
| HAI | power-plant control, attacks | 0.028 | 5 / 6 | USAD 0.238 |
| ADBench http, backdoor, fraud | intrusion, card fraud | 0.258, 0.351, 0.952 | last | IForest 0.999, COPOD 0.786, PCA 0.959 |

VUS-PR (TSB-AD harness rows), event-wise F0.5 (ESA-ADB), ROC-AUC (ADBench). One run each
(ADBench: 3 seeds). It wins where many channels move together through a few operating states;
it loses on tabular records whose anomalies are one extreme feature, and on HAI's slow attacks.

## Use it on your own telemetry

1. **Export your metrics** as a csv: one row per time step at a fixed interval, one column
   per metric, plus an optional timestamp column. It works best with 5–50 metrics that move
   together, such as CPU, memory, disk, network and temperatures for one machine or cluster.
2. **Choose a normal period** to learn from, e.g. one or two weeks without known incidents.
   No labels are needed, but whatever happens in that period is what "normal" means.
3. **Fit and score:**

   ```sh
   gravbits score metrics.csv --time-column timestamp --train-rows 60480 \
     --save model.npz --out scores.csv            # 1 week at 10 s = 60,480 rows
   gravbits score new.csv --time-column timestamp --load model.npz --out new-scores.csv
   ```

   Each output row has the step's `score` (surprise, in bits, trailing average over
   `--smooth` rows), `alert` (0/1) and `top_channel` with `top_z`: the metric most above
   its normal level, which is the explanation for an alert.
4. **Read the alerts by their explanation.** "net at 4.6 σ" means the network reading is
   the part of this moment the model finds strange, even when it is within its usual range
   on its own.
5. **Re-fit** after deploys, hardware changes or a new workload pattern, or on a schedule
   (e.g. weekly). The model is frozen after fitting, which is what makes it good at
   catching anomalies, so a genuinely new normal will alert until you re-fit.

From Python:

```python
from gravbits import Detector

det = Detector(smooth=100, quantile=0.999).fit(train)  # train: (rows, metrics) floats
res = det.score(batch)       # call again with the next rows: the state carries over
res.score, res.alert, res.top, res.top_z, res.parts   # parts: per-metric bits
det.save("model.npz")        # plain numpy arrays, no pickle
```

**How the threshold is set.** The last 20% of the training rows (`calib`) are held out from
learning and scored by the finished model. The alert threshold is the `quantile` (default
0.999) of those scores. On held-out normal data in the tests, below 1% of steps alert.

**What differs from the benchmark numbers.** Live scoring uses only the past: the byte scale
comes from the training period (the benchmark's best setting used the whole series), and the
average is trailing (the benchmark's was centred). Expect somewhat lower accuracy than the
TSB-AD figures. Fixed-threshold alerting (false alarms per week) has not been benchmarked;
try it on your own data with a few known incidents.

**Cost.** About 0.6 ms per time step for 38 metrics on a laptop CPU, learning included.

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
| `gravbits/detector.py` | `Detector`: fit a normal period, score live rows, threshold, explanation, save/load; csv in and out |
| `gravbits/tsbad.py` | the TSB-AD adapter: bytes, scoring modes, comparison with published methods |
| `gravbits/backend.py`, `cuda_backend.py` | force sums on the CPU (numpy) and the GPU (CuPy, fp64) |
| `gravbits/sequence.py`, `generate.py`, `neural.py` | generation: context models and a GRU over well ids |
| `gravbits/experiments.py`, `cli.py` | `gravbits demo / score / learn / anomaly / sample / seq / generate / bench / tsbad` |
| `gravbits/synthetic.py` | synthetic telemetry with known joint anomalies (demo and tests) |
| `scripts/` | data download, settings grid and picker, the compression experiment |
| `bench/` | the grouped Exathlon dev/test split |
| `results/` | every per-series result behind the numbers above |
| `docs/HOW_IT_WORKS.md` | step by step from a csv row to an alert, with the functions called |
| `docs/BENCHMARKS.md`, `docs/SOURCES.md` | the full benchmark write-up, and related work with links |
| `docs/RESULTS_ANALYSIS.md`, `docs/RESULTS_TABLE.md` | the application-dataset results: analysis, and every row with its comparison set |

## License

MIT, see `LICENSE`.
