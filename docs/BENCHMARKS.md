# Benchmarks on real data

All numbers are from one run per setting, scored by each benchmark's own code. Results are
in `results/tsbad/` (per-file csv) and `results/compress-smd.json`.
The scripts are `scripts/tsbad_grid.sh` and `scripts/run_extra.py`.

### Anomaly detection: TSB-AD (VUS-PR, its own metric code)

How gravbits scores: the series is turned into bytes (each channel z-scored, ±4σ mapped onto
0..255). Each time step's score is its code length in bits under the gravity model
(`gravbits/tsbad.py`). Settings were picked on TSB-AD's tuning lists and reported once on the
held-out lists. The comparison covers every published method on exactly the same files: the
paper's table plus the leaderboard additions.

| Benchmark (held-out) | gravbits | rank | PCA | KMeansAD | IForest | leader |
|---|---|---|---|---|---|---|
| TSB-AD-M, 180 multichannel series | **0.288** | 18 / 34 | 0.310 | 0.295 | 0.203 | CHARM 0.539 |
| TSB-AD-U, 350 single-channel series | **0.296** | 30 / 46 | Sub-PCA 0.423 | 0.366 | 0.298 | CHARM 0.678 |
| SMD only, 20 series (the TSB-AD-M setting) | 0.166 | 28 / 34 | 0.364 | 0.358 | 0.261 | Time-RCD 0.459 |

- **Setting.** The chosen setting (`--mode frozen --norm all --agg sum --smooth 50`) learns
  from the train part only, scales bytes on the whole series, sums all channels' bits, and
  takes a 50-step moving average.
- **Tuning spread.** On the 20 TSB-AD-M tuning files the 13 settings spanned 0.23–0.34, so
  the pick is stable.
- **Online learning hurts detection.** A model that keeps learning absorbs an anomaly within
  one batch. On a synthetic joint anomaly, frozen mode reached AUC 0.95 against 0.70 online
  (`tests/test_tsbad.py`).
- **Tuning on 2 series overfits.** A setting that scored 0.467 on the 2 SMD tuning series
  scored 0.149 on the 20 held-out ones.

**By dataset (TSB-AD-M, rank of 34).**
- Strong: Exathlon (Spark-cluster telemetry, 25 series): **0.954, 3rd**, against PCA 0.949
  and the best 0.988. Also PSM (eBay servers, 1 series): 0.255, 4th. SWaT (water plant, 2
  series): 0.453, 6th.
- Middle: SVDB, SMAP, GHL and LTDB, 13th–14th. gravbits is ahead of PCA on these, but every
  method scores low on them.
- Weak: SMD 28th, MSL 29th, CATSv2 31st and TAO 33rd. These are short anomalies in
  high-dimensional or mostly binary channels.

**Reading.** gravbits is a mid-table classical detector: about PCA and KMeansAD level on
multichannel data, at Isolation Forest level on single-channel data, and far below the
pretrained leaders. It wins where its premise holds. In Exathlon, a cluster switches between
a few joint operating states, and anomalies are combinations it never saw. With one channel,
the wells reduce to a histogram and there are no joint states to learn.

### Exathlon: improving the niche (2026-11-27)

**Honest split.** The 25 held-out Exathlon series fall into groups that share the same train
length and first anomaly (channel subsets of the same cluster trace). They were split *by
group*:
- `bench/exathlon-dev.csv`: 11 series, used for every idea;
- `bench/exathlon-test.csv`: 14 series, scored once at the end.

The earlier 0.954 on all 25 was not tuned on Exathlon, so it is a fair starting point.

**What was wrong: a cold start.** Frozen mode codes the first batch with an empty model at a
raw 8 bits per byte. TSB-AD scores the whole series, train part included, so that start was
the largest block of false alarms (a third of the top-scored normal steps on series 174).
The fix is `--mode trained`: learn the train part first, then score the whole series with
that frozen model.

| Setting (dev = 11 series) | dev VUS-PR |
|---|---|
| frozen, smooth 50 (the TSB-AD-M pick) | 0.972 |
| **trained, smooth 100** (picked) | **0.994** |
| trained, smooth 50 / 25 / 10 | 0.992 / 0.990 / 0.986 |
| trained, smooth 50, k_max 128 | 0.993 |
| trained, per-channel zsum / zmax | 0.917 / 0.647 |

**Test half (14 series, one run, every published method on the same series):**

| # | Method | VUS-PR | Kind |
|---|---|---|---|
| 1 | CHARM zero-shot | 0.990 | pretrained time-series embedding model |
| 2 | Time-RCD | 0.987 | pretrained |
| 3 | AxonAD | 0.971 | TCN + attention transformer, trained per series on GPU |
| **4** | **gravbits (trained, smooth 100)** | **0.967** | gravity wells learned from the train part, CPU |
| 5 | PCA | 0.953 | |
| 6–8 | CHARM kNN, xLSTMAD | 0.937–0.939 | |
| — | gravbits before (frozen, smooth 50) | 0.940 (5th) | |

**Reading.**
- gravbits is the best method on this test half that uses no pretraining except AxonAD, which it
  trails by 0.004.
- Its lead over PCA grew from 0.005 to 0.014.
- Everything above it is pretrained or a GPU-trained transformer.
- The gain comes from fixing a flaw, not from fitting this dataset, so `trained` mode should
  help on all of TSB-AD-M. That is not measured yet: it needs the TSB-AD-M tuning grid rerun
  with `--mode trained`.

### TSB-AD-M again, with `trained` mode (2026-11-27, K80 server CPUs)

The protocol is the same as before: the 13 earlier settings plus 6 `trained` ones, picked on
the 20 official tuning files and reported once on the 180 held-out ones. The tuning pick was
`--mode trained --norm all --agg sum --smooth 100`, which lifted tuning from 0.335 to 0.385. It
is the same setting the Exathlon dev half picked independently.

| | before (frozen, smooth 50) | **after (trained, smooth 100)** |
|---|---|---|
| TSB-AD-M, 180 held-out series | 0.288, 18th of 34 | **0.340, 10th of 34** |
| series improved / worse | | 127 / 53 |

**Above it:**
- pretrained: CHARM 0.539, CHARM-ZS 0.459, TSPulse 0.387 / 0.361;
- deep networks: AxonAD 0.495, StreamVAE 0.435, xLSTMAD 0.392;
- matrix profile: MMPAD 0.354.

**Below it:** Time-RCD (pretrained) 0.317, CNN 0.313, OmniAnomaly 0.312, PCA 0.310, LSTMAD
0.307, USAD 0.304, AutoEncoder and KMeansAD 0.295, and every other classical baseline.

**By dataset (rank of 34):** Exathlon 0.979 (3rd), SWaT 0.522 (3rd), PSM 5th, OPPORTUNITY 7th,
MSL 0.318 (8th, from 0.155), SMAP 0.304 (9th, from 0.157), SVDB 12th; SMD 0.207 (23rd), TAO and
CATSv2 33rd.

**Caveat.** `trained` mode came from diagnosing 11 Exathlon dev series, which are among the
180. The cleanest Exathlon figure is therefore the untouched 14-series test half (0.967,
4th). The effect on the 180-series mean is at most 11 of 180 series.

**Reading.** gravbits is now the best of the original benchmark's classical and
deep-learning baselines. It is behind pretrained models, three newer deep networks and one
matrix-profile method. It still needs no labels, no pretraining and no GPU.

### TSB-AD submission check: reproducibility (2026-11-27)

TSB-AD's own `Run_Detector_M.py`, run with the `GravBits` model on a laptop (macOS), gives a mean
VUS-PR of **0.3392** on the 180 series. My harness on the K80 server's CPUs gave 0.3395. The
rank is the same, 10th of 34.
- 47 series differ by more than 1e-6, 23 up and 24 down, at most ±0.031 (SMAP, MITDB, MSL,
  TAO).
- **Cause:** VUS-PR's sensitivity to last-bit differences in the scores. On SMAP id 26 the two
  score arrays agree to 1.1e-16 (sklearn's MinMaxScaler vs a manual min-max), but VUS-PR is
  0.1440 vs 0.1212. Smoothed scores with long flat stretches sit on VUS's threshold grid.
  The Linux/macOS differences have the same last-bit origin.
- **Reproducibility:** the runner reproduces itself exactly on one machine, and the BLAS
  thread count does not change the scores. The submission discloses this.

### Compression of real telemetry (SMD test, 28 machines, 708,420 steps × 38 metrics)

Each metric becomes one byte per step (`rint(x * 255)`), and all figures are lossless bits
per byte, weighted by machine length:

| xz, delta + channel-major | xz, channel-major | xz, delta | xz-9e | bz2-9 | **gravity** | zlib-9 | order-2 |
|---|---|---|---|---|---|---|---|
| **1.89** | 1.99 | 2.52 | 2.64 | 2.70 | 3.30 | 3.66 | 4.60 |

**Reading.** On real server metrics gravity compresses 25% worse than plain xz and 75% worse
than xz with the standard tricks (per-channel delta, channel-major order). The synthetic
sensor win does not transfer. SMD metrics sit flat for long runs, and LZ-style matching
exploits that directly; one well per joint state does not.

### What it can be used for, on this evidence

- **Yes:** unsupervised anomaly detection on multichannel machine or cluster telemetry with
  recurring operating states (Exathlon-like), at PCA/KMeansAD level with no labels and no
  pretraining. The code-length score also says *which channel* is surprising.
- **No:** compression, where xz with delta wins on real data. Text and
  single-channel series, where standard methods win.
- **Not competitive with:** the pretrained 2025–26 detectors (CHARM, AxonAD, Time-RCD),
  which lead by 0.2–0.4 VUS-PR.
