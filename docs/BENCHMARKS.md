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

### Delay embedding: does a window of the past help? (2026-11-27)

**Hypothesis.** With one channel, wells are only value levels, so shape anomalies (a
distorted cycle whose values are all normal) are invisible. Delay embedding (`--embed k`,
`--lag`, default lag = TSB-AD's period estimate / k) makes each step
[xₜ, xₜ₋ₗ, …, xₜ₋₍ₖ₋₁₎ₗ], so wells become recurring *shapes*.

| Test | Without embedding | With embed 4 |
|---|---|---|
| Synthetic sine, flattened peaks (AUC) | 0.53–0.71 (depends on the noise) | **0.98** |
| Synthetic: double-speed / half-amplitude cycles (AUC) | 0.82 / 0.81 | 0.97 / 0.98 |
| TSB-AD-U tuning, 47 series (VUS-PR) | 0.211 | 0.217 |
| **TSB-AD-U held-out, 350 series** | 0.280 (31st of 46) | **0.253 (38th)** |
| TSB-AD-M tuning, 20 series | **0.385** | 0.364 |

**Reading.** The mechanism is real, but one fixed setting loses on average:
- On TSB-AD-U held-out, embedding helps ECG (SVDB +0.12), NAB (+0.05), TODS (+0.04) and SMD
  (+0.03). It hurts NEK (−0.41), SED (−0.41) and OPPORTUNITY (−0.21), where anomalies are
  levels or points rather than shapes.
- On TSB-AD-M it lost the tuning (6 series better, 7 worse; SVDB −0.25, MSL −0.18), so it
  was not run held-out.
- The best TSB-AD-U setting is still the older frozen one (0.296, 30th of 46).
- `trained` mode, which won the univariate tuning (0.211 vs 0.177), did worse held-out (0.280).
  47 tuning series did not predict the 350.

**Next, if pursued:** choose embedding per series, e.g. by how periodic the series is
(TSB-AD's period estimate), or combine plain and embedded scores. The rule must be chosen
on the tuning list. The option stays in the code, off by default (`embed=1`).

### Ablation: do the gravity wells matter, or would k-means do? (2026-11-27)

**Question.** Stripped of the physics, gravbits is clustering (gravity settling is mean shift
with a gravity kernel), a Markov chain over the clusters, and per-channel residual histograms,
scored by negative log-likelihood (= code length). Is the gravity part pulling its weight?

**Arms** (`gravbits tsbad --cluster`, `trained` mode, smooth 100, all 180 TSB-AD-M-Eva series):
- `gravity`: as published (PR #88). The counts are collected while the wells still move.
- `recount`: gravity's final wells, the counts recollected over the train part with the wells
  fixed. This separates "where the wells are" from "counted while moving".
- `kmeans`: k-means++ centres in the same number as gravity found, counted like `recount`.
  Only where the wells sit differs from `recount`.

| Arm | VUS-PR | Rank of 34 | Series vs gravity (±0.005) |
|---|---|---|---|
| gravity (Linux, the earlier run) | 0.3395 | 10 | — |
| gravity (macOS rerun) | 0.3391 | 10 | 3 better, 4 worse |
| recount (Linux) | 0.3458 | 10 | 68 better, 27 worse |
| kmeans (Linux) | 0.3457 | 10 | 78 better, 34 worse |
| **kmeans, k = 64, no gravity at all** (macOS, `--kmeans-k 64`) | **0.3500** | 10 | 82 better, 40 worse |

Paired bootstrap over the 180 series (5,000 resamples): kmeans − gravity +0.006, 95% CI
[−0.005, +0.017]; kmeans − recount −0.000, CI [−0.008, +0.009]; k = 64 − gravity +0.010,
CI [−0.001, +0.022]; k = 64 − kmeans (gravity's k) +0.004, CI [−0.003, +0.015].

Per dataset (series count), kmeans − gravity: SWaT (2) −0.142, OPPORTUNITY (7) −0.050,
Exathlon (25) −0.008; PSM (1) +0.070, GHL (23) +0.038; the others within ±0.02. The fixed
k = 64 arm gives the same numbers on most datasets, so gravity most likely hit the 64-well cap
there anyway. It differs only on SMAP (+0.034 vs +0.004), MSL (+0.014 vs +0.003) and TAO
(−0.013 vs −0.002).

**Reading.**
- Where the wells sit does not explain the overall score: k-means centres do as well as
  gravity's. Most of the score comes from the coding model (transitions plus each channel's
  residual given its previous byte).
- Gravity's choice of *how many* states does not matter either: k-means with a fixed 64 and
  no gravity at all scores 0.350, at least as well as gravity's 0.3395.
- Per dataset the differences are mostly small. The large ones rest on one or two series
  (SWaT −0.142 on 2, PSM +0.070 on 1), so they are anecdotes, not findings. On the 25
  Exathlon series (the niche) k-means is −0.008.
- Counting with fixed final wells is a small free gain (+0.006). It was found on the held-out
  list, so before adopting it, it has to win on the tuning list first.
- **Verdict:** the score comes from the coding model (state transitions plus each channel's
  residual given its previous byte, as code length). The gravity wells are one way to find the
  states, not the reason it works. Honest description: a cluster-state code-length detector.
  The claim "gravity wells beat other clusterings" is not supported. PR #88 does not make it.
- Swapping in k-means is *not* adopted on this evidence: it was found on the held-out list. It
  has to win on the tuning list first. Results: `results/tsbad/ablation-m/`.

### Model size: the well cap `k_max` (2026-11-27)

**How many wells does gravity want?** Gravity sets the number of wells itself (spawn beyond the
screening length, merge, fade); `k_max` only caps it. Final well counts on the train part of
each TSB-AD-M-Eva series (`scripts/well_counts.py`, results `results/tsbad/well-counts*.csv`):
with cap 64, 97 of 180 series end exactly at the cap; with cap 256 the median is 156 and 84
series still touch the cap (Exathlon 146–256, GHL 236–256, SMD 226–256), while MSL (median 13),
SMAP (30) and TAO (5) choose few wells on their own. So every earlier result, PR #88 included,
ran gravity with its own choice switched off on about half the series.

**More wells is worse.** Cap sweep on the tuning list, `--mode trained --smooth 100`
(`results/tsbad/tune-cap/`), plus the Exathlon dev and test halves:

| Cap | Tuning (20) | Exathlon dev (11) | Exathlon test (14) |
|---|---|---|---|
| **8** | **0.439** | 0.997 | 0.991 |
| 12 | 0.424 | 0.997 | 0.979 |
| 16 | 0.394 | 0.997 | 0.822 |
| 32 | 0.384 | 0.995 | 0.888 |
| 64 | 0.385 | 0.994 | 0.967 |
| 256 | 0.375 | 0.957 | 0.892 |
| 512 | 0.348 | | |
| none (`k_max=0`, fading only) | 0.325 | | |

A cap is a regulariser, not just a memory bound: with room to spare, rare training quirks get
their own wells and counts, and the per-state statistics thin out. The response is not smooth:
cap 16 collapsed on one Exathlon workload (four series of the 12,538-row trace group, 0.93 →
0.39) where 8, 12 and 64 were fine.

**Label-free sizing (MDL).** For each series and cap, learn the first 80% of the train part and
measure the mean code length of the last 20% (normal data the model has not seen;
`tsbad.holdout_bits`, `scripts/mdl_caps.py`, `results/tsbad/mdl/`). Picking the cap with the
fewest bits per series, with no labels: tuning 0.435, Exathlon dev 0.997, test 0.978. That beats
the fixed cap 64 everywhere and avoids the cap-16 collapse, but it only ties a fixed cap of 8
(the precedent: Hu, Rakthanmanon, Keogh et al., ICDM 2011, choose a series' cardinality by MDL).

**Cap 8 on all 180 series** (TSB-AD's own `Run_Detector_M.py`, macOS): mean VUS-PR 0.3355, 10th
of 34 (cap 64: 0.3392). Per dataset it trades places: Exathlon 3rd → **1st** (0.994; CHARM-ZS
0.988, AxonAD 0.981, PCA 0.949), Daphnet 30th → 1st (one series); SWaT 3rd → 13th, PSM 5th →
20th, OPPORTUNITY 7th → 20th; the rest about unchanged. Linux gives 0.3358; 10 of 180 series
differ by more than 1e-3 between the platforms (SMAP, MSL, MITDB; up to 0.10 on MITDB id 7).
PR #88 was updated to `k_max: 8` on 2026-11-27 (user's decision), with the disclosure that the
sweep was prompted by Eva-based analyses and cap 8's Eva result was seen before updating.

**Speed.** `WellModel.remap` used to copy the whole residual table on every batch (74% of
training time at cap 256). Wells now own fixed storage slots and `remap` moves an index;
bit-identical to the old model (`tests/test_wellmodel_slots.py`), 1.6–2.9× faster at large caps,
about 12% at cap 64.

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
