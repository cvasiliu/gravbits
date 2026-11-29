# gravbits beyond TSB-AD: results on 12 application datasets

One setting of gravbits (well cap 8, chosen on TSB-AD's tuning lists before any of these runs)
against the methods each benchmark already uses, scored by each benchmark's own code. Every
number is one run (ADBench: mean of 3 seeds). The full per-dataset table, with the setting and
the comparison set of each row, is [`RESULTS_TABLE.md`](RESULTS_TABLE.md).

## Summary

| Where | Datasets | gravbits ranks |
|---|---|---|
| Industrial process and plant telemetry | BATADAL (water network), SKAB (water-pump testbed), TEP (chemical plant), CARE (wind turbines) | **1st on all four** |
| Spark cluster telemetry (TSB-AD-M) | Exathlon | **1st of 34** (level with CHARM-ZS) |
| Satellite telemetry, all channels | ESA-ADB Mission2 (47 channels) | **1st of 11** |
| Satellite telemetry, other sets | ESA-ADB Mission1 (6 and 58 channels), Mission2 (11 channels) | 4th–5th |
| Server metrics | ASD | 2nd of 15 |
| Network intrusion (tabular) | ADBench smtp | 1st of 6 |
| Network intrusion (tabular) | ADBench http, backdoor | last |
| Card fraud (tabular) | ADBench fraud | last of 6 (0.952 vs 0.959) |
| Power-plant control under attack | HAI | 5th of 6 |
| The whole TSB-AD-M benchmark | 180 series, 17 sources | 10th of 34 (leader CHARM 0.539 vs 0.336) |

## What the wins have in common

The four plant datasets, Exathlon and ESA Mission2 are **many channels that move together
through a few recurring operating states**, where an anomaly is a new *combination* of readings
rather than one reading out of range. That is exactly what the gravity wells model: each well
is a joint state, and the score is how many bits the current row costs given the wells.

| Dataset | gravbits | Best other method | Margin |
|---|---|---|---|
| BATADAL | 0.872 | LSTMAD 0.605 | +0.27 |
| SKAB | 0.918 | IForest 0.542 | +0.38 |
| TEP | 0.944 | PCA 0.867 | +0.08 |
| CARE | 0.072 | CNN 0.071 | tie |
| Exathlon | 0.994 | CHARM-ZS 0.988 | tie |
| ESA Mission2, 47 channels (event-wise F0.5) | 0.093 | PCC 0.079 | +0.01 |

(VUS-PR unless noted; ESA scores are low for every method, see below.)

## What the losses have in common

- **Tabular intrusion data (http, backdoor).** Rows are independent records, not a time series,
  and the attacks are likely extreme values in one or two features. Isolation Forest (0.999 on
  http) and COPOD are built for exactly that; gravbits' joint-state model adds little there
  (inference: its byte coding of each feature may also blur single-feature extremes). smtp is the
  exception (1st); why it differs was not analysed.
- **HAI (power-plant control under attack).** Two long series (about 1.3 million rows, 79 and
  86 channels) with deliberate attacks on control loops. The deep models that see time windows
  (USAD 0.238, CNN 0.203) do far better than gravbits (0.028); a likely reason, not tested, is
  that the attacks change how readings evolve over time more than which states occur.
- **Card fraud** is close (0.952 vs 0.959 for PCA) but last, because every method is near the top.

## ESA satellite telemetry: what the numbers mean

ESA-ADB's event-wise F0.5 punishes every false alarm; on Mission1 the best published method
scores 0.061 (58 channels) and most score below 0.001. gravbits flags a second operating regime
that appears in some years and not others (alerts come in eras, not events), which makes its
event-wise precision low. A rolling baseline (subtract the score's median over the previous day)
raises Mission1's 58-channel event-wise F0.5 from 0.004 to 0.012 and recall from 0.20 to 0.35,
but lowers it on the 6-channel subset. It was chosen after seeing these test results, so it is
**not** part of the reported setting; it is recorded as an exploratory result only.

## Cost

gravbits runs on CPUs, one process per series, with no pretraining and no GPU. On HAI it took
83 minutes for both series. Among the others that finished, HBOS took 15 seconds and COPOD 57
seconds (CPU), and USAD, TranAD and CNN took 45 minutes to 2.2 hours on a K80 GPU. PCA and
Isolation Forest needed 78–114 GB of memory on HAI and could not finish in 121 GB; KNN- and
LOF-type methods ran over 2 hours per series without finishing and were stopped. On ESA-ADB,
gravbits fitted in memory on the full channel sets where some published methods did not
(their own paper reports 9–10 of 11 methods there).

## How it was run

- **Rivals.** TSB-AD harness datasets (ASD, BATADAL, CARE, SKAB, TEP, HAI): TSB-AD's own
  detectors and its published best hyper-parameters, rerun on the same files and scored with
  TSB-AD's VUS-PR. Deep detectors ran on K80 GPUs (cuDNN off, which the K80 needs). ADBench:
  the pyod baselines on ADBench's own split, ROC-AUC, 3 seeds. ESA-ADB: gravbits through the
  benchmark's own TimeEval pipeline and metrics, ranked against the paper's Table 2 (Kotowski
  et al., arXiv 2406.17826); our rerun of its iForest reproduces the paper's column exactly.
- **Ranking rule.** A method is ranked on a dataset only if it finished every series of that
  dataset. Methods that ran out of memory or time are left out, not given a zero.
- **Data.** Only datasets that download directly, without a login or request form.

## Caveats

- One run per dataset (3 seeds for ADBench); no confidence intervals.
- The rivals use published default or best settings, not tuned per dataset; gravbits uses one
  fixed setting everywhere, also untuned per dataset.
- CARE's ranking is close (0.072 vs 0.071), and three deep-model runs on these datasets did not
  finish (501 of 504), so a rank there could still move by one.
- HAI was stopped with 5 of its 15 rival methods finished; gravbits' rank is among those 5.
- ESA ranks compare against the paper's published numbers, not a rerun of every method.
