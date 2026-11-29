# gravbits on every dataset: setting, score, rank

Generated from the per-benchmark result files. Ranks count only
methods that finished every series of a dataset; ties go to the better rank. Sources
and protocols: `docs/RESULTS_ANALYSIS.md`.

| # | Benchmark | Dataset | Application | gravbits setting | Metric | gravbits | Rank | Best other | Compared against |
|---|---|---|---|---|---|---|---|---|---|
| 1 | TSB-AD-M | all 180 held-out series | multichannel mix (17 sources) | cap 8, trained, norm all, sum, smooth 100 | VUS-PR | 0.336 | 10 of 34 | CHARM 0.539 | TSB-AD leaderboard |
| 2 | TSB-AD-M | Exathlon | Spark cluster | cap 8, trained, norm all, sum, smooth 100 | VUS-PR | 0.994 | 1 of 34 | CHARM-ZS 0.988 | TSB-AD leaderboard |
| 3 | TSB-AD-M | Daphnet (1 series) | gait / wearables | cap 8, trained, norm all, sum, smooth 100 | VUS-PR | - | 1 of 34 | - | TSB-AD leaderboard |
| 4 | TSB-AD-M | SWaT | water treatment plant | cap 8, trained, norm all, sum, smooth 100 | VUS-PR | - | 13 of 34 | - | TSB-AD leaderboard |
| 5 | TSB-AD-M | PSM | server metrics (eBay) | cap 8, trained, norm all, sum, smooth 100 | VUS-PR | - | 20 of 34 | - | TSB-AD leaderboard |
| 6 | TSB-AD-M | OPPORTUNITY | activity sensors | cap 8, trained, norm all, sum, smooth 100 | VUS-PR | - | 20 of 34 | - | TSB-AD leaderboard |
| 7 | TSB-AD-U | all 350 held-out series | single-channel mix | frozen, older setting | VUS-PR | 0.296 | 30 of 46 | - | TSB-AD leaderboard (not submitted) |
| 8 | ESA-ADB | Mission1, 6-channel subset | satellite telemetry | cap 8, smooth 100, threshold = training contamination quantile | event-wise F0.5 | 0.004 | 5 of 12 | Telemanom-Pruned 0.786 | 11 algorithms, paper Table 2 |
| 9 | ESA-ADB | Mission1, 58 channels | satellite telemetry | cap 8, smooth 100, threshold = training contamination quantile | event-wise F0.5 | 0.004 | 4 of 10 | Telemanom-Pruned 0.061 | 9 that fit in memory, paper Table 2 |
| 10 | ESA-ADB | Mission2, 11-channel subset | satellite telemetry | cap 8, smooth 100, threshold = training contamination quantile | event-wise F0.5 | 0.112 | 5 of 12 | Window iForest 0.949 | 11 algorithms, paper Table 2 |
| 11 | ESA-ADB | Mission2, 47 channels | satellite telemetry | cap 8, smooth 100, threshold = training contamination quantile | event-wise F0.5 | 0.093 | 1 of 11 | PCC 0.079 | 10 that fit in memory, paper Table 2 |
| 12 | TSB-AD harness | ASD (12 series) | app servers | cap 8, trained, norm all, sum, smooth 100 | VUS-PR | 0.150 | 2 of 15 | KMeansAD 0.157 | TSB-AD's own detectors, rerun: 15 methods |
| 13 | TSB-AD harness | BATADAL (1 series) | city water network, attacks | cap 8, trained, norm all, sum, smooth 100 | VUS-PR | 0.872 | 1 of 15 | LSTMAD 0.605 | TSB-AD's own detectors, rerun: 15 methods |
| 14 | TSB-AD harness | CARE (17 series) | wind-turbine SCADA | cap 8, trained, norm all, sum, smooth 100 | VUS-PR | 0.072 | 1 of 12 | CNN 0.071 | TSB-AD's own detectors, rerun: 15 methods |
| 15 | TSB-AD harness | SKAB (34 series) | water-pump testbed | cap 8, trained, norm all, sum, smooth 100 | VUS-PR | 0.918 | 1 of 12 | IForest 0.542 | TSB-AD's own detectors, rerun: 12 methods |
| 16 | TSB-AD harness | TEP (20 series) | chemical plant faults (Tennessee Eastman) | cap 8, trained, norm all, sum, smooth 100 | VUS-PR | 0.944 | 1 of 14 | PCA 0.867 | TSB-AD's own detectors, rerun: 14 methods |
| 17 | TSB-AD harness | HAI (2 series) | power-plant control, attacks | cap 8, trained, norm all, sum, smooth 100 | VUS-PR | 0.028 | 5 of 6 | USAD 0.238 | TSB-AD's own detectors that finished in 2 h and 121 GB (rest stopped): 7 methods |
| 18 | ADBench | 13_fraud (3 seeds) | card fraud | cap 8, no smoothing (rows independent) | ROC-AUC (3 seeds) | 0.952 | 6 of 6 | PCA 0.959 | pyod baselines, rerun on the same split: 6 methods |
| 19 | ADBench | 16_http (3 seeds) | network intrusion (http) | cap 8, no smoothing (rows independent) | ROC-AUC (3 seeds) | 0.258 | 6 of 6 | IForest 0.999 | pyod baselines, rerun on the same split: 6 methods |
| 20 | ADBench | 34_smtp (3 seeds) | network intrusion (smtp) | cap 8, no smoothing (rows independent) | ROC-AUC (3 seeds) | 0.939 | 1 of 6 | COPOD 0.927 | pyod baselines, rerun on the same split: 6 methods |
| 21 | ADBench | 3_backdoor (3 seeds) | network intrusion (backdoor) | cap 8, no smoothing (rows independent) | ROC-AUC (3 seeds) | 0.351 | 4 of 4 | COPOD 0.786 | pyod baselines, rerun on the same split: 4 methods |
