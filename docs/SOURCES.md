# Sources

References behind `RESEARCH.md` and `gravbits/`. "Verified" means the citation details were
checked by web search on 2026-11-26. "From memory" means a well-known work cited without
re-checking.

## Gravitational clustering and mean-shift (gravbits/gravity.py)

| Work | Status | Link |
|---|---|---|
| W. E. Wright, "Gravitational clustering", *Pattern Recognition* 9(3):151–166, 1977, doi:10.1016/0031-3203(77)90013-9. The origin of gravity-based clustering | verified | [Scilit](https://scilit.com/publications/4195baa8cf42b295814440a4e982df43) |
| J. Gómez, D. Dasgupta, O. Nasraoui, "A New Gravitational Clustering Algorithm", SIAM SDM 2003, pp. 83–94 | verified | [DBLP](https://dblp.uni-trier.de/rec/conf/sdm/GomezDN03.html) |
| S. Kundu, "Gravitational clustering: a new approach based on the spatial distribution of the points", *Pattern Recognition*, 1999 | title verified | [catalogue](https://bvbvf1.bib-bvb.de/vufind/PrimoRecord/cdi_proquest_miscellaneous_26959678) |
| "Introduction to Gravitational Clustering", arXiv:1509.01659 (survey) | verified | [arXiv](https://ar5iv.arxiv.org/html/1509.01659) |
| "Gravitational Clustering: A Simple, Robust and Adaptive Approach for Distributed Networks", arXiv:1709.02287 | verified | [arXiv](https://arxiv.org/pdf/1709.02287) |
| D. Comaniciu, P. Meer, "Mean Shift: A Robust Approach toward Feature Space Analysis", IEEE TPAMI 24(5), 2002. Convergence for convex, decreasing kernel profiles; segmentation | verified | [PDF](https://comaniciu.net/Papers/RobustAnalysisFeatureSpaces.pdf) |
| K. Fukunaga, L. Hostetler, "The estimation of the gradient of a density function", IEEE Trans. IT, 1975 (original mean shift) | from memory | — |


## Prior art for the detector (searched 2026-11-27)

The question was whether the gravbits detector already exists: online, self-organising gravity
wells with screened attraction, scoring each time step by its causal code length (bits), with
the same model coding and generating. Searches covered gravitational clustering and outlier
detection, potential-field clustering, compression- and MDL-based anomaly detection, and
online evolving clustering for anomalies. **Each ingredient exists; no method combining them
turned up.** A search cannot prove absence, so the claim is "not found", not "new".

| Ingredient | Closest prior work | How gravbits differs | Link |
|---|---|---|---|
| Gravity-based clustering | Wright 1977; Gómez, Dasgupta, Nasraoui 2003 | screened (Yukawa) and softened force; wells live online | see the table above |
| Gravitational clustering of streams | Binder, Muma, Zoubir 2017 (streaming feature vectors as masses) | used for distributed clustering there, not as an anomaly code length | [arXiv:1709.02287](https://arxiv.org/pdf/1709.02287) |
| Potential-field clustering ("data field") | Wang, Gan, Li, Li 2011; Wang et al. 2018 (differencing potential), which also flags noise | a field over data, but offline and without a code-length score | [data field](https://pure.bit.edu.cn/en/publications/data-field-for-hierarchical-clustering/), [differencing](https://www.bohrium.com/paper-details/clustering-by-differencing-potential-of-data-field/813040177621499906-2694) |
| Gravity-based outlier detection | GOD for wireless sensor networks (univariate; multivariate left as future work); the gravitation-model outlier detector with density-guided mass, ICCS 2026 | per-point force balance there; wells plus bits here, multivariate | [GOD](https://www.bohrium.com/en/paper-details/gravitational-outlier-detection-for-wireless-sensor-networks/811268386657927168-2797), [ICCS 2026](https://www.iccs-meeting.org/archive/iccs2026/papers/167840376.pdf) |
| Compression as anomaly score | Keogh, Lonardi, Ratanamahatana et al., "Compression-based data mining of sequential data", DMKD 2007 (general-purpose compressors) | a learned, causal model of joint states, not zip/gzip | [academia.edu](https://www.academia.edu/47815775/Compression_based_data_mining_of_sequential_data) |
| MDL / pattern compression for anomalies | Smets & Vreeken, "The Odd One Out", SDM 2011 (Krimp); Akoglu, Tong, Vreeken, COMPREX, 2012 (categorical) | transactions and categorical data there; numeric multichannel streams here | [OC³](https://vreeken.groups.cispa.de/pubs/2011/occc-smets,vreeken.pdf), [COMPREX](https://www.andrew.cmu.edu/user/lakoglu/pubs/12-akoglu-anomaly-categoric.pdf) |
| Online evolving clusters with anomaly scores | AutoCloud (Bezerra et al.), CEDAS (Chenaghlou et al.), INCAD (Guggilam, Chandola, Patra; Dirichlet-process mixture), incremental Gaussian mixtures (arXiv:2412.07217) | eccentricity, density or likelihood there; gravity wells plus code length here | [AutoCloud](https://eprints.lancs.ac.uk/140670/1/Paper_Information_Sciences_Revised_auto_cloud_2020.pdf), [INCAD](https://par.nsf.gov/servlets/purl/10327355), [IGMM](https://arxiv.org/pdf/2412.07217) |
| Mean shift (what settling does) | Fukunaga & Hostetler 1975; Comaniciu & Meer 2002 | the kernel profile is the gravitational potential | see the table above |

### Second pass (searched 2026-11-27): the state-and-likelihood family

A k-means ablation (RESEARCH.md, "Ablation") showed the score comes from the coding model,
not from gravity: k-means centres in place of the wells score as well (0.350 vs 0.340 on
TSB-AD-M). So the closest prior art is any detector that learns discrete states from normal
data and scores new data by how improbable (= how many bits) it is under them.

| Closest work | What it does | How gravbits differs | Link |
|---|---|---|---|
| US patent 10489716, "Method for performing automated analysis of sensor data time series" | k-means groups sensor readings into operating states (count chosen by a heuristic), then state-duration statistics and transition matrices (Markov chains); rare transitions are flagged | **the same backbone** (states + transitions). gravbits adds per-channel residual coding inside each state, conditioned on the channel's previous value, learns the states online, and scores in bits | [USPTO](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/10489716) |
| First-order Markov detection for wireless sensor networks (arXiv:2511.00481) | bins readings into states, transition matrix from history, flags rare or unseen transitions | univariate bins there; multichannel states plus residuals here | [arXiv](https://arxiv.org/html/2511.00481v1) |
| HMM likelihood detection (long-standing; e.g. 802.11 network studies, arXiv:1707.00948; multivariate HMM framework, arXiv:2511.07995) | learn hidden states on normal data, flag windows with low log-likelihood | the same score shape (−log₂ P); gravbits' states are explicit clusters, not EM-trained hidden states | [1707.00948](https://arxiv.org/pdf/1707.00948), [2511.07995](https://arxiv.org/abs/2511.07995) |
| GrammarViz: Senin et al., "Time series anomaly discovery with grammar-based compression", EDBT 2015 | SAX symbols, grammar compression, a rule-density curve; poorly compressible stretches are anomalies | univariate symbols and grammar rules there; multichannel states and an arithmetic-code length here | [tech report](https://csdl.ics.hawaii.edu/techreports/2014/14-05/14-05.pdf), [DBLP](https://dblp1.uni-trier.de/rec/conf/edbt/Senin0WOGBCF15.html) |
| Atypicality: Sabeti & Høst-Madsen, *Entropy* 2019 | an anomaly is data an alternative model codes in fewer bits than the typical one (MDL, real-valued) | the closest *principle* (code length as surprise); gravbits is one concrete coder | [PMC](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7514700/) |
| Pattern-dictionary coding detectors (PMC9407188); pattern-based MDL for networks of multivariate devices (arXiv:2305.05538) | scores by how a learned pattern dictionary codes the series | patterns there; states plus residuals here | [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC9407188), [arXiv](https://arxiv.org/pdf/2305.05538) |
| Melnyk, Banerjee, Matthews, Oza, "Semi-Markov switching vector autoregressive model-based anomaly detection in aviation systems", KDD 2016 | discrete operating modes (semi-Markov), each with its own vector-autoregressive dynamics; anomalies where the model's prediction and the data disagree | **the closest relative of the per-channel step**: each signal predicted from its past given the mode. gravbits is the counting version: hard clusters learned online, a 256-level histogram per (state, channel, previous-value bucket) instead of a linear VAR, scored as exact code length | [arXiv:1602.06550](https://www.arxiv.org/pdf/1602.06550) |
| Hu, Rakthanmanon, Hao, Evans, Lonardi, Keogh, "Discovering the intrinsic cardinality and dimensionality of time series using MDL", ICDM 2011; DMKD 2015 | chooses a series' alphabet size and dimensionality by MDL, essentially parameter-free | the precedent for sizing gravbits' state count by held-out code length (RESEARCH.md, MDL sizing) | [PDF](https://www.cs.ucr.edu/~eamonn/ICDM_mdl.pdf), [DMKD](https://link.springer.com/article/10.1007/s10618-014-0345-2) |

**Verdict (2026-11-27).** The principle is not new: discrete states learned from normal data,
transitions between them, and an anomaly score that is the (negative log) probability, i.e.
code length. US 10489716 even pairs k-means states with transition matrices on sensor data.
Even the per-channel step has a parametric relative: switching vector-autoregressive models
(Melnyk et al. 2016) predict each signal from its past given the current mode. What gravbits
does differently is the form: states learned online by screened gravity (or k-means, which does
as well), a counted histogram per (state, channel, previous-value bucket) instead of a linear
model, exact code length as the score, and per-channel bits as the explanation. Honest positioning: a lightweight cluster-state compression detector in the HMM /
MDL tradition, not a new principle. A search cannot prove absence: "not found", never "new".

**Origin of the idea:** the author's 2021 idea of treating data as matter in a small universe of
its own and letting gravity work out what belongs together; a first attempt in 2024 failed;
reworked into gravbits in 2026.
