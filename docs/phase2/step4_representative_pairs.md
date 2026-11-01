# Phase 2, Step 4: representative supervised/KD student pairs

Five pairs, 10 student models, analysed with the Step-3 pipeline (`scripts/analyze_pair.py`, `scripts/summarize_pairs.py`).
Full auto-generated tables: [`pairs/pairs_summary.md`](pairs/pairs_summary.md); plots per pair in [`pairs/`](pairs/)
(`absolute.png`, `relative.png`, plus `milestone_overview.png`). **Observations are separated from hypotheses below. n = 4 informative pairs; nothing here is a statistical test.**

## Pairs and selection
A/100 (supervised fails, KD succeeds), A/104 (KD faster), A/103 (supervised faster), B/102 (neither reaches 95%; KD 0.50 vs supervised 0.05 val accuracy), and **C/105**.
C/105 was chosen by a rule fixed before any circuit analysis of config C (`scripts/select_pair.py`, `pair_selection_C.json`): among C pairs where both students converged, take the pair
whose (supervised − KD) convergence-step difference is closest to the median difference (+300); ties by lowest seed. Three pairs tied (105, 107, 109); 105 won on seed. It is a near-no-difference pair (7,000 vs 6,500 steps), i.e. deliberately not a flattering example.
Each pair uses its own configuration's teacher (A, B or C).

## Method (as implemented; reference definitions in `reference_methodology.md`)
- **Own candidate frequencies:** reference MLP-activation rule applied to each student's **final checkpoint** (all distinct per-neuron best frequencies), held fixed and tracked back through all 175 checkpoints. No agreement with the teacher is enforced.
- **Teacher-referenced analysis:** the same measures with the configuration's teacher key set (A {5,8,44,50}; B {11,16,26}; C {5,10,14,53}), reported separately and labelled "teacher-ref".
- **Measures per checkpoint:** restricted/excluded loss and accuracy (train/val rows only), fraction of logit energy in key (a+b) components, embedding spectrum concentration (top-5 share, effective number of frequencies), neuron specialization, sum of squared weights, and an embedding-space ablation (key set removed from `W_E`) with random non-key controls (5 sets, seeded) for both ablation and restricted accuracy.
- **Final-checkpoint ablations:** logit-space projections and embedding-space interventions, key set / each single key frequency / 100 random non-key sets / log-energy-matched non-key set / keep-only-key+DC, for both frequency sets. Energy-matching quality is reported (it is poor when key frequencies carry almost all energy).
- **Test data are never used** for frequency selection or thresholds. Neuron activations/logits on the full input grid are used (no labels); losses and accuracies are on train/val rows.

### Labels and milestone thresholds (fixed; applied identically to every model, teachers included)
- `candidate` (default) vs `established`. A model is `established` only if it generalized (val acc ≥ 0.95), its own key set is compact (≤ 12 frequencies), ≥ 25% of neurons are frequency-specialized (≥ 85% of variance in one frequency), removing the key set from `W_E` lowers val accuracy by ≥ 0.5, and equal-size random non-key sets lower it by ≤ 0.1. A model that did not generalize is **always** `candidate`: its frequencies are candidates, not an established circuit. Even `established` means "Fourier-structured and causally used", not a verified implementation of the full algorithm.
- Milestones (first step sustained for 5 consecutive checkpoints): **detect** = key (a+b) logit-energy share ≥ max(0.25, 3 × n_key/56); **sufficient** = restricted val accuracy ≥ 0.95 while the random non-key restricted control ≤ 0.5; **dependence** = (train acc ≥ 0.9 and) logit-space excluded train accuracy ≤ 50% of train accuracy; **dependence_emb** = (train acc ≥ 0.9 and) train accuracy with key frequencies removed from `W_E` ≤ 50% of train accuracy while random non-key removal keeps ≥ 75%; **dominate** = key energy share ≥ 0.90; **generalize** = val accuracy ≥ 0.95.
- **Disclosure:** the Step-3 thresholds were fixed on Teacher A. After seeing the first A/100 output I added the chance-adjusted clause to `detect` and the fit / random-control gates to `sufficient`, `dependence` and `dependence_emb` (diffuse 27-frequency sets and very early "dependence" were trivially crossing the original thresholds). They were then applied unchanged to all pairs and the three teachers; no threshold was changed after viewing the other four pairs. The Teacher-A milestones are unchanged by them except `dependence_emb` (1,085).

## Results
### Frequency sets (own, from final checkpoint) and overlap with the teacher
| pair | model | final val acc | status | n | own key frequencies | overlap with teacher set | P(overlap ≥ obs) if random |
|---|---|---|---|---|---|---|---|
| A/100 | supervised | 0.016 | candidate | 27 | diffuse | 1/4 | 0.94 |
| A/100 | KD | 1.000 | established | 8 | 3,5,8,16,25,39,44,55 | 3/4 | 0.008 |
| A/104 | supervised | 1.000 | established | 3 | 21,26,30 | 0/4 | 1.0 |
| A/104 | KD | 1.000 | established | 6 | 3,5,13,26,44,50 | 3/4 | 0.003 |
| A/103 | supervised | 1.000 | established | 4 | 18,26,48,49 | 0/4 | 1.0 |
| A/103 | KD | 1.000 | established | 5 | 5,8,39,49,55 | 2/4 | 0.036 |
| B/102 | supervised | 0.046 | candidate | 24 | diffuse | 2/3 | 0.39 |
| B/102 | KD | 0.502 | candidate | 18 | diffuse, includes 11,16,26 | 3/3 | 0.029 |
| C/105 | supervised | 1.000 | established | 3 | 10,25,42 | 1/4 | 0.20 |
| C/105 | KD | 1.000 | established | 4 | 5,10,14,53 | 4/4 (identical) | <0.001 |

**Failures to identify a meaningful circuit:** the supervised students of A/100 and B/102 and the KD student of B/102 have diffuse candidate sets (18–27 frequencies), no neurons with ≥85% single-frequency variance, and key-component logit-energy share 0.05–0.65; their "own" frequencies are not interpretable as a circuit, and all of their milestones are candidate-level only.

### Milestones (absolute steps; own frequencies; `-` = never reached)
| pair | model | detect | sufficient | dependence | dominate | **generalize** | gen − sufficient |
|---|---|---|---|---|---|---|---|
| A/100 | supervised (candidate) | - | 28,500 | - | - | **-** | - |
| A/100 | KD | 22,250 | 15,250 | 21,500 | 27,000 | **26,750** | 11,500 |
| A/104 | supervised | 3,500 | 14,500 | 5,000 | 16,500 | **16,000** | 1,500 |
| A/104 | KD | 3,500 | 3,095 | 6,225 | 10,000 | **9,750** | 6,655 |
| A/103 | supervised | 6,225 | 6,750 | 5,227 | 8,500 | **8,250** | 1,500 |
| A/103 | KD | 6,500 | 10,250 | 12,000 | 18,500 | **17,500** | 7,250 |
| B/102 | supervised (candidate) | - | 27,250 | - | - | **-** | - |
| B/102 | KD (candidate) | - | 2,500 | 13,750 | - | **-** | - |
| C/105 | supervised | 2,250 | 4,500 | 2,182 | 7,000 | **7,000** | 2,500 |
| C/105 | KD | 1,250 | 3,250 | 3,500 | 6,500 | **6,500** | 3,250 |

Reference teachers (same thresholds): A detect 2,250 / sufficient 6,225 / dependence 4,750 / dominate 8,000 / generalize 7,414; B 225 / 4,500 / 911 / 6,225 / 6,000; C 3,000 / 4,000 / 3,686 / 5,250 / 5,000.
Supervised − KD (positive = KD earlier), both-converged pairs: detect +0 / −275 / +1,000 (A/104, A/103, C/105); sufficient +11,405 / −3,500 / +1,250; dependence −1,225 / −6,773 / −1,318; dominate +6,500 / −10,000 / +500; generalize +6,250 / −9,250 / +500.
`dependence_emb` (embedding-space) occurs within 0.5–3k steps for every model, including the teachers (133–1,085), long before generalization; we treat it as input-representation reliance that is not circuit-specific and rely on the logit-space `dependence`.

### Final-checkpoint causal checks (validation rows)
- **Own key set, converged students (7 models):** removing it from `W_E` takes val accuracy from 1.000 to 0.005–0.020; random non-key sets of equal size leave it at 1.000 (min 0.999–1.000); keeping only the key set plus DC leaves 1.000. The same holds in logit space (0.005–0.052 vs 1.000). Energy-matched non-key controls leave accuracy at 1.000 but are weak (energy ratio 0.001–0.11), so this is "key vs. non-key", not an energy-controlled comparison.
- **Teacher-referenced:** supervised A/104 and A/103 students have no logit energy in the teacher's frequencies (0.000) and removing them changes nothing (acc 1.000). KD students depend on them: embedding-space removal of the teacher's frequencies takes val acc to 0.168 (A/100), 0.126 (A/104), 0.266 (A/103) and 0.052 (B/102, baseline 0.502) versus 0.99, 0.98, 0.95 and 0.47 for random non-key sets. For B/102 KD the energy-matched control (ratio 0.5) also lowers accuracy to 0.29, so the specificity there is partial. C/105 supervised shares only freq 10 with the teacher and is hurt by the teacher-set removal (0.262), but with a random-set minimum of 0.037 this is not separable from non-specific damage.
- **B/102 KD (not converged):** the 18-frequency candidate set and the 3-frequency teacher set both carry the KD student's partial accuracy; there is no evidence of an established circuit.

### Structure at the final checkpoint
| | embedding top-5 share | effective # embedding frequencies | specialized neurons | sum of squared weights |
|---|---|---|---|---|
| supervised (A/104, A/103, C/105) | 0.989, 0.992, 0.990 | 3.4, 5.0, 3.4 | 0.68, 0.82, 0.77 | 821, 894, 817 |
| KD (A/104, A/103, C/105) | 0.804, 0.835, 0.951 | 8.7, 9.9, 5.7 | 0.75, 0.59, 0.81 | 1,974, 2,033, 1,624 |
| KD A/100 | 0.764 | 9.7 | 0.59 | 1,680 |
| teachers A/B/C | 0.993, 0.990, 0.984 | 4.8, 3.8, 4.8 | 0.61, 0.74, 0.81 | – |

## Interpretation: competing hypotheses (4 informative pairs; descriptive only)
- **H1 — KD accelerates circuit formation (detectability).** *Weak/not supported.* Detect times differ by 0, −275 and +1,000 steps while generalization differs by +6,250, −9,250, +500; detection is not consistently earlier. Restricted sufficiency is earlier in KD for 2 of 3 converged pairs (A/104 by 11.4k, C/105 by 1.3k) and later for A/103 (3.5k); for A/100 and B/102 it is reached by KD earlier than by the supervised student, but both are candidate sets and restricted accuracy is lenient for large sets.
- **H2 — KD changes circuit utilization/cleanup timing.** *Partially consistent.* In all six converged students the step at which the key components carry ≥ 90% of logit energy coincides with generalization (within ~1,000 steps), and between-pair differences in generalization (+6,250, −9,250, +500) are mirrored by `dominate` (+6,500, −10,000, +500) but not by `detect`. KD's gap between restricted sufficiency and generalization is longer in all three pairs (6.7k, 7.3k, 3.3k vs 1.5k, 1.5k, 2.5k): the key-frequency computation becomes sufficient early but the full model does not yet rely on it. Logit-space dependence is never earlier in KD (−1.2k, −6.8k, −1.3k). So timing differences arise after detection, during the transition to dominance, in these pairs; this is correlational and threshold-dependent, and A/103 shows KD can also be slower.
- **H3 — KD yields a different (teacher-aligned, more distributed) mechanism.** *Partially supported, in two specific ways.* (i) **Frequency identity:** every KD student's key set overlaps the teacher's more than chance (A/100 3/4, A/104 3/4, A/103 2/4, B/102 3/3, C/105 4/4; all p ≤ 0.036 under random sets), and the KD students causally depend on the teacher's frequencies, while supervised A/104 and A/103 students use disjoint frequency sets. (ii) **Distribution:** final KD embeddings spread over more frequencies (effective number 5.7–9.9 vs 3.4–5.0), have lower top-5 concentration (0.80–0.95 vs 0.99), larger key sets (4–8 vs 3–4), and about twice the weight norm. The algorithm family is the same (compact Fourier-structured sets, high key-logit energy ≈ 0.98, comparable specialized-neuron fractions, same ablation signatures), so this is "same kind of mechanism, different/more spread realization", not a qualitatively different algorithm.
  Caveat for (ii): the KD objective has different optimum and loss floor than cross-entropy, so differences in weight norm or spread could reflect the objective rather than the circuit; this is not separated here.

## Limitations
- Four informative pairs (one of them a hand-picked-by-rule near tie); no inferential statistics, one teacher per configuration; pair selection for A/100, A/104, A/103, B/102 was prescribed by outcome, which is selection on the dependent variable.
- Key frequencies are chosen from the final checkpoint and then tracked backwards; early-stage restricted accuracy can be high with low logit energy (the (a+b) projection averages over the whole grid and is lenient for large sets), so `sufficient` is not a statement that a circuit existed at that step. The controls reduce but do not remove this.
- The reference selection rule has no significance threshold; diffuse sets appear for every non-converged model. Their labels are candidates only. Energy-matched controls are weak when key frequencies hold most of the energy.
- Thresholds are conventions; milestone differences of a few hundred steps are within checkpoint spacing (250 steps at best late in training, coarser/log-spaced early). Milestone comparisons are not causal; ablations support necessity of the selected frequencies for the trained model, not that they caused earlier generalization.
- The embedding-space `dependence_emb` is not circuit-specific; teacher-ref analysis of supervised students is mostly uninformative because they use other frequencies.

## Does the evidence justify expanding to the other seeds?
Yes, for cheap measures only, with the observations above turned into pre-specified, paired, configuration-clustered comparisons: (1) final-checkpoint overlap of each student's key set with its teacher's (and effective number of embedding frequencies, weight norm) for KD vs supervised; (2) the lags (dominate − detect, generalize − sufficient) and `dominate − generalize` coincidence; (3) candidate-vs-established labelling for non-converged runs and whether KD changes how often supervised-failing runs show a compact set. Analysis costs ~10 s per pair, so all 30 pairs are easily affordable. The H1/H2 timing evidence is weak and threshold-sensitive and should not be treated as confirmed; the teacher-frequency inheritance (H3-i) is the most consistent observation so far and the most worth testing. No Phase 3 conclusion is justified yet.
