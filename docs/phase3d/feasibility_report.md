# Circuit-importance-guided data selection: diagnostic feasibility study

**Status:** exploratory diagnostic, teacher-only scoring plus analysis of existing student checkpoints. No new training and no curriculum was
implemented. Branch `feat/circuit-guided-data-selection`. Test split never read. Outputs: `variation.png`, `variation.json`,
`predictive_summary.json`, `predictive_per_student.json`, `importance_teachers.json`, `generic_ablations.json` (this directory; regenerate with
`scripts/importance_teachers.py`, `analyze_importance_variation.py`, `student_trajectories.py`, `analyze_importance_predictive.py`,
`importance_generic_ablations.py`, then `export_phase3d_results.sh`).

**Verdict: not promising enough to justify a curriculum intervention as framed.** Importance scores vary across examples, but the variation is
mostly a label-class effect or a function of teacher margin, and adds no useful predictive information beyond teacher confidence, label class
and the student's own early loss. The scores are also intervention-dependent (the two Phase 2 interventions disagree). Details and caveats below.

## 1. Scores (per training row, teacher final checkpoint)
Importance = drop in the correct-answer logit margin (and CE increase, prediction flip) when the teacher's key circuit is ablated. Two Phase 2
interventions, plus 20 equal-size random non-key controls per teacher:
- **Embedding ablation** (key Fourier frequencies projected out of `W_E`, then re-run the network): a true intervention on the model.
- **Logit projection** (key (a+b) components removed from the grid logits, the reference "excluded" logits): post-hoc, grid-global, linear.

Limitations: key sets come from the final teacher checkpoint (rule frozen in Phase 2); the embedding ablation is so destructive that 98% of
training rows flip (random controls: 0%), so flip is uninformative and only the continuous drop carries signal; the logit projection is not a
re-run of the network; in modular addition every example needs the same circuit, which limits variation by construction.

## 2. Variation across training examples (`variation.png`)
| Teacher | key freqs | CV emb. drop | CV logit drop | adj. R² of label class: emb / logit | Spearman emb vs logit |
|---|---|---|---|---|---|
| A | 5, 8, 44, 50 | 0.34 | 0.11 | 0.75 / 0.14 | 0.13 |
| B | 11, 16, 26 | 0.39 | 0.21 | 0.97 / 0.38 | 0.63 |
| C | 5, 10, 14, 53 | 0.31 | 0.11 | 0.56 / 0.30 | -0.06 |

- Nearly all examples depend on the circuit (random-control drop is 0.1 to 0.4 logits against 25 to 85 for the key set; teacher margin 15 to 21).
- The logit-projection drop is narrow (5th to 95th percentile about 19 to 27 for A, about 18 to 34 for B) and anticorrelated with the teacher's own
  margin (Spearman -0.36 to -0.47): it mostly measures how confident the teacher is.
- The embedding-ablation drop is largely determined by the **label class** (adjusted R² 0.56 to 0.97), i.e. which class the broken network
  collapses toward, not by properties of the example. The two interventions agree only for teacher B.
- Conclusion: there is variation, but the circuit-specific, example-level part is small and intervention-dependent.

## 3-4. Predictive value beyond baselines (`predictive_summary.json`)
Pre-specified analysis (written into `scripts/analyze_importance_predictive.py` before any importance-vs-outcome statistic was computed).
60 Phase 1 students; out-of-fold Spearman from ridge models with in-fold class target encoding.
Target A (train rows, used to choose the score variant): mean per-example CE up to the student's own 99% train-accuracy checkpoint.
Target B (validation rows, evaluation only): log10 step at which each validation example becomes sustainedly correct (52 of 60 students
generalized enough to be scored; mean within-student spread of 0.26 in log10 steps).

| model | A: Spearman | B: Spearman |
|---|---|---|
| class + teacher confidence (M0) | 0.16 | 0.09 |
| M0 + student early difficulty (M2) | 0.85 | 0.52 |
| gain from adding importance to M0 (variant chosen on A: logit class-residual) | +0.004 | +0.008 |
| gain from adding importance to M2 | 0.000 | 0.000 |

- Best variant chosen on A: class-residualized logit-projection margin drop. All four variants and the within-class permutation null are in the JSON.
- Gains over M0 are statistically distinguishable from zero for the logit variants (bootstrap CI over students within configuration roughly
  +0.003 to +0.012) but far below the pre-specified practical threshold of 0.05; embedding-ablation variants add nothing (about 0.000).
- Added to the student's own early loss, importance adds nothing. The student-difficulty baseline is strong (and uses validation rows for B,
  so it is optimistic), but is only available during student training, whereas importance is available before it.
- Importance alone with class (A: 0.145) predicts slightly worse than class plus teacher confidence (0.159); no variant closes that gap.
- Not tested: whether *training on* high-importance examples helps. These analyses are correlational on existing runs and cannot establish
  that selecting or ordering examples by importance would speed up distillation.

## 5. Generalizability (`generic_ablations.json`)
`src/analysis/importance.py` defines importance for any `model -> ablated model` intervention. Demonstrated with attention-head ablations
and per-frequency MLP-neuron-group ablations on the same teachers: all four heads and every neuron group yield per-example margin drops
(mean 6 to 22 logits, CV 0.13 to 0.51) in under 0.1 s per teacher. Their per-example scores correlate only weakly and inconsistently with the
Fourier logit-projection score (Spearman about -0.5 to +0.4). So the *procedure* transfers to heads, neurons, channels or SAE features on
other architectures (needs only a forward pass and labels), but the score depends on which component is ablated, so any use would have to
identify the relevant component first and validate the score against outcomes, as done here. Here every example uses the same mechanism,
so tasks with heterogeneous capabilities (different circuits for different example types) are where example-level circuit importance is more
plausible than modular addition.

## 6. Cost and limitations
- Overhead: 1 baseline + 1 ablated + 20 control forward passes over the 12,769-row grid, about 3.4e11 FLOPs and 0.02 to 0.06 s per teacher
  (0.08% of the teacher's training FLOPs, 4.18e14). Key-frequency identification is already part of Phase 2. Cost is not the obstacle.
- Three teachers/splits, 60 students, single deterministic runs; one-layer modular addition only.
- Student targets are indirect: per-example memorization difficulty (a few hundred steps, coarse checkpoint grid with ties) and the order in
  which held-out examples become correct. Per-example *influence on generalization* is not observable from existing checkpoints.
- The student baseline in B uses validation-row losses and is optimistic; ridge on rank features may miss nonlinear structure.
- Student circuits differ from the teacher's (Phase 2); teacher-circuit importance need not describe what a student relies on.

## Recommendation
Do not build a circuit-importance curriculum on this evidence. If the direction is revisited, first run a small intervention test (train on
top-importance vs bottom-importance vs class-matched random subsets, against tuned-temperature KD) because only an intervention can show
informativeness; and prefer a task with heterogeneous circuits, where per-example importance has real variation to exploit.
