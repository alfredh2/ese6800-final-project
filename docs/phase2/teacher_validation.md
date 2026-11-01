# Phase 2, Steps 1–3: Circuit-analysis pipeline validated on Teacher A

Teacher A = original teacher (init seed 0, split seed 0; sustained 95% val accuracy at step 7,414). 175 saved checkpoints.
Key frequencies come from its final checkpoint and are held fixed over training. Method and deviations:
[`reference_methodology.md`](reference_methodology.md). Plots and data: [`teacher_A/`](teacher_A/). Tests: 33 pass.
This is **one teacher, one seed**; nothing here says anything about KD yet.

## Key frequencies
Neuron-based selection (reference rule) gives **k ∈ {5, 8, 44, 50}**, won by 188 / 138 / 69 / 117 of 512 neurons (every neuron picks one
of the four). They hold 92% of the non-DC embedding energy at the end; 99% of the final logit energy is in their (a+b) components.
The embedding spectrum also has a smaller persistent peak at k=25 (~7% of embedding energy) that no neuron selected.

## Measurement-correctness checks (all pass)
| Check | Result |
|---|---|
| Fourier → inverse reconstruction of `W_E` | max error 7e-15 |
| Basis orthonormal; conjugate-pair energy = (|X_k|²+|X_{p−k}|²)/p; Parseval | unit tests |
| Ablating no frequencies (logit space and embedding space) | logits identical (diff 0.0) |
| Key components + excluded logits = original logits | max error 9e-16 |
| Ablated embeddings are real, finite, same dtype; `=` row and all other weights untouched | yes |
| Removing all non-DC numeric frequencies | output identical for every input (spread 1.5e-5); val acc 0.9% ≈ constant prediction |
| Planted frequencies recovered by neuron selection; restricted logits recover (a+b) mod p; excluded logits go to the constant | unit tests |

## Causal frequency ablation on the final teacher (validation rows only)
| Intervention | logit space: val acc / loss / mean margin | embedding space: val acc / loss / mean margin |
|---|---|---|
| none | 1.000 / 2.0e-7 / 17.1 | same |
| remove all key freqs {5,8,44,50} | **0.026 / 6.85 / −4.9** | **0.022 / 34.2 / −33.8** |
| remove only 5 | 0.919 / 0.32 / 2.9 | 0.250 / 16.3 / −14.1 |
| remove only 8 | 0.983 / 0.15 / 2.8 | 0.398 / 6.7 / −2.7 |
| remove only 44 | 0.934 / 0.19 / 3.8 | 0.594 / 4.3 / 1.9 |
| remove only 50 | 1.000 / 3.5e-3 / 7.7 | 0.901 / 0.25 / 7.6 |
| 100 random non-key sets of size 4 (mean) | 1.000 / 2.0e-7 | 1.000 (min 1.000) / 7.6e-6 |
| log-energy-matched non-key set | 1.000 / 2.2e-7 / 17.1 | 1.000 / 9.5e-4 / 14.2 |
| remove k=25 (largest non-key embedding peak) | 1.000 / 2.0e-7 | 1.000 / 6.4e-4 / 14.8 |
| keep only key freqs + DC in `W_E` | – | 1.000 / 9.4e-4 / 14.3 |
| remove all non-DC freqs | – | 0.009 / 30 / −29 |

Reading: removing the key frequencies destroys generalization, while removing equally many non-key frequencies barely changes it, and
a model whose embedding keeps only the key frequencies still computes the task. This supports the key set being necessary and
(for the embedding) nearly sufficient. Caveat: energy matching is poor (ratio 0.001 logit / 0.06 embedding) because the key
frequencies carry almost all the energy, so non-key controls are intrinsically weak; and logit-space removal is a post-hoc projection.
The k=25 ablation changes loss by ~3 orders of magnitude yet leaves accuracy at 100%, comparable to the energy-matched control, so we have no evidence it is part of the circuit.

## Developmental trends (see `teacher_A/circuit_progress.png`, `embedding_spectra.png`)
Milestones (thresholds fixed a priori; sustained over 5 checkpoints):
| milestone | step |
|---|---|
| detect: key components carry ≥25% of logit energy | 2,250 |
| dependence: excluded train acc ≤ 50% of train acc | 4,750 |
| sufficient: restricted val acc ≥ 0.95 | 6,225 |
| generalize: full val acc ≥ 0.95 | 7,414 |
| dominate: key components carry ≥90% of logit energy | 8,000 |

- Train accuracy is ~100% by step ~150 and train loss reaches ~1e-6 by ~1,500 while val accuracy stays near chance (memorization).
- Restricted val loss falls steadily from step ~1,000 (3.6 at 1,000; 1.1 at 4,000; 0.21 at 6,000) well before full val loss falls (22.9 → 16.2 at 4,000 → 8.3 at 6,000): the
  key-frequency computation becomes usable before it dominates the model's output (circuit formation).
- Excluded train loss is lowest (~8e-3) near step 1,000, then rises to ~15 by ~8,000 as predictions come to depend on the key components, then settles near ~6 (cleanup).
- Sum of squared weights peaks at ~3.4e3 (step ~1,000) and falls to ~9e2 mostly between ~5,000 and ~9,000, with the steepest drop around the val-loss collapse (cleanup).
- Embedding concentration (top-5 share) is ~0.10 at init, 0.27 at 4,000, 0.48 at 7,000, 0.97 at 10,000; neuron specialization (≥85% single-frequency) rises from 0 to 0.61 at the end, still increasing slowly after generalization.

**Qualitative agreement with Nanda et al.:** memorization → circuit formation (restricted loss improving, excluded loss rising) →
cleanup (weight-norm drop, val-loss collapse). We did not match numbers to the paper (different seed, split, init, no figure-level comparison). Phase boundaries here are
descriptive (milestones), not formally defined. A difference: the excluded loss peaks and partly recedes after generalization instead of staying high; we do not know whether the reference run does.

## Limitations
- One teacher; frequencies (and everything above) may differ across seeds. Student models may use different frequency sets, so Step 4 will select key frequencies per model.
- Fourier concentration and restricted/excluded loss are structural/behavioral evidence; they do not by themselves establish that the model implements the full Fourier algorithm (we have not checked attention-head or MLP-neuron roles).
- Key-frequency choice has no significance threshold; spurious frequencies would enter for non-converged models (to be handled in Step 4 via labelled references).
