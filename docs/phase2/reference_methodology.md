# Reference methodology (Nanda et al. 2023) and our implementation

Sources read verbatim: official repo `mechanistic-interpretability-grokking/progress-measures-paper` — `helpers.py`,
`transformers.py`, and the code cells of `Grokking_Analysis.ipynb` (outputs ignored). The paper PDF itself was not
readable by our tooling, so the definitions below are taken from the code, not the paper text.
Our code: `src/analysis/fourier.py`, `src/analysis/circuits.py`, tests in `tests/test_fourier.py`, `tests/test_circuits.py`.

## Definitions in the reference (and what is transformed)
| Quantity | Reference definition | Tensor |
|---|---|---|
| Fourier basis | `make_fourier_basis`: row 0 = const `1/sqrt(p)`, then unit-norm `cos(2πkx/p)`, `sin(2πkx/p)` for k=1..p//2 interleaved (rows 2k-1, 2k) | real orthonormal p×p |
| Embedding spectrum (Fig. 3a) | `(W_E[:, :-1] @ basis.T).norm(dim=0)`: norm over d_model of each Fourier component of the numeric token embedding (the `=` row dropped). **Not normalized, DC not excluded** | `W_E` numeric rows |
| Key frequencies | Last-position MLP post-activations on the full p×p grid are centered over the batch, 2D-Fourier-transformed over (a, b). For each neuron and each k=1..p//2, the fraction of squared 2D-Fourier mass in the terms {const, cos k, sin k}² (excluding const-const, which is 0 after centering) is computed; the neuron's frequency is the argmax. **Key frequencies = all distinct per-neuron argmax values**, no threshold or minimum count. (`transformers.py` variant loops k=1..p//2−1, silently skipping k=56; the notebook uses all 56.) | `blocks.0.mlp.hook_post[:, -1]` |
| Frequency components of logits | `get_component_cos_xpy` / `_sin_xpy`: unit vectors over the p² grid for cos(w(a+b)) = (cos⊗cos − sin⊗sin)/√2 and sin(w(a+b)) = (sin⊗cos + cos⊗sin)/√2; each of the p output columns of the logits is projected onto them | final logits `[p², p]` (`=` column dropped) |
| Restricted ("trig") loss | Logits replaced by the sum of the cos/sin(w(a+b)) components for all key w, **plus bias correction** (add back `mean(original − restricted)` over inputs); cross-entropy over **all p² points** (`mode='all'`) | final logits |
| Excluded loss | Remove the cos/sin(w(a+b)) components of **all key frequencies together** from the logits (`excluded_loss_2D_full`), cross-entropy on the **training points** only; no bias correction. A per-frequency version (one frequency removed at a time) is also logged | final logits |
| Other measures | Sum of squared weights per parameter tensor; a 3D variant of excluded loss using cos(w(a+b−c)); cos coefficients per w; loss in float32 despite a comment saying float64 | |
| Frequency ablation | **None in the official code** other than the logit-space excluded loss above. There is no weight-/activation-space ablation | |
| Key set over time | Computed once from the final checkpoint and held fixed across checkpoints | |

Important: the embedding Fourier transform alone is *not* a circuit measure in the reference; restricted/excluded
loss and the neuron-frequency selection are what carry the progress-measure claims.

## Our implementation and deviations
1. **Same:** basis, 2D component directions, neuron-based key-frequency rule (k=1..56, no threshold), restricted loss with
   bias correction, excluded loss removing all key frequencies together, key set fixed from the final checkpoint,
   sum of squared weights (we also keep per-tensor values). Verified by unit tests on planted structure.
2. **Evaluated on train/val rows, not test or all points.** The reference reports restricted loss on all p² points
   (which includes test points) and excluded loss on train. We report both on train and on validation rows, and the
   test split is never used. The projection itself uses the model's logits on the full grid (needed for the 2D Fourier
   components; no labels involved).
3. **Float64 cross-entropy** (the reference's helper is float32).
4. **Embedding spectrum is normalized** (energy share per frequency over non-DC frequencies; DC reported separately),
   with concentration summaries (top-1/top-5 share, effective number of frequencies). The reference plots raw norms.
5. **Extension, not in the reference:** `ablate_embedding` projects frequencies out of the numeric rows of `W_E` and re-runs
   the network (a true causal intervention on the model input representation); `keep_only_embedding` is its
   sufficiency counterpart. The logit-space ablation (reference excluded loss) is a post-hoc projection of the outputs.
6. **Controls (extension):** random non-key frequency sets of equal size (100 draws, seeded) and a log-energy-matched non-key set,
   in both ablation spaces. Matching is imperfect when key frequencies carry >99% of the energy (achieved ratios are reported).
7. **Additional functional measures (ours):** fraction of logit energy in key (a+b) components, fraction of neurons with
   ≥85% of variance in one frequency (the notebook's cluster threshold), and threshold-crossing milestones
   (`milestones()`, thresholds fixed a priori).
8. **Model differences:** our model has no biases (the reference has biases frozen at their initial values), a p-way unembed
   (reference has p+1 outputs and drops `=`), our own init scale, a 30/10/60 split with a different seed, and checkpoints that
   are log-spaced plus every 250 steps (reference: every 100 epochs). The grid ordering (row = a·p + b) matches.
9. Not implemented: the 3D cos(w(a+b−c)) variants and component (attention head / neuron) ablations.
