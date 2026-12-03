# Dominance-triggered non-key logit penalty: pilot protocol

**Status:** written before any run. Exploratory: five pilot pairs, one temperature.

## Motivation
In T = 8 KD students, key-frequency dominance of the logits arrives well before generalization. The median dominance step is 0.25 of the generalization step, and dominance precedes generalization by more than 100 steps in 24 of 25 pairs. Generalization follows once the remaining non-key logit components are removed ([`docs/final/mech_summary.md`](../final/mech_summary.md)).

In the Phase 3E pilot, a random-frequency control beat key alignment, which may have acted as a non-key suppression regularizer ([`docs/phase3e/frequency_kd_report.md`](../phase3e/frequency_kd_report.md)).

**Hypothesis:** once the student's own key set dominates, directly penalizing non-key logit power removes the remaining non-key components sooner and so shortens the dominance-to-generalization gap.

## Intervention (`src/nonkey.py`, `train.nonkey_*`)
- **Training:** conventional KD at T = 8, alpha 0.5, full batch, AdamW with lr 1e-3 and weight decay 1.0. This is the Phase 3A / 3E recipe.
- **Dominance check, every 25 steps:**
  - The student's own key set is the distinct per-neuron winning frequencies of its MLP activations.
  - Dominance is the share of input-centered logit energy in the cos/sin(w(a+b)) components of that set. These are the Phase 2 definitions, computed on the full input grid from model outputs and activations only, never labels.
  - The checks are training cost and are counted in `train_flops`.
- **Switch:** at the first check with dominance ≥ 0.90 (the protocol's `dominate` threshold), the student's current key set is frozen. From then on the loss is `L_KD + lambda * L_nonkey`.
- **Penalty:** `L_nonkey` is the mean squared non-key logit on the training rows: centered logits minus their least-squares fit by the key directions plus a per-class offset. It adds 8(2|S| + 1)·n·p FLOPs per step.
- **Gradient diagnostic:** |∇penalty| / |∇KD| with respect to the logits at the switch is stored in `summary.json` as `cost.nonkey_logit_grad_ratio`.

## Conditions, per pair
| name | description |
|---|---|
| `kd_T8` | baseline (re-run on this machine) |
| `dyn_l{1,3,10,30}` | the intervention |
| `static_l{1,3,10,30}` | static control: the same penalty from step 0 on the teacher's key set, no trigger |

- **Shared across conditions:** teacher, split, initialization (asserted), dense evaluation every 25 steps to step 1,000, and stopping 3,000 steps after the 95% target has held for 400 steps (30,000-step cap).
- **Dominance logging:** every run logs own-set dominance at each evaluation. This is evaluation cost and is not charged.
- **Lambda grid:** a rough logit-gradient estimate puts the penalty's gradient comparable to the KD gradient near lambda ≈ 4. The grid brackets that by about 1/4× to 8× and was not tuned on outcomes.

## Pairs and teachers
- **Pairs:** A:100, A:104, A:103, B:102, C:105 (the Phase 3A / 3E pilot pairs).
- **Teachers:** A (split 0, init 0), B (split 1, init 1) and C (split 2, init 2), each 30,000 steps. They are trained by the runner if missing.
- **Comparisons:** teachers retrained on a different GPU will not be bit-identical to the RTX 5090 teachers. All comparisons are within this run, and the baseline is re-run here.

## Decision rule (fixed before running)
- **Convergence:** the first evaluation that starts at least 400 steps of validation accuracy ≥ 0.95.
- **RMST:** restricted mean steps, with non-converged runs charged 30,000.
- **Frozen lambda:** the dyn lambda with the lowest RMST; ties go to the smaller lambda.

The intervention is **promising** only if all three of these hold at the frozen lambda:
1. It is faster than `kd_T8` by more than 450 steps (the Phase 3E T = 8 noise floor) in at least 4 of 5 pairs.
2. It is faster than the best `static_l*` (lowest RMST) by more than 450 steps in at least 4 of 5 pairs. This tests whether the dominance trigger, and not just the penalty, matters.
3. Its compute to convergence, including dominance checks and penalty FLOPs, is below `kd_T8`'s.

Otherwise it is reported as negative or inconclusive. No confirmatory run on the 25 out-of-pilot pairs is made unless the pilot is promising.

## Running
    python -m pytest -q tests/test_nonkey.py           # unit + training-loop integration tests (CPU, ~30 s)
    python scripts/run_nonkey_pilot.py                 # teachers (if missing), then 5 pairs x 9 conditions; resumable (skips finished runs)
    python scripts/analyze_nonkey_pilot.py             # -> results/nonkey_pilot/summary.md and summary.json

- **Optional flags:**
  - `--teachers-only`: train only the teachers.
  - `--lambdas ...`: change the lambda grid.
  - `--override section.key=value ...`: change settings for every run, e.g. a CPU smoke test with `train.steps=150 model.d_model=16 model.d_mlp=32 train.device=cpu`.
- **Estimated time on an RTX 2000 Ada:** about 30 minutes for the three teachers and a similar time for the 45 student runs. This is extrapolated from the RTX 5090 timings, not measured.
