# Induction-head experiments: reference facts for the report

Plain notes, not a report. Numbers come from `results/text/` (synced copies; the full runs and checkpoints are on the
Lambda filesystem `/lambda/nfs/ese-experiments/ese6800-final-project`). Figures are in `docs/final/`.

## Path to a teacher that forms induction heads
- Synthetic random-numeric sequences (`src/seq_data.py`, 2-layer attention-only): induction did not form reliably;
  lookup solutions won. Abandoned for natural language.
- TinyStories only (pre-LayerNorm, 8k vocab, fp16, lr 3e-3): a previous-token head formed but layer-1 prefix matching
  stayed weak (max 0.13 at d256 after 100k steps; 0.18 at d512 after 51k steps). LR decay did not help (0.12).
  Likely cause: too few repeated tokens in TinyStories to make induction worth learning.
- Adding web text fixed it: TinyStories + FineWeb (47% of training tokens, 889M tokens total), 32,768-token
  vocabulary (GPT-2 BPE remapped to the mix's most frequent tokens; 0.8% UNK).

## Models
- Teacher `results/text/mix_32k_d512`: 2-layer attention-only transformer, d_model 512, 8 heads (64 dims), pre-LayerNorm,
  35.9M parameters (most in the 32k embedding). Batch 32 x 512 tokens, AdamW lr 3e-3 (1k-step warmup, constant),
  weight decay 0.01, fp16. Stopped at step 22,500 (369M tokens; 100k-step budget). Training cost 4.4e16 FLOPs.
  Final validation loss 2.12.
- Students: same recipe at half width (d_model 256, 8 heads of 32 dims), 17.4M parameters, 20,000 steps (328M tokens).
  Arms share initialization and data order per seed.
- Validation loss (`text_loss`) is on TinyStories validation windows (`configs/text_mix.yaml` comment).

## Progress measures (`src/analysis/induction.py`, `src/analysis/text.py`)
- Previous-token score: best layer-0 head's attention to the previous token on repeated random-token probes
  (128 tokens of frequency rank 50-2000, period 16-48).
- Prefix-matching score: best layer-1 head's attention from a repeated token to the token after its first occurrence
  (same probes). Formation threshold used throughout: 0.3.
- Induction gain: loss on a shuffled copy minus loss on an exact copy of a real-text segment (nats); isolates order,
  i.e. induction rather than unigram copying.

## Teacher circuit and timeline
- Circuit: previous-token head L0H7, induction heads L1H6 (main) and L1H0.
- Previous-token score 0.05 at step 500 -> 0.49 at step 1,000 (>= 0.3 at step 900).
- Prefix matching 0.03 at step 1,000 -> 0.33 at step 2,000 (>= 0.3 at step 2,000) -> 0.66 at step 3,000.
- Induction gain >= 0.3 at step 2,300; 0.54 at the end.
- So the formation window is roughly steps 750-3,000 (25-100M tokens), previous-token head first.

## Two kinds of importance per passage (`scripts/circuit_attribution.py`, `src/analysis/attribution.py`)
Passages = 512-token windows of training text.
- Circuit importance (called B internally): loss increase (nats) when the circuit heads are mean-ablated in the
  finished teacher.
- Formation importance (A): TracIn-style -grad(loss) . P grad(M), how much a passage's gradient moves a progress
  measure M at a checkpoint (P = Adam preconditioner). Arbitrary units. Summed over checkpoints 1,000-3,000, weighted
  by learning rate.
- Spearman correlation of the two over 256 web passages (main induction head L1H6 as M): 0.47. By teacher checkpoint:
  0.02 (step 1,000), 0.18 (1,500), 0.41 (2,000), 0.43 (2,500), 0.46 (3,000). Other measures (second induction head,
  previous-token head, induction behavior) show the same rise.
- TinyStories passages correlate less (0.23); all 512 passages: 0.39.
- Both kinds of importance correlate with the share of copyable tokens (A 0.35, B 0.72).
- Takeaway: the passages a finished circuit relies on overlap with the passages that build it, increasingly so once
  the circuit starts forming. That justifies scheduling by circuit importance, which is cheap to measure post hoc.
- Figure: `docs/final/attribution_windows.pdf` (web only, "illustrative").

## Intervention: circuit-importance data schedule (`train.priority_*` in `src/seq_train.py`)
- Score 200,000 random training passages with the finished teacher (step 22,500): circuit importance of L1H6 + L1H0.
  Cost: 2 teacher forwards per passage = 8.2e15 FLOPs (563 s).
- Pool = top 10% (20,000 passages). While active, half of every batch is drawn from the pool.
- Stop when the student's own prefix-matching score reaches 0.3 (cap 6,000 steps); then normal data.
- Arms: CE, CE + schedule, KD (alpha 0.5, T = 2, live teacher forward per batch), KD + schedule.
  Seeds: CE 3, CE + schedule 3, KD 2, KD + schedule 2.

## Results (`docs/final/students_main*.pdf`, `transfer_report.pdf`)
Step at which prefix matching first reaches 0.3 (per seed):

| arm | steps | compute at that point (1e15 FLOPs) |
|---|---|---|
| CE | 4,900 / never / 4,700 | 4.6 / - / 4.4 |
| CE + schedule | 4,100 / 8,500 / 3,900 | 12.0 / 16.1 / 11.8 |
| KD | 6,100 / 3,600 | 9.6 / 5.7 |
| KD + schedule | 3,600 / 2,800 | 13.9 / 12.6 |

- In tokens the schedule forms the circuit earlier in all 3 CE seeds and both KD seeds; KD + schedule is the fastest
  arm. CE seed 1 never formed it (max 0.29); its scheduled counterpart did, late (8,500).
- In compute the schedule loses: the 8.2e15 one-off scoring costs more than the student needs to form the circuit
  (CE reaches 0.3 at ~4.5e15).
- Final validation loss (mean over seeds): CE 2.276, CE + schedule 2.273, KD 2.242, KD + schedule 2.243.
  Final induction gain: CE 0.35, CE + schedule 0.40, KD 0.44, KD + schedule 0.44.
- Compute counts student steps, KD teacher forwards (6.5e11 per step) and one-off scoring; not the teacher's own
  training (4.4e16).

## Cheaper scoring (estimate, `docs/final/bsched_cheap.pdf`)
- Drop the intact pass by logging the teacher's per-token losses during its training: x0.5.
- Fill the pool with the most important 128-token spans instead of whole passages: the same pool size and mean
  importance needs 0.42x the scored text (measured on per-token importance of 512 passages; 64-token spans: 0.30x).
- Together 0.21x: 8.2e15 -> 1.7e15 FLOPs. Compute to prefix matching 0.3 would then be CE + schedule 5.5 / 5.3,
  KD + schedule 7.4 / 6.1 (vs CE 4.6 / 4.4, KD 9.6 / 5.7).
- Assumes the cheaper pool trains the student equally well (not run). Caveats: logged losses come from a
  partly-trained teacher; stitched spans lose context.

## Transfer (final checkpoints; `scripts/transfer_eval.py`)
- Held-out domains: Wikipedia, books, arXiv, code. Plotted as the share of the CE-to-teacher loss gap closed.
- KD closes 43-73% of the gap on held-out domains; KD + schedule about the same (44-64%); CE + schedule -1 to 19%.
- Paired test over seeds (seed-matched init and data): CE + schedule vs CE not significant on any domain
  (Wikipedia -0.083 nats, p = 0.09; held-out mean excluding code -0.038, p = 0.15). With 3 paired seeds an exact
  permutation test cannot go below p = 0.25. KD vs CE: same sign in every seed and domain, large on code (-1.1 nats),
  but only 2 seeds (paired p 0.25-0.37; Welch p 0.03-0.05 on web, Wikipedia, arXiv, uncorrected).
- Detecting the CE + schedule effect (excluding code) would need ~6-7 paired seeds.

## Controls (seed 0, same schedule mechanics)
- Hard-data schedule (top 10% by teacher loss, not circuit importance): prefix matching 0.3 only at step 17,800;
  final loss 2.297. Hard text alone does not drive formation.
- Copyable-share schedule (top 10% by share of copyable tokens): never reached 0.3; final loss 2.280, gain 0.22.
- So circuit importance carries information beyond "hard" or "repetitive" text.

## Formation-importance (A) schedules: appendix only
- A-oracle (A scored after the fact on teacher steps 1,000-3,000): prefix 0.3 at 15,400 / 4,500 steps.
- Two-phase A-oracle (steps 250-1,000 pool until the student's previous-token score >= 0.3, then the 1,000-3,000
  pool): 4,300 / 5,100. Better than late-only, not better than the circuit-importance schedule.
- A-online (scored from the student's own gradients during training): 8,800 / 9,600; ~0.55 s/step while active
  vs 0.14 s/step plain.
- Scoring cost after the fact is very high (1.1e17 FLOPs, 162 min for both pools), more than the teacher's training.
  Logging during teacher training would be cheap but requires knowing the circuit before it forms.
- Decision: left out of the main report (seed 1 was not convincing).

## Caveats
- Seeds: 2-3 per arm; one teacher; one student size; one data mix.
- Formation threshold (0.3) and stop rule chosen once, not tuned.
- Teacher stopped at 22,500 steps, not trained to convergence.

## Files
- Configs: `configs/text_mix.yaml` (teacher), `configs/text_mix_student*.yaml` (arms).
- Scoring: `scripts/score_windows.py` (circuit importance), `scripts/score_windows_A.py` (formation importance),
  `scripts/circuit_attribution.py` (per-token A and B).
- Figures: `scripts/plot_attribution_windows.py`, `scripts/plot_students_report.py`, `scripts/plot_transfer_report.py`.
- Tables: `scripts/compare_students.py`, `scripts/plot_transfer.py`.
