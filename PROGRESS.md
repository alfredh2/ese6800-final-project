# Progress Report

Running log for *Interpretability-Accelerated Knowledge Distillation* (modular addition, p=113). Dated entries below are history, newest at the
bottom; this block is the current state. Current work is on `feat/baseline-ladder-confirmation`, which contains the circuit-importance and frequency-guided-KD branches (earlier entries name the branch they were done on).

## Current status
- **Scope (modular-addition track; the induction-head track is in `docs/induction/facts.md`, merged 2026-12-03):** synthetic modular addition p=113; existing one-layer teacher (128/512) and student (64/256)
  transformers on one RTX 5090; one interpretability-guided intervention to be chosen, then evaluated. Linguistic tasks, multiple intervention
  families and progressive distillation are out of the core project (future work only).
- **Phase 1** complete (30 paired supervised/KD runs, 3 teachers). **Phase 2** complete (Fourier circuit tracking, all 30 pairs). **Phase 3A**:
  exploratory frequency-filtering and temperature experiments done on five outcome-selected pairs; no confirmatory 30-pair experiment yet.
- **Final evaluation done (2026-11-25):** baseline ladder confirmed on the 25 out-of-pilot pairs (T=8 and teacher-only KD converge 25/25 in about 1,200 and 400 steps versus 19,300 for supervised, same direction in all three configurations); circuit analysis shows fast KD students reach Fourier dominance *before* generalization (supervised/T=2: with it); frequency-guided KD stays a negative pilot, unconfirmed on the 25 pairs. No further interventions are planned. Tables: `docs/final/`.
- **Robust:** Phase 1 reliability/compute result; Phase 2 teacher-frequency alignment in KD students (30 pairs); softened-target speedup (25 out-of-pilot pairs, three teachers). **Exploratory:** circuit-timing analysis (3 representative pairs plus a breadth check) and the frequency-guided pilot.
  Temperature is a discovered confound and a baseline, not a contribution.

## Open methodological concerns
- Only three independent teacher/split configurations; pairs within a configuration share a teacher and split, so pooled intervals are optimistic.
- Phase 3A pilots use five outcome-selected pairs and single deterministic runs; temperature grids were screened on those same pairs.
- Grokking convergence is numerically fragile (float32 differences of ~1e-5 move convergence by thousands of steps), so slow-regime differences
  below ~3,000 steps are not interpretable; fast regimes are well outside this noise.
- Hyperparameters (weight decay, lr, alpha) are untuned and right-censoring at 30,000 steps affects supervised runs.
- Compute accounting is not complete for any intervention yet: teacher training/inference and interpretability analysis cost must be included,
  and teacher training dominates a single student's cost (break-even ~7 students).
- Key-frequency content cannot be separated from label structure in the filtered targets; Fourier dominance tracks generalization rather than
  leading it, which limits development-triggered methods.

---

## 2026-10-17

**Status: Phase 1 (baseline training dynamics) complete. Phase 2 not started.**

### 1. Pipeline foundation (Steps 1–2)
- Created branch `feat/pipeline-foundation`; `.venv` with torch 2.11 (CUDA 12.8, needed for the RTX 5090), numpy, pyyaml, pytest, matplotlib, scipy (`requirements.txt`).
- Implemented: modular-addition dataset with seeded, persisted 30/10/60 train/val/test split (`src/data.py`); transparent one-layer transformer with named components and activation cache (`src/model.py`); dataclass/YAML configs with CLI overrides (`src/config.py`); full-batch AdamW training loop (`src/train.py`); evaluation, metrics logging (JSONL/CSV), sustained-threshold convergence detection, log-spaced + regular checkpointing with metadata (`src/evaluate.py`, `metrics.py`, `checkpointing.py`).
- Smoke test (2000 steps): train loss 4.74 → ~0, train acc 0.9% → 100%, val acc ~12% (memorization phase, as expected). Two same-seed runs gave bit-identical curves on GPU; checkpoint resume works. Results preserved in `results/preserved/`.

### 2. Reference comparison (Nanda et al.)
- Source used: TransformerLens `Grokking_Demo.ipynb`. The original Colab is login-gated, the arXiv appendix was unreadable, and the `neelnanda-io/Grokking` repo holds only saved runs/plots, so equality with the original is **unverified**.
- Matches: 1 layer, 4 heads, d_model 128, d_mlp 512, ReLU, no LayerNorm, `=` token id 113, AdamW lr 1e-3 / wd 1.0 / betas (0.9, 0.98), full batch.
- Differences: float64 cross-entropy added to match the reference (smoke test used fp32); split is numpy seed 0 with a 30/10/60 train/val/test split (reference: torch seed 598, 30/70, no val); our Gaussian init (reference: TransformerLens default, not inspected); no bias params at all (reference freezes biases at init); 30,000-step budget (reference 25,000). Full table in `README.md`.

### 3. Teacher (Step 3)
- Config `configs/teacher.yaml` (d_model 128, d_mlp 512), 30,000 steps, seed 0.
- **First sustained 95% val accuracy: step 7,414.** Final train/val/test accuracy 1.0/1.0/1.0. Train time 77 s, 4.18e14 analytic FLOPs. No regression after the transition. Train acc ~100% by step ~150; val near chance until ~5k.
- 350 checkpoints saved (log-spaced + every 250 steps). Plot: `results/teacher/curves.png`.

### 4. First student comparison (init seed 1)
- Added logit KD loss `(1-α)·CE + α·T²·KL(teacher‖student)` (T=2, α=0.5), teacher logits cached once on the training set, frozen teacher; `src/losses.py`, `scripts/run_students.py`, `configs/student_{supervised,kd}.yaml`.
- Students: d_model 64, d_mlp 256, 4 heads, shared saved init (`results/student_init.pt`, asserted identical).
- Result: supervised 17,900 steps vs KD 12,100 steps to sustained 95%; both final val/test acc 1.0. Student FLOPs identical (1.07e14); wall-clock 64.6 s vs 69.5 s. Teacher cached-logit cost 4.6e9 FLOPs.
- Tests (17 total): KL direction, loss composition, α=0 reduces to CE, gradients reach student not teacher, temperature gradient scale. Plot: `results/students_comparison.png`.

### 5. 10-seed paired experiment (completes Phase 1)
- Student init seeds 100–109; each pair starts from identical weights; reused teacher, split, hyperparameters, T=2, α=0.5, 30,000 steps. No tuning. Runs in `results/seeds/`; code `scripts/run_seeds.py`, `scripts/aggregate_seeds.py`.
- **4/10 supervised runs never reached 95% in 30,000 steps** (seeds 100, 101, 102, 106; val acc 0.8–4.4%, still memorizing). **KD converged in 10/10.**
- Converged pairs only (n=6, biased against KD): mean steps sup 16,658 vs KD 13,150; paired p≈0.35.
- Censored analysis (all 10 pairs, non-converged supervised set to the 30,000-step budget, i.e. a lower bound on KD's advantage): KD faster in 8/10 pairs; mean steps saved ≥ 6,365 (95% t-CI [375, 12,355]); mean per-pair relative improvement ≥ 17% (median 30%), t-CI [−19%, 54%]; ratio of means ≥ 29%; paired t p=0.040, Wilcoxon p=0.037, sign test p=0.11. KD slower in seeds 103 and 107.
- Compute: marginal student FLOPs saving ≥ 29% (FLOPs/step identical); wall-clock saving 17% on converged pairs. Fully accounted for a single student, KD costs ~7.8× supervised (teacher training 4.18e14 vs ~5.97e13 student); break-even needs ~33 students sharing one teacher.
- Outputs: `results/seeds/summary.{md,csv,json}`, `aggregate_curves.png`, `paired_steps.png`.

### Phase 1 conclusions
- KD tends to accelerate grokking and never failed to converge, but not in every pair; the evidence at n=10 is suggestive, not conclusive.
- The efficiency claim depends on amortizing teacher cost; the marginal student saving alone does not justify KD.

### Limitations / open issues
- Single teacher (seed 0) and single dataset split (seed 0); teacher-seed and split variance untested.
- 30,000-step cap censors supervised runs, so the true saving is probably underestimated.
- Weight decay / lr never tuned for either condition; KD might only be substituting for better regularization. α=0.5 label CE is kept, so teacher signal and extra regularization are not separated.
- FLOPs are analytic matmul counts and exclude KD-loss arithmetic.
- Reference init and original Colab not verified.

### Repo state
- 4 commits on `feat/pipeline-foundation` after `first commit` on `main`, no co-author trailers; latest `93cd7b2`. `results/` is gitignored (not versioned). 17 unit tests pass.

### Next (not started)
- Phase 2: Fourier embedding diagnostic, restricted/excluded loss, causal ablations; compare supervised vs KD circuit formation.
- Candidate follow-ups: multiple teacher seeds and splits, tuned-baseline control (weight decay), longer budget for censored runs.

---

## 2026-10-17 (later) — Phase 1 robustness: 3 teachers × 3 splits × 10 pairs

Setup: Config A = existing (teacher init 0, split 0, student seeds 100–109, `results/teacher`, `results/seeds`); B = (teacher init 1, split 1) in `results/config_B/`; C = (teacher init 2, split 2) in `results/config_C/`. Same architecture, hyperparameters (lr 1e-3, wd 1.0, full batch, T=2, α=0.5), 30,000-step cap, student seeds 100–109. Teacher logits are cached per config; within every pair both students start from identical weights (asserted). Splits are different draws (disjointness of train sets across configs was not required; only that seeds differ). No tuning. Existing runs untouched.

Code: `scripts/run_seeds.py` (now takes `--root --teacher-dir --split-seed`), `scripts/aggregate_configs.py`. Outputs in `results/phase1_robustness/`: `summary.md/json`, `all_pairs.md/csv` (all 30 pairs), `aggregate_curves_by_config.png`, `config_comparison.png`, `paired_steps_all.png`.

### Results
- **Teachers:** all converged. Sustained-95% val step A 7,414 / B 5,900 / C 4,900; final val and test accuracy 1.0 for all three; identical cost (4.18e14 FLOPs, ~77 s).
- **Reliability (converged within 30k):** supervised 6/10, 7/10, 10/10 (23/30); KD 10/10, 9/10, 10/10 (29/30). Non-converged: A/100,101,102,106 supervised; B/102 both (KD ended at val acc 0.50, supervised 0.05), B/103, B/105 supervised.
- **KD earlier / later / tie (truncated at cap):** A 8/2/0, B 7/2/1 (B/102 both censored), C 6/4/0; overall 21/8/1.
- **RMST through 30k (steps), sup → KD, paired bootstrap 95% CI of difference:** A 21,995 → 15,630, diff 6,365 [1,380, 11,220]; B 22,810 → 17,930, diff 4,880 [−985, 10,185]; C 11,580 → 10,310, diff 1,270 [−3,260, 6,060]; all 30: 18,795 → 14,623, diff 4,172 [1,112, 7,188] (relative reduction 22.2% [6.9%, 34.1%]). Hierarchical bootstrap (resample configs, then pairs): diff [313, 7,980], relative [2.4%, 35.0%].
- **Compute (marginal student, lower bound since censored runs charged 30k steps):** FLOP saving A 28.9%, B 21.4%, C 11.0%, all 22.2%; wall-clock saving 24.5%, 16.4%, 5.1%, 17.2%.
- **Fully accounted, one teacher for one student:** (KD + cache + teacher)/supervised ≈ 6.0×, 5.9×, 11.0×, 7.0× pooled. **Break-even students sharing one teacher** (formula / brute-force verified): FLOPs, teacher charged 30k steps: A 18.3/19, B 23.9/24, C 92.0/93, pooled 28.0/29; if teacher stopped at its own convergence: 5–6 pooled (A 5, B 5, C 16); by wall-clock: pooled 12.

### Takeaways
- Direction of effect holds in all three configs (KD RMST lower each time), but effect size shrinks from A to C and CIs for B and C individually include zero. In C, supervised students converge reliably and fast, and KD is slower in 4/10 pairs.
- Most of the KD advantage in A and B comes from reliability: KD rescues supervised runs that stall in the memorization phase. It is not a uniform acceleration of the grokking transition. KD is not immune either (B/102 failed).
- Compute: marginal student saving is real (~11–29% of FLOPs by config) but teacher cost dominates unless amortized over dozens of students (or cut by early-stopping the teacher).

### Caveats
- Teacher init and split vary together; only 3 independent teacher/split configs. Pair-level pooled CIs treat the 30 pairs as independent, which is optimistic (pairs within a config share teacher and split); the hierarchical interval is the more honest one but is coarse with 3 clusters. Avoid strong significance claims.
- RMST differences are lower bounds on the true advantage (censoring is mostly on the supervised side). Mean/median over converged runs only are biased low and should not be used for comparison.
- Wall-clock times come from sequential runs on one GPU; FLOPs are analytic and exclude KD loss arithmetic. Hyperparameters (especially weight decay) untuned.
- Teacher is trained to full 30k steps in all costings unless stated.

### Status
Phase 1 validation experiments complete; awaiting decision on whether Phase 1 is sufficiently validated before Phase 2.

---

## 2026-10-17 (final) — Phase 1 closed

Per project decision, Phase 1 is complete with the 30 paired comparisons; no more baseline training for now. Final interpretation is in `PHASE1_SUMMARY.md` (KD converged 29/30 vs 23/30 supervised; earlier in 21/30 pairs; lower RMST in all 3 configs; 22.2% marginal student FLOP reduction under the 30k cap; advantage largest where supervised often failed; no claim about circuit formation since none were measured; limitations: 3 independent configs, right-censoring, untuned hyperparameters). Next: Phase 2 (Fourier/circuit measurements).

---

## 2026-11-01 — Phase 2 Steps 1–3: circuit-analysis pipeline built and validated on Teacher A

Branch `feat/phase2-circuit-analysis`. Read the official Nanda et al. code (helpers.py, transformers.py, Grokking_Analysis.ipynb code cells); definitions and our deviations are in `docs/phase2/reference_methodology.md`. Notable reference facts: the official code never uses an embedding-only FT as a progress measure; key frequencies come from neuron activations; restricted/excluded loss are logit-space projections; there is no weight-space ablation in the reference (ours is an extension).

Implemented: `src/analysis/{fourier,circuits,loading,circuit_plots}.py`, `scripts/{analyze_checkpoints,frequency_ablation,validate_teacher_circuits}.py`, 16 new tests (33 total, all pass).

Teacher A results (`docs/phase2/teacher_validation.md`): key frequencies {5, 8, 44, 50}; removing them takes val acc from 1.00 to 0.02–0.03 while equal-size random non-key sets leave it at 1.00; embedding with only key frequencies still gets 1.00. Developmental ordering consistent with the paper's phases: detect 2,250 → dependence 4,750 → sufficient 6,225 → generalize 7,414 → dominate 8,000. Caveats: one teacher, energy-matched controls imperfect, a secondary embedding peak at k=25 not selected by neurons (ablation shows no clear causal role).

Not started: Step 4 (representative student pairs), Step 5, Step 6. No Phase 3 work.

---

## 2026-11-01 (later) — Phase 2 Step 4: five representative pairs

Analysed A/100, A/104, A/103, B/102 and C/105 (C pair chosen by the pre-fixed median-difference rule, `docs/phase2/pair_selection_C.json`). Each student's candidate key frequencies come from its own final checkpoint and are tracked back; teacher-referenced analysis is reported separately. Code: `scripts/{select_pair,analyze_pair,summarize_pairs}.py`, `src/analysis/pairs.py`, `tests/test_pairs.py` (39 tests pass). Write-up: `docs/phase2/step4_representative_pairs.md`.

Observations: (1) every KD student's key set overlaps its teacher's more than chance (C/105 KD is identical to the teacher's set) and KD students depend on the teacher's frequencies, while supervised A/104 and A/103 students use disjoint sets; (2) final KD embeddings are more spread (effective frequencies 5.7–9.9 vs 3.4–5.0) with ~2× weight norm; (3) detect times do not differ consistently between KD and supervised, whereas the time the key components dominate logit energy tracks the generalization-time difference in all three both-converged pairs; (4) non-converged students (A/100 sup, B/102 both) have diffuse candidate sets and are labelled candidates only. Threshold gates added after inspecting A/100 are disclosed in the write-up.

Not done: remaining seeds (Step 6), Phase 3.

---

## 2026-11-01 (final Phase 2 stage) — aggregate analysis over all 30 pairs

Frozen protocol (pilot-informed thresholds, hash `1f88e514aece`) committed before analysing the other 25 pairs: `docs/phase2/analysis_protocol.md`, `src/analysis/protocol.py`, `tests/test_protocol.py`. Batch pipeline reproduced the five-pair pilot exactly. Ran `scripts/run_all_pair_analyses.sh` (60 students, own and teacher-referenced key sets, ablations with controls), then `scripts/aggregate_phase2.py`. One bug fixed on the way: random/energy-matched control sets crashed for diffuse candidate sets with more than 28 frequencies (2 supervised students); controls are now capped at the number of available non-key frequencies and flagged. Tests: 52 pass (aggregation, missing milestones, censoring, protocol pinning).

Report: `docs/phase2/phase2_report.md`; tables/figures `docs/phase2/aggregate/`. Headlines: (1) KD students inherit the teacher's key frequencies in all 30 pairs (recall +0.64, hier CI [0.49, 0.76]; cross-teacher null +0.66) and depend on them in the embedding; (2) key-frequency logit-energy dominance (≥90%) coincides with generalization (Spearman 0.99, median lag −250 steps) far more tightly than first detection (0.69) or logit-space dependence (0.78), but it does not lead generalization; (3) KD detect/dominate/generalize timing differences are small with intervals spanning zero except under lower-bound censoring imputation (generalize +4,175 [400, 7,808]); (4) exploratory: KD students generalize while embeddings are still diffuse and heavy (effective frequencies 29.5 vs 17, ‖W_E‖² 4× larger); (5) non-generalized students have diffuse sets and little dependence; about half are flat, half mid-transition. Recommendation (not implemented): Phase 3A in cheap form — windowed logit-space alignment of the teacher's key-frequency components, with excluded-teacher-logit, random-frequency and supervised controls.


---

## 2026-11-01 (Phase 3A pilot) — causal test of teacher key-frequency content

Branch `feat/phase3a-frequency-causal-test`. Built Fourier-filtered frozen teacher targets from the Phase 2 grid projection (`src/analysis/targets.py`), validated them on the real teachers (reconstruction 1e-14, gradients incl. T² exact, 64 tests), pre-registered a pilot protocol (`docs/phase3a/pilot_protocol.md`, two dated amendments) and trained 55 KD students on the five pilot pairs (7 pre-planned variants + 2 post-hoc controls per pair; supervised and standard KD reused).

Findings (`docs/phase3a/pilot_report.md`): standard T=2 KD targets are almost one-hot and its benefit is within a numerical noise floor of up to 2,400 steps (pre-stated retained-fraction rule not usable); full teacher logits rescaled to soft calibration converge in 300–600 steps in all 5 pairs (30–60× faster); key components + constant term at the same softness do the same (5/5), while label-only soft targets mostly do not and key-removed soft targets plateau at 0.81–0.94 (reach 90% early, never 95%); teacher-frequency recall tracks the fast variants but also appears in key-removed students. Key components carry the label signal here, so necessity of "frequency content" cannot be separated from label structure. Recommendation: expand the causal test (30 pairs, temperature/scale sweep, noise estimate) before any development-aware alignment.


---

## 2026-11-01 (Phase 3A Steps 1–2) — pipeline audit and temperature/softness study

Branch `feat/phase3a-frequency-causal-test`. **Audit** (`docs/phase3a/audit/kd_pipeline_audit.md`): the 2,400-step difference between the original and full-grid KD pipelines is numerical sensitivity, not a bug: inputs/objective identical, teacher logits differ at float32 rounding (≤ 2.3e-5; same as evaluating the same rows in a different batch shape), training is bitwise deterministic, and 3e-6-level noise changes convergence steps by 1.3k–4.6k in slow regimes. **Step 2** (`docs/phase3a/step2_report.md`, 90 new runs on the five pilot pairs): conventional KD temperature tuning (T = 8–16) converges in 319–1,539 steps in 5/5 pairs (vs supervised / T = 2 KD at thousands or never); teacher-only softening (T_s = 2, T_t = 8–32, ≡ the pilot's logit scaling) is ~1.8× faster still (median 475–525); softness, not KD-gradient magnitude, is the dominant factor (T = 2 with λ = 10 stays slow; soft targets are fast for λ = 1–10); label-smoothing at matched entropy fails (1/5), so the teacher's structured soft probabilities are needed; no full-grid projection is needed (training-row logits reproduce the pilot within 50 steps). Code: `src/analysis/kd_conditions.py`, `scripts/{audit_kd_pipelines,run_audit_repro,report_audit,step2_prepare,step2_gradient_diagnostics,run_phase3a_step2,analyze_phase3a_step2}.py`; `kd_loss` gained `teacher_temperature` and `kd_weight`; training gained dense early evaluation and optional early stopping (horizon recorded). 77 tests pass. Not done: the 30-pair confirmatory sweep (frozen condition list proposed in the report), Phase 3B.


---

## 2026-11-02 — consolidation after proposal feedback (documentation only)
No new experiments or code changes. README rewritten as a concise entry point (scope, phase status, robust vs exploratory findings, direction);
this file gained the current-status and open-concerns blocks above. Detailed reports are unchanged. Two candidate interventions are under
comparison (development-aware circuit-guided scheduling; teacher-frequency-guided supervision); none is chosen or implemented.


---

## 2026-11-23 — circuit-importance data-selection feasibility diagnostic (exploratory)
Branch `feat/circuit-guided-data-selection` (from `feat/phase3a-frequency-causal-test`). Diagnostic only: no new training, no curriculum. Per-example importance (correct-logit margin drop when the teacher's key circuit is ablated; embedding ablation and logit projection, with random controls) for all three teachers, compared with per-example trajectories of the 60 existing students (`docs/phase3d/feasibility_report.md`). Findings: nearly all examples depend on the circuit; variation is mostly label-class (embedding ablation, adj. R² 0.56-0.97) or teacher margin (logit projection, Spearman about -0.4); the two interventions mostly disagree; importance adds ≤ +0.01 out-of-fold Spearman beyond class + teacher confidence and nothing beyond the student's own early loss (pre-specified practical threshold 0.05). Overhead is negligible (3.4e11 FLOPs, 0.08% of teacher training). Head and neuron-group ablations show the procedure is generic but scores are intervention-dependent. Verdict: not promising as framed; an intervention test would be needed to show informativeness. Code: `src/analysis/{importance,importance_eval}.py`, `scripts/{importance_teachers,analyze_importance_variation,student_trajectories,analyze_importance_predictive,importance_generic_ablations,export_phase3d_results}`, `tests/test_importance.py` (88 tests pass).


---

## 2026-11-23 (later) — teacher-frequency-guided KD: loss, interpretation, pilot (exploratory, negative)
Branch `feat/teacher-frequency-guided-kd`. Implemented `L_KD + λ·L_freq` (`src/freq_loss.py`, config `freq_aux_path`/`freq_lambda`, 97 tests pass): normalized squared error of the student's key-frequency (a+b) Fourier coefficients on training rows only, from cached teacher logits. It is projected logit matching (key-subspace-restricted L2), i.e. KD with anisotropic weights; it adds no teacher information (key subspace holds 98-99% of teacher logit energy) and is not novel. Overhead: 2e10 FLOPs once, +0.6% FLOPs and +6% clean wall-clock per step. Pilot (five pairs, protocol frozen before training, `docs/phase3e/pilot_protocol.json`): key alignment at T = 8 is not faster than tuned KD (RMST 1015 vs 855 at the frozen λ = 100; worse at larger λ), is slower than teacher-only softening (460), and loses to a gradient-matched random-frequency control (635; post-hoc observation, possibly a non-key suppression regularizer). Noise floor in this regime up to 450 steps (B/102). Verdict: unpromising; no 30-pair run launched. Details: `docs/phase3e/frequency_kd_report.md`.


---

## 2026-11-25 — final evaluation: baseline ladder, mechanism, systems accounting
Branch `feat/baseline-ladder-confirmation`. No new losses or interventions. Code: `scripts/run_ladder.py` (T=8 and teacher-only T_t=16/T_s=2 on the 25 pairs outside the Phase 3A/3E pilots, frozen step-2 conditions, same init asserted), `bench_ladder.py` (clean per-step time), `analyze_ladder.py`, `run_ladder_dense.py` (checkpoints every 25 steps), `analyze_fast_students.py`, `export_final_results.sh`; `tests/test_ladder.py`. Outputs: `docs/final/`.
- **Ladder (25 pairs; A 7, B 9, C 9):** mean steps supervised 19,274 (20/25 converged), T=2 13,992, T=8 1,232, teacher-only 415 (25/25 each); reductions vs supervised 27% / 94% / 98%; teacher-only is 66% below T=8; same sign in 3/3 configurations. CIs are stratified paired bootstraps conditional on the three teachers. Pilot pairs reported separately and consistent. Wall-clock uses clean per-step timing (supervised 1.85 ms, KD 2.02 ms).
- **Accounting:** teacher 4.18e14 FLOPs; break-even vs supervised 5.0-10.3 students (T=8 / teacher-only; 12.9-85.4 for T=2). Frequency-guided pilot adds 2.1e10 one-off and +0.6% FLOPs/+6.3% wall-clock per step; no end-to-end gain (break-even 6.8 vs 6.7).
- **Mechanism:** representative pairs chosen by a rule fixed before circuit analysis (median T=8 convergence step per configuration: A:108, B:101, C:108). Dense re-runs reproduced the original convergence steps (max 425 steps). Fast students are established and causally dependent, but Fourier dominance precedes generalization (median step ratio 0.25 / 0.44) instead of coinciding with it (1.02 / 1.03); Spearman of dominance vs generalization step falls from 0.96-1.00 to about 0. Teacher-key recovery 1.00 (T=2, teacher-only), 0.75 (T=8), 0.25 (supervised), median over 25 pairs. One T=8 student (B:108) never became an established circuit within its run (slow pair).
- **Caveats:** only three teachers; T and T_t chosen from the pilot-pair screen (not on the 25); milestone thresholds were fixed in Phase 2 and some sustain windows span different step counts for slow versus fast runs; frequency alignment is not full circuit transfer; early-stopped runs cannot show the late weight-norm cleanup.

---

## 2026-12-01 — report figures
Branch `feat/report-figures`. `scripts/plot_report_figures.py` draws five report-ready PNGs into `docs/final/figures/` from tracked data only: (1) teacher A Fourier spectrum plus embedding-ablation check, (2) teacher-frequency recall for 30 paired T=2 runs and 25 out-of-pilot pairs across four conditions, (3) baseline-ladder steps and FLOPs with CIs, (4) frequency-guided pilot FLOPs with the +19% FLOPs / +26% wall-clock callout (pilot only), (5) Fourier-dominance timing relative to generalization. No new experiments.

---

## 2026-12-03 — reproducibility pass
Branch `feat/final-reproducibility` = `feat/report-figures` + normal merge of `origin/feat/induction-head-setup` (clean, no conflicts; both histories kept). Added `Makefile` (setup / test / smoke / check / figures / replicate-*), `scripts/smoke_test.sh`, `scripts/check_repo.py`, `scripts/export_induction_results.sh`, `REPRODUCIBILITY.md`; split `requirements.txt` (core, with the CUDA 12.8 index) from `requirements-data.txt` (tiktoken, datasets); figure scripts take an output-directory argument; two KD integration tests no longer depend on `results/teacher`. Verified from a fresh clone with a fresh venv: tests (244 passed, 1 skipped), smoke test, repo check, regeneration of paper Figs. 1, 2, 4. Open: the data behind paper Figs. 3, 5, 6, 7 is not in the repository (needs `scripts/export_induction_results.sh` run where `results/text/` lives); one paper number (KD + schedule "18% fewer steps") does not match `docs/induction/facts.md`. See `REPRODUCIBILITY.md`, "Known gaps".
