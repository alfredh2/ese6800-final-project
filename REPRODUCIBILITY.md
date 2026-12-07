# Reproducibility guide

Companion to the report *Interpretability-Accelerated Knowledge Distillation* (Hellwig and Hofmann, ESE 6800, Fall 2026).
Paper figure numbers below are those of the final report PDF. Commands are run from the repository root.

## 1. Three levels of reproduction

| Level | What it does | Command | Needs | Time |
|---|---|---|---|---|
| 1. Smoke test | Trains tiny modular-addition teacher / supervised / KD students and a tiny synthetic induction-head model; runs unit tests and a repository check. Checks the pipeline runs; reproduces no result. | `make setup && make test && make smoke && make check` | CPU or GPU, no data | tests ~30 s, smoke ~15 s (measured on the RTX 5090; the smoke test also passes with `CUDA_VISIBLE_DEVICES=`) |
| 2. Figure regeneration | Redraws report figures from small tracked result files. Output goes to `results/repro_figures/`; the committed copies in `docs/final/` are not touched. | `make figures` | CPU | seconds |
| 3. Full replication | Retrains everything. Modular addition needs a GPU and no external data. The induction-head experiments need the text corpora (internet) and a GPU. | `make replicate-*` and section 4 | GPU | see section 3 |

A fresh clone does not need our local `results/` folder for levels 1 and 2 (verified, section 6). The induction-head figures (3, 5, 6, 7) are drawn
from the small exported run data in `docs/induction/data/` (`scripts/export_induction_results.sh`).

## 2. Environment

Tested: Linux, Python 3.12.3, PyTorch 2.11.0+cu128, numpy 2.5.4, scipy 1.18.1, matplotlib 3.11.2, NVIDIA RTX 5090 (32 GB; needs CUDA 12.8 wheels).
Dependencies are pinned in `requirements.txt` (the `+cu128` wheel comes from the PyTorch index, already listed as `--extra-index-url`).
`requirements-data.txt` adds `tiktoken` and `datasets`, needed only to tokenize text; tiktoken downloads the GPT-2 BPE file on first use.
No Dockerfile is provided: the GPU stack (CUDA 12.8 wheels) is the only fragile part and is pinned in `requirements.txt`; a container would add
driver and base-image requirements without making the pinned install any more deterministic.

    make setup                                          # python3 -m venv .venv && pip install -r requirements.txt
    .venv/bin/pip install -r requirements-data.txt      # only for text tokenization

Hardware as run for the paper: modular addition on one RTX 5090. Induction-head experiments on a cloud machine with a Quadro RTX 6000, 14 vCPU cores and
46 GB RAM (paper, section 2). Memory use was not measured or recorded for either track. The modular-addition models are small (full-batch training
on 3,830 training pairs). The unit tests and smoke test run on CPU.

Random seeds: every run records its resolved config, config hash, seeds and library versions in `run_info.json`. Training uses fixed seeds but CUDA
kernels are not bit-deterministic; a replication should match to within the numerical noise floor, not bit-for-bit. For modular-addition T=8 KD the
measured noise floor is up to 450 steps to convergence (`docs/final/ladder_summary.md`).

## 3. Experiment-to-figure map

Status columns: **regenerated** = I ran the command from a fresh clone of this branch and compared the output; **structural** = the script and
inputs exist and the command resolves, but the figure was not regenerated here; **blocked** = inputs are not in the repository.

| Paper | Content | Script | Input (tracked) | Command | Status |
|---|---|---|---|---|---|
| Fig. 1 | Teacher A Fourier spectrum (key 5, 8, 44, 50); validation accuracy 1.00 -> 0.022 when key frequencies are removed from the embedding, 1.00 with only key frequencies | `scripts/plot_report_figures.py` (fig1) | `docs/phase2/teacher_A/{circuit_metrics,ablation_step30000}.json` | `make figures-modadd` | regenerated; PNG byte-identical to `docs/final/figures/fig1_*.png` |
| Fig. 2 | Induction-head schematic | `scripts/plot_induction_diagram.py` | none | `make figures-induction` | regenerated; PNG pixel-identical, SVG differs only in matplotlib version metadata |
| Fig. 3 | Formation vs circuit importance of web passages (rho 0.47), and its development over teacher checkpoints | `scripts/plot_attribution_windows.py` | `docs/induction/data/attribution_mix.{npz,json}` (per-passage A and B; the 28 MB per-token original is not tracked) | `make figures-induction` | regenerated; PNG pixel-identical to `docs/final/attribution_windows.png`, and identical to the figure drawn from the full per-token file; rho +0.472 |
| Fig. 4 | Student FLOPs to 95% validation accuracy: KD T=8, + key-frequency loss, + random-frequency loss, teacher-only softening (five pilot pairs; +19% FLOPs, +26% wall-clock vs KD T=8) | `scripts/plot_report_figures.py` (fig4) | `docs/phase3e/pilot_summary.json` | `make figures-modadd` | regenerated; byte-identical to `docs/final/figures/fig4_*.png`. This version also has a standard-CE bar and a legend; the paper's Fig. 4 shows the four methods only. Values checked against the JSON: 3.06e12 vs 3.65e12 FLOPs (+19.2%), wall-clock +26.2% |
| Fig. 5 | Prefix-matching score and validation loss vs tokens and compute for CE, CE + schedule, KD, KD + schedule | `scripts/plot_students_report.py` (`students_main_mean.pdf`) | `docs/induction/data/stu_*/{metrics.jsonl,summary.json}` | `make figures-induction` | regenerated; PNG pixel-identical to `docs/final/students_main_mean.png` (also `students_main`, `students_main_mean_full`) |
| Fig. 6 | Share of CE-to-teacher loss gap closed on TinyStories, web, Wikipedia, books, arXiv, code | `scripts/plot_transfer_report.py` | `docs/induction/data/transfer_eval.jsonl` | `make figures-induction` | regenerated; PNG pixel-identical to `docs/final/transfer_report.png` |
| Fig. 7 | Estimated compute curves with cheaper scoring (an estimate, not an experiment) | `scripts/plot_students_report.py` (`bsched_cheap.pdf`) | as Fig. 5, plus per-token `B_l1` in `attribution_mix.npz` | `make figures-induction` | regenerated; PNG pixel-identical to `docs/final/bsched_cheap.png`; prints 0.42x span fraction, 8.16e15 -> 1.71e15 FLOPs |
| text | 30 paired comparisons: KD recall of the teacher key set 0.78-0.95 vs 0.17-0.25 supervised, KD greater excess recall in 30/30 pairs | `scripts/aggregate_phase2.py` | `docs/phase2/aggregate/`, `docs/phase2/phase2_report.md` | `make figures-modadd` (extra fig2 here) | tables tracked, figure regenerated (fig2); numbers match the Phase 2 report |
| text | Key frequencies hold 98-99% of teacher logit energy | `scripts/check_freq_equivalence.py` | `docs/phase3e/equivalence.json` (0.989 / 0.990 full-grid) | tracked output | structural |
| text | KD T=8, teacher-only softening, supervised on the 25 out-of-pilot pairs; FLOPs, wall-clock, break-even students | `scripts/analyze_ladder.py` | `docs/final/ladder_summary.{json,md}`, `bench_clean.json` | `make replicate-ladder` | structural (tracked summaries; retraining not rerun) |
| text | Circuit timing of fast KD students | `scripts/analyze_fast_students.py` | `docs/final/mech_summary.{json,md}` | `make replicate-ladder` | structural |
| text | 8.2e15 FLOPs to score 200,000 passages | `scripts/score_windows.py` (`flops` = 2 teacher forwards x `seq_forward_flops`) | `docs/induction/data/priority_B_l1_summary.json` | tracked output | logged `flops` 8.16e15 (563 s), equal to the analytic count for the d_model 512, 8-head, 2-layer, 32,768-vocabulary teacher at 512 tokens |

`fig2`, `fig3`, `fig5` of `scripts/plot_report_figures.py` are extra report-ready figures of the modular-addition results, not numbered paper figures.

### What is regenerated and what is only reported

- Student-training savings, as reported (marginal): FLOPs and wall-clock for a student to reach 95% validation accuracy, teacher cost excluded.
  Modular addition: `docs/final/ladder_summary.md`; induction heads: student compute in Fig. 5 counts student steps, the live KD teacher forwards (6.5e11 FLOPs per
  step) and the one-off window scoring, but not the teacher's own training (`docs/induction/facts.md`).
- End-to-end compute adds teacher training, cached-logit inference, frequency identification and auxiliary-loss overhead, and amortizes the teacher over
  the number of students that share it. Modular addition: teacher 4.18e14 FLOPs for the 30,000-step budget; break-even vs supervised 5.0-10.3
  students for T=8 / teacher-only KD, 12.9-85.4 for T=2 (`docs/final/ladder_summary.md`, "accounting" and "amortisation"); the frequency-guided
  pilot adds 2.1e10 FLOPs one-off and +0.6% FLOPs per step and shows no end-to-end gain. Induction heads: teacher training 4.4e16 FLOPs, scoring
  8.2e15 FLOPs; the scheduled students reach prefix matching 0.3 in fewer tokens but need more total compute than CE.
  The savings numbers do not include these overheads and the end-to-end numbers should be quoted separately.

## 4. Full replication: commands, seeds, settings

### Modular addition (a + b) mod 113

Setting: one-layer transformer without LayerNorm or biases; teachers d_model 128 / d_mlp 512, students 64 / 256, 4 heads; full-batch AdamW, lr 1e-3,
weight decay 1.0, betas (0.9, 0.98); 30% / 10% / 60% train/val/test split of the 12,769 pairs; 30,000-step cap; "converged" = first step starting
>= 400 steps of validation accuracy >= 0.95. Measured throughput: 1.85 ms/step (supervised student), 2.02 (KD student), 2.43 (teacher)
(`docs/final/bench_clean.json`), so a full 30,000-step run is about one minute; a teacher run is about 73 s (`README.md`).
Total wall-clock of the multi-pair experiments was not recorded.

Configurations A / B / C = (teacher init seed, split seed) (0, 0) / (1, 1) / (2, 2); student init seeds 100-109 in each (30 pairs).
Pilot pairs: A:100, A:104, A:103, B:102, C:105; the other 25 pairs form the confirmatory ladder.

    make replicate-modadd              # teachers A/B/C, 30 paired supervised/KD students, per-pair Fourier analysis, aggregate
    make replicate-temperature-screen  # Phase 3A pilot + temperature study; produces the T=8 and teacher-only runs that later steps reuse
    make replicate-freq-pilot          # frozen protocol + five-pair frequency-guided pilot (lambda = 100 frozen; gradient-matched random-frequency control)
    make replicate-ladder              # 25 out-of-pilot pairs x {T=8, teacher-only}, dense re-runs, clean timing, accounting, circuit timing -> docs/final/

Fourier identification and embedding ablations for Fig. 1: `python scripts/validate_teacher_circuits.py results/teacher results/analysis/teacher_A`,
then `scripts/export_phase2_results.sh`. After `replicate-ladder`, `scripts/export_final_results.sh` copies the small summaries into `docs/final/`.
Run order matters: the pilot and ladder reuse (never retrain) the supervised runs and the Phase 3A screen runs, and assert identical initialization.
Unit tests that check the frozen conditions: `tests/test_ladder.py`, `tests/test_protocol.py`, `tests/test_freq_loss.py`.

### Induction heads (two-layer attention-only transformer)

Teacher: d_model 512, 8 heads (64 dims), pre-LayerNorm, 32,768-token vocabulary (35.9M parameters), batch 32 x 512 tokens, AdamW lr 3e-3
(1,000-step warmup, constant), weight decay 0.01, fp16, init seed 1000, stopped at step 22,500 (369M tokens). Students: d_model 256, 8 heads (32 dims),
20,000 steps, same recipe. KD: alpha 0.5, T=2, live teacher forward per batch. Schedule: score 200,000 training windows by teacher circuit importance
(loss increase when L1H6 and L1H0 are mean-ablated), pool = top 10%, half of each batch from the pool until the student's best layer-1 prefix-matching score
reaches 0.3 (cap 6,000 steps). Seeds: CE 3, CE + schedule 3, KD 2, KD + schedule 2 (names `stu_*`, `stu_*_s1`, `stu_*_s2`).
Every reported run matches its config file exactly (checked against each run's `run_info.json`); further seeds override only `model.init_seed`,
`train.seed` and `train.data_seed` (1 for `_s1`, 2 for `_s2`). Details and result tables: `docs/induction/facts.md`. Recorded timings: scoring 200,000 windows 563 s.
Training wall-clock on the Quadro RTX 6000, evaluation excluded (`elapsed_s` in the exported metrics and summaries): teacher 4,163 s for 22,500 steps;
student 2,787 s (CE, CE + schedule) and 6,614 s (KD, KD + schedule, including the live teacher forwards) for 20,000 steps.

    # data (needs requirements-data.txt and internet; usage examples are in each script's docstring)
    python scripts/tokenize_text.py --out results/text/tinystories               # all 2,119,719 stories: 474.0M train tokens
    python scripts/tokenize_text.py --out results/text/web --dataset HuggingFaceFW/fineweb --config sample-10BT --val-split holdout --max-train 600000 --max-val 5000   # 415.0M train tokens
    python scripts/mix_text.py --out results/text/ts_web --dirs results/text/tinystories results/text/web --max-tokens 0 0 --val-from results/text/tinystories   # 889,037,653 tokens, 46.7% web
    python scripts/compact_vocab.py --src results/text/ts_web --out results/text/ts_web_32k --vocab 32768
    python scripts/tokenize_transfer.py --out results/text/transfer              # Wikipedia, books, arXiv, code (Fig. 6)
    # teacher and students (config comments describe each arm)
    python scripts/run_seq.py configs/text_mix.yaml train.steps=22500            # -> results/text/mix_32k_d512
    python scripts/run_seq.py configs/text_mix_student.yaml                      # CE      (seed 1: add model.init_seed=1 train.seed=1 train.data_seed=1 train.run_dir=results/text/stu_ce_s1)
    python scripts/run_seq.py configs/text_mix_student_kd.yaml                   # KD
    # circuit importance, scheduling
    python scripts/score_windows.py --teacher results/text/mix_32k_d512 --step 22500 --circuit 1.6 1.0 --n-windows 200000 --out results/text/priority_B_l1.npz
    python scripts/run_seq.py configs/text_mix_student_bsched.yaml               # CE + schedule
    python scripts/run_seq.py configs/text_mix_student_kdbsched.yaml             # KD + schedule
    # attribution (Fig. 3): first replay the teacher's first 3,500 steps (same config and seeds) keeping optimizer state every 500 steps
    python scripts/run_seq.py configs/text_mix.yaml train.steps=3500 train.ckpt_opt_every=500 train.ckpt_log_points=0 train.run_dir=results/text/mix_replay
    python scripts/circuit_attribution.py --run results/text/mix_32k_d512 --final 20000 --steps 1000 1500 2000 2500 3000 --opt-run results/text/mix_replay --circuit 0.7 1.6 1.0 --extra-val results/text/ts_web/val_web.npy --n-windows 256 --out results/text/attribution_mix.npz
    # held-out evaluation (Fig. 6) and tables
    python scripts/transfer_eval.py results/text/stu_ce ... --transfer results/text/transfer --every 1000 --out results/text/transfer_eval.jsonl
    python scripts/transfer_eval.py results/text/mix_32k_d512 --max-step 22500 --transfer results/text/transfer --out results/text/transfer_eval.jsonl
    python scripts/compare_students.py ce=results/text/stu_ce,... bsched=...,... kd=... --plot OUT.png

These commands come from script docstrings, config comments and the run scripts used on the cloud machine; they were **not re-run** here (hours of GPU
time and ~1 GB of text downloads). The data-preparation arguments match the token and document counts recorded with the corpora.

## 5. Known gaps and the smallest remedy
Checklist for the induction-head owner: [`docs/induction/data/README.md`](docs/induction/data/README.md).


1. **Induction-head run data is exported, not complete.** `docs/induction/data/` holds metrics, summaries and run configs of the ten student runs and the teacher,
   the attribution scores reduced to what the figures read, the held-out evaluation and the scoring summary (8.8 MB). Checkpoints, token arrays and the 200,000-window
   score array stay on the cloud machine. The teacher has no `summary.json` (it was stopped at step 22,500 of a 100,000-step budget).
2. (resolved) Data-preparation arguments: the commands in section 4 match the corpus `meta.json` files on the cloud machine (FineWeb `sample-10BT`, the first
   5,000 documents held out for validation and the next 600,000 used for training; all of TinyStories; no token cap in the mix; 0.83% UNK after compaction to 32,768).
   `tokenize_text.py` streams the split in file order without shuffling, so the same arguments select the same documents as long as the Hugging Face dataset revision is unchanged (not pinned).
3. (resolved) Seeds and overrides of the `_s1`/`_s2` runs and the `mix_replay` command are now in section 4.
4. **Formation-speed definition for KD + schedule**: the paper's 18% fewer steps than KD is the first step at which prefix matching stays >= 0.3 for 5 consecutive
   evaluations (KD 6,100 / 3,600, KD + schedule 4,500 / 3,500; means 4,850 vs 4,000). On the first crossing it is 34% (3,600 / 2,800), but the KD + schedule score dips when
   the schedule stops. CE numbers are the same under both definitions (CE + schedule 44% fewer with the never-converging CE seed charged 20,000, 17% on the other two seeds).
5. (resolved) The logged scoring cost is 8.16e15 FLOPs (`docs/induction/data/priority_B_l1_summary.json`), reported as 8.2e15.
6. Wall-clock for modular-addition experiments was measured sequentially on one GPU; multi-hour totals are not recorded. Bitwise determinism is not claimed.
7. Full replication was not run in this pass (see section 6); results labelled "reproduced" above refer only to the figure-regeneration level.

## 6. What was verified (this pass)

- Branch `feat/final-reproducibility` = `feat/report-figures` + merge of `origin/feat/induction-head-setup` (clean merge, both contributors' history preserved).
- Fresh clone, fresh virtual environment from `requirements-data.txt`: all pins install; `make test`: 244 passed, 1 skipped (a test that compares against local ladder results);
  `make smoke` passes; `make check` passes; `make figures` regenerates paper Figs. 1, 2, 4 plus three extra figures and skips 3, 5, 6, 7 with an explanation.
- Tests do not need `results/` (two KD integration tests had silently depended on `results/teacher` and were fixed; the behaviour they test is unchanged).
- Not run: any multi-hour training, the text pipeline, tokenization.
- Induction-head figure data: `scripts/export_induction_results.sh` run on the real `results/text/`; Figs. 3, 5, 6, 7 regenerated from `docs/induction/data/` alone are
  pixel-identical to the committed PNGs in `docs/final/`. The induction-head work not in the report (formation-importance schedules, hard-data and copyable-share control
  arms, synthetic-sequence analysis, a modular-addition non-key logit penalty) was removed from this branch; it remains in the history of `feat/induction-head-setup`.
