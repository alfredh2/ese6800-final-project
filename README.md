# Interpretability-Accelerated Knowledge Distillation

## Overview
**Question:** how does knowledge distillation (KD) affect the development and transfer of generalizable computational circuits, and can that
understanding yield one intervention that makes training more compute-efficient?

**Two experimental settings** (final report: Hellwig and Hofmann, "Interpretability-accelerated knowledge distillation", ESE 6800):
1. **Modular addition** (tables below). Fourier circuits in one-layer transformers; KD transfers teacher frequencies; softened-target KD is much faster; a key-frequency auxiliary loss does not beat tuned KD.
2. **Induction heads on text** ([`docs/induction/facts.md`](docs/induction/facts.md)). Two-layer attention-only transformers on TinyStories + FineWeb; scheduling the training data a finished teacher's induction circuit depends on accelerates circuit formation in the student, but scoring the data costs more compute than it saves.

**To reproduce:** read [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md) (figure-to-code map, exact commands, seeds, hardware, known gaps). Quick start:

    make setup && make test && make smoke     # install pinned deps, 244 unit tests, ~15 s end-to-end smoke test (CPU or GPU)
    make check                                # documented scripts, configs and files exist
    make figures                              # regenerate report figures from tracked files -> results/repro_figures/
    make replicate-modadd | replicate-temperature-screen | replicate-freq-pilot | replicate-ladder   # full modular-addition replication (GPU)

Requirements: Python 3.12, PyTorch 2.11 (CUDA 12.8 wheel for RTX 50-series), one GPU for retraining (tests and smoke test run on CPU); `requirements-data.txt` only for tokenizing text. Induction-head training was run on a Quadro RTX 6000 (46 GB RAM).
**Status of figure reproduction:** paper Figs. 1, 2, 4 regenerate from a fresh clone; Figs. 3, 5, 6, 7 are tracked only as rendered files because their input data was never committed (remedy in `REPRODUCIBILITY.md`, "Known gaps").

**Modular-addition setup details.** `(a + b) mod 113` (the Nanda et al. 2023 grokking setup). One-layer transformers without LayerNorm or biases: teachers d_model 128 / d_mlp 512, students 64 / 256, 4 heads. Full-batch AdamW (lr 1e-3, weight decay 1.0), 30/10/60 train/val/test split, up to 30,000 steps, single RTX 5090. Setup differences from the reference are in [`docs/reference_setup.md`](docs/reference_setup.md).

| Phase | Goal | Status |
|---|---|---|
| 1. Training dynamics | Teachers plus 30 paired supervised/KD students | Complete ([summary](PHASE1_SUMMARY.md)) |
| 2. Developmental interpretability | Fourier circuit measures, ablations, KD vs supervised development | Complete ([report](docs/phase2/phase2_report.md)) |
| 3A. Causal experiments | Which part of KD's benefit comes from teacher frequency content vs target softness? | Exploratory runs done ([pilot](docs/phase3a/pilot_report.md), [temperature study](docs/phase3a/step2_report.md)); no large-scale confirmatory experiment yet |
| Intervention | Teacher-frequency-guided KD: auxiliary key-frequency alignment loss vs temperature-tuned KD and a random-frequency control | Pilot done, negative ([report](docs/phase3e/frequency_kd_report.md)); no confirmatory run |
| Final | Baseline ladder on the 25 out-of-pilot pairs, mechanistic analysis of fast KD students, end-to-end compute accounting | Complete ([tables](docs/final/ladder_summary.md), [circuit analysis](docs/final/mech_summary.md)) |

## Findings: modular addition
Three findings, in decreasing order of strength. Details and every table are in [`docs/final/`](docs/final/).

**1. Standard KD transfers teacher-aligned Fourier structure (robust: 30 pairs, three teachers).**
- *Phase 1:* KD reached 95% validation accuracy in 29/30 runs versus 23/30 supervised. Marginal student FLOPs were about 22% lower under the 30,000-step cap (original T = 2 KD; teacher cost excluded).
- *Phase 2:* KD students' key Fourier frequencies overlap their teacher's far more than supervised students' do, and they depend on them causally in the embedding. Across the 25 out-of-pilot pairs the median fraction of the teacher's key set recovered is 1.00 (T=2 KD), 1.00 (teacher-only softened KD), 0.75 (T=8 KD) and 0.25 (supervised). This is frequency alignment, not demonstrated transfer of the full circuit (heads, neurons and attention patterns were not compared).

**2. Softened teacher targets dramatically improve training efficiency (confirmed on the 25 pairs not used in any pilot; three teacher/split configurations; same inits, split, optimizer and convergence definition).**

| 25 out-of-pilot pairs | converged | mean steps to sustained 95% val acc [95% CI] | student FLOPs | clean wall-clock |
|---|---|---|---|---|
| supervised | 20/25 | 19,274 [16,288, 22,180] | 6.9e13 | 35.7 s |
| KD T=2 (original) | 25/25 | 13,992 [12,352, 15,666] | 5.0e13 | 28.2 s |
| KD T=8 | 25/25 | 1,232 [901, 1,645] | 4.4e12 | 2.5 s |
| teacher-only softened KD (T_t=16, T_s=2) | 25/25 | 415 [386, 444] | 1.5e12 | 0.84 s |

- Steps are restricted means (non-converged runs charged 30,000). Relative to supervised, T=8 needs 94% fewer steps [91%, 95%] and teacher-only softening 98% [97%, 98%]; T=2 KD only 27% [13%, 39%]. Teacher-only softening is a further 66% [54%, 74%] below T=8. Every comparison goes the same way in all three configurations, and T=8 and teacher-only are faster than supervised in 25/25 pairs.
- Intervals are a stratified paired bootstrap over pairs *given* the three teachers; three teachers cannot estimate teacher-to-teacher variance (T=8 mean steps differ by 2x across configurations: 1,511 / 1,439 / 747 for A / B / C). Gaps below the 450-step numerical noise floor are not interpreted; teacher-only vs T=8 exceeds it in 10/25 pairs and is never slower.
- The five pilot pairs are reported separately (supervised 18,170, T=2 18,040, T=8 855, teacher-only 460 mean steps) and agree with the 25-pair results. Temperature is a discovered confound and a baseline, not a contribution, and no novelty is claimed for soft targets. T and T_t were screened on the pilot pairs only, not tuned further.

**3. Emphasizing already-dominant teacher Fourier components does not improve on tuned KD in our pilot (controlled negative result, five pilot pairs, exploratory).** Adding an auxiliary key-frequency alignment loss (which is projected logit matching on the teacher's key subspace) to T=8 KD was slower than T=8 at every lambda (mean 1,015 steps at lambda = 100 versus 855), slower than teacher-only softening (460), and was beaten by a gradient-matched random-frequency control (635). It was **not confirmed or tested on the 25 unused pairs** and does not show that interpretability-guided distillation cannot work: it covers one loss, one task, one temperature, five pairs and untuned lambda. [Report](docs/phase3e/frequency_kd_report.md).

**Mechanism of fast KD (descriptive; 3 representative pairs plus a 25-pair breadth check; [`docs/final/mech_summary.md`](docs/final/mech_summary.md)).** Fast students are not just the slow circuit developed sooner. All 12 representative students are Fourier-structured and causally dependent on their key frequencies (removing them from W_E drops validation accuracy to <= 0.025; removing equal-size random sets leaves 1.000). But in supervised and T=2 students Fourier dominance of the logits arrives *with* generalization (median step ratio 1.02 and 1.03; Spearman 1.00 and 0.96), whereas in T=8 and teacher-only students it comes first (0.25 and 0.44 of the generalization step; dominance precedes it by more than 100 steps in 24/25 and 22/25 pairs; Spearman -0.02 and 0.00). Key structure is detected within about 110-150 steps, and generalization follows once the remaining non-key logit components are removed. Weight norm at generalization is similar to supervised, but no later norm-reduction phase appears in the short early-stopped runs. Dense re-runs reproduce the original convergence steps (largest difference 425 steps).


## Findings: induction heads (text prediction)
Details, per-seed tables and caveats: [`docs/induction/facts.md`](docs/induction/facts.md). Teacher: 2-layer attention-only, d_model 512, 32,768-token vocabulary, TinyStories + FineWeb (induction heads did not form on TinyStories alone). Students: d_model 256, 2-3 seeds per arm.
- *Circuit importance vs formation importance:* a passage's reliance on the finished circuit correlates moderately with its contribution to the circuit's formation (Spearman 0.47 on 256 web passages; 0.23 on TinyStories), growing as the circuit matures.
- *Scheduling:* half of every batch from the top-10% most circuit-important of 200,000 scored passages until the student forms an induction head (prefix matching >= 0.3). Earlier formation in tokens (CE + schedule: 44% fewer steps, 17% on seeds where CE formed it; KD + schedule slightly earlier than KD), no final validation-loss difference, held-out transfer (Wikipedia, books, arXiv, code) at least matching CE; KD is much better than CE on transfer.
- *Cost:* scoring 200,000 passages took about 8.2e15 FLOPs, more than the student needs to form the circuit, so the schedule loses on compute. A cheaper scoring method (estimate only, not run) would cut this about 5x (paper Fig. 7).
- *Limits:* 2-3 seeds per arm, one teacher, one data mix, no significance tests (see the `facts.md` caveats).

## Compute accounting (end to end)
Teacher training costs 4.18e14 FLOPs (73 s) for the full 30,000-step budget (1.0e14 / 0.8e14 / 0.7e14 to the teacher's own convergence for A / B / C), plus 4.6e9 FLOPs for the cached logits. Break-even number of students against supervised training (teacher charged at the full budget; per configuration A / B / C): T=2 KD 12.9 / 21.5 / 85.4, T=8 KD 5.3 / 5.7 / 10.3, teacher-only 5.0 / 5.4 / 9.9 (about 1.1-1.7 if the teacher is stopped at its own convergence). For ten students the total cost relative to supervised is 1.42x (T=2), 0.73x (T=8) and 0.68x (teacher-only); for one student about 6.7x, because the teacher dominates. Frequency-guided KD (pilot only): +2.1e10 FLOPs one-off identification per teacher, +0.6% FLOPs and +6.3% clean wall-clock per step, 3.65e12 student FLOPs versus 3.06e12 for T=8 on the same five pairs, break-even 6.8 versus 6.7 students, so it gives no end-to-end gain. Interpretability analysis (Fourier identification) is negligible next to the teacher.

## Direction
The project is a narrow systems study on modular addition. Further interventions are out of scope. The open question for follow-up is whether the softened-target speedup and the changed circuit-formation order hold on other teachers, tasks and seeds beyond three teachers. Open methodological concerns are listed in [`PROGRESS.md`](PROGRESS.md).

## Setup
    make setup            # python3 -m venv .venv && pip install -r requirements.txt  (torch is the CUDA 12.8 wheel; edit for CPU-only)
    make test             # 244 tests, no GPU or results/ needed

## Repository layout
`src/` model, training (`train.py`: modular addition, `seq_train.py`: induction heads), KD and frequency losses, analysis (`src/analysis/`) · `scripts/` experiment, analysis, export and plotting entry points · `configs/` run configs (`teacher.yaml`, `student_*.yaml`: modular addition; `text_*.yaml`, `seq_*.yaml`: induction heads) · `tests/` · `docs/` tracked results, reports and figures (`docs/final/` final tables and figures, `docs/induction/` induction-head notes) · `results/` untracked run outputs, checkpoints, logs · `Makefile`, `REPRODUCIBILITY.md`.


## Reproducing the experiments
Full command lists, seeds and the figure-to-code map are in [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md); the modular-addition commands below are what `make replicate-*` wraps, the induction-head pipeline (tokenization, teacher/student training, scoring, attribution, transfer evaluation) is listed there.
Run directories hold `split.npz`, `init.pt`, `run_info.json` (config, versions, seed), `metrics.jsonl/.csv`, `summary.json` and checkpoints. `results/` is
gitignored; small summaries and figures are tracked under `docs/`.

    # Phase 1
    .venv/bin/python scripts/run_teacher.py configs/teacher.yaml                    # teacher (override keys: train.steps=2000 train.run_dir=...)
    .venv/bin/python scripts/run_students.py                                        # one supervised/KD pair
    .venv/bin/python scripts/run_seeds.py [--root R --teacher-dir D --split-seed N] # paired seeds; then aggregate_seeds.py / aggregate_configs.py
    # Phase 2
    ./scripts/run_all_pair_analyses.sh && .venv/bin/python scripts/aggregate_phase2.py
    # Phase 3A pilot
    .venv/bin/python scripts/build_teacher_targets.py A:100 ...                     # frozen filtered teacher targets
    .venv/bin/python scripts/run_phase3a_pilot.py && .venv/bin/python scripts/analyze_phase3a.py
    # Final evaluation (baseline ladder on the 25 out-of-pilot pairs, systems accounting, circuit analysis)
    .venv/bin/python scripts/run_ladder.py && .venv/bin/python scripts/bench_ladder.py && .venv/bin/python scripts/analyze_ladder.py
    .venv/bin/python scripts/run_ladder_dense.py --all && .venv/bin/python scripts/analyze_fast_students.py && .venv/bin/python scripts/analyze_fast_students.py --all && .venv/bin/python scripts/analyze_fast_students.py --summarize
    ./scripts/export_final_results.sh                                                # -> docs/final/
    .venv/bin/python scripts/plot_report_figures.py                                  # -> docs/final/figures/*.png
    # Phase 3A steps 1-2 (audit, temperature study)
    .venv/bin/python scripts/audit_kd_pipelines.py && .venv/bin/python scripts/run_audit_repro.py && .venv/bin/python scripts/report_audit.py
    .venv/bin/python scripts/step2_prepare.py && .venv/bin/python scripts/run_phase3a_step2.py && .venv/bin/python scripts/analyze_phase3a_step2.py

## Documentation
- Reports: [`PHASE1_SUMMARY.md`](PHASE1_SUMMARY.md) · [`docs/phase2/phase2_report.md`](docs/phase2/phase2_report.md) · [`docs/phase3a/pilot_report.md`](docs/phase3a/pilot_report.md) · [`docs/phase3a/step2_report.md`](docs/phase3a/step2_report.md) · [`docs/phase3a/audit/kd_pipeline_audit.md`](docs/phase3a/audit/kd_pipeline_audit.md) · [`docs/phase3e/frequency_kd_report.md`](docs/phase3e/frequency_kd_report.md) · [`docs/phase3d/feasibility_report.md`](docs/phase3d/feasibility_report.md) (exploratory: circuit-importance data selection)
- Report figures (PNG, `python scripts/plot_report_figures.py`, drawn from tracked files only): [`docs/final/figures/`](docs/final/figures/) — Fourier identification and ablation, circuit transfer, training efficiency, frequency-guided pilot, circuit-development timing
- Final evaluation: [`docs/final/ladder_summary.md`](docs/final/ladder_summary.md) (baseline ladder, accounting, per-pair steps in the JSON) · [`docs/final/mech_summary.md`](docs/final/mech_summary.md) (circuit analysis) · run logs and clean benchmark alongside
- Protocols: [`docs/phase2/analysis_protocol.md`](docs/phase2/analysis_protocol.md) (frozen) · [`docs/phase3a/pilot_protocol.md`](docs/phase3a/pilot_protocol.md) (with dated amendments)
- Supporting: [`docs/phase2/reference_methodology.md`](docs/phase2/reference_methodology.md) · [`docs/reference_setup.md`](docs/reference_setup.md) (comparison with the reference grokking setup) · [`docs/phase3a/target_diagnostics.md`](docs/phase3a/target_diagnostics.md) · tables and figures in `docs/phase1/`, `docs/phase2/`, `docs/phase3a/`
- Running log: [`PROGRESS.md`](PROGRESS.md)
