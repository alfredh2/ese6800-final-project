# Interpretability-Accelerated Knowledge Distillation

## Overview
**Question:** can developmental mechanistic interpretability, i.e. knowing when and how a model's computational circuits form during
training, make knowledge distillation (KD) more compute-efficient? The aim is a training-efficiency gain, not only interpretable features.

**Setting:** small one-layer transformers learning modular addition `(a + b) mod 113` (the Nanda et al. 2023 grokking setup).
A teacher is trained first; supervised and logit-KD students (smaller architecture) are then trained from identical initializations
and splits, and Fourier-based circuit measurements are tracked through saved checkpoints.

**Status:** Phases 1 and 2 are complete; Phase 3A (causal distillation experiments) is ongoing. The research direction is evolving with the
results: the original plan (development-aware circuit alignment, data scheduling, progressive distillation) is still a candidate, but which
intervention to build is being decided by the experiments below.

| Phase | Goal | Status |
|---|---|---|
| 1. Training dynamics | Teacher plus paired supervised/KD students; trajectories and compute | Complete ([summary](PHASE1_SUMMARY.md)) |
| 2. Circuit development | Fourier circuit measures, ablations, KD vs supervised development | Complete ([report](docs/phase2/phase2_report.md)) |
| 3A. Causal distillation experiments | Is the teacher's key-frequency content necessary/sufficient for KD's benefit? | **Ongoing**, pilot done ([pilot report](docs/phase3a/pilot_report.md)) |
| 3B/3C, 4 | Data scheduling, progressive distillation, systems evaluation | Not started; to be motivated by Phase 3A |

## Key findings so far
**Phase 1: training dynamics (30 paired runs, 3 teacher/split configurations).** KD reached 95% validation accuracy in 29/30 runs
versus 23/30 for supervised training and was earlier in 21/30 pairs. Restricted mean student-training FLOPs were about 22% lower under the
30,000-step cap, with a smaller effect in some configurations (11% to 29%). The teacher's own training cost is not included in that figure
and dominates a single student's fully accounted cost. Only three independent teachers/splits, right-censored runs, untuned hyperparameters.

**Phase 2: circuit development.** In all 30 pairs, KD students' key Fourier frequencies overlap their teacher's far more than supervised
students' do, and depend on them in the embedding. The step at which key frequencies carry 90% of logit energy tracks the generalization step
closely (Spearman 0.99) but does not lead it, and KD does not consistently speed up first detection of Fourier structure. This establishes frequency
alignment, not full mechanistic circuit transfer.

**Phase 3A: causal distillation pilot (preliminary).** Five outcome-selected pairs, one run per condition, no replication. At the original
T = 2 the teacher's targets are almost one-hot and standard KD's benefit over supervised training was within numerical noise, so filtering the
teacher's key frequencies could not be assessed there. Full-logit and key-only targets made soft (entropy-matched to the key-removed targets)
reached 95% validation accuracy in roughly 300 to 650 steps in all five pairs, versus thousands of steps or never for standard-calibration
training; soft label-only targets did not reproduce this (1/5 converged), and key-removed targets plateaued below 95%. Not yet replicated
across the 30 pairs or compared against tuned conventional KD.

## Current direction and open questions
The results point from development-aware circuit alignment toward **interpretability-guided distillation target design**, pending the questions below.
1. Is the speedup reproducible with ordinary KD temperature tuning, or does it depend on this particular target-calibration procedure?
2. How much of KD's benefit comes from the teacher's key Fourier components versus target softness, confidence, or gradient scaling?
3. Do the fast-converging students learn the same functional circuits as ordinary KD students?
4. Can this lead to a method that reduces *total* training compute (teacher included), not only student optimization steps?

Development-aware circuit alignment and progressive distillation remain possible future directions; whether to build them depends on these causal
results rather than on the original expectations.

## Setup
    python3 -m venv .venv && .venv/bin/pip install -r requirements.txt   # torch needs a CUDA 12.8 wheel for RTX 50-series
    .venv/bin/python -m pytest -q

## Reproducing the experiments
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

## Documentation
- Reports: [`PHASE1_SUMMARY.md`](PHASE1_SUMMARY.md) · [`docs/phase2/phase2_report.md`](docs/phase2/phase2_report.md) · [`docs/phase3a/pilot_report.md`](docs/phase3a/pilot_report.md)
- Protocols: [`docs/phase2/analysis_protocol.md`](docs/phase2/analysis_protocol.md) (frozen) · [`docs/phase3a/pilot_protocol.md`](docs/phase3a/pilot_protocol.md) (with dated amendments)
- Supporting: [`docs/phase2/reference_methodology.md`](docs/phase2/reference_methodology.md) · [`docs/reference_setup.md`](docs/reference_setup.md) (comparison with the reference grokking setup) · [`docs/phase3a/target_diagnostics.md`](docs/phase3a/target_diagnostics.md) · tables and figures in `docs/phase1/`, `docs/phase2/`, `docs/phase3a/`
- Running log: [`PROGRESS.md`](PROGRESS.md)
