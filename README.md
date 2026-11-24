# Interpretability-Accelerated Knowledge Distillation

## Overview
**Question:** how does knowledge distillation (KD) affect the development and transfer of generalizable computational circuits, and can that
understanding yield one intervention that makes training more compute-efficient?

**Scope:** synthetic modular addition `(a + b) mod 113` only (the Nanda et al. 2023 grokking setup). One-layer transformers without LayerNorm or
biases: teachers d_model 128 / d_mlp 512, students 64 / 256, 4 heads. Full-batch AdamW (lr 1e-3, weight decay 1.0), 30/10/60 train/val/test split,
up to 30,000 steps, single RTX 5090. Linguistic tasks, multiple intervention families and progressive distillation are out of scope for the core
project (possible future work). Setup differences from the reference are in [`docs/reference_setup.md`](docs/reference_setup.md).

| Phase | Goal | Status |
|---|---|---|
| 1. Training dynamics | Teachers plus 30 paired supervised/KD students | Complete ([summary](PHASE1_SUMMARY.md)) |
| 2. Developmental interpretability | Fourier circuit measures, ablations, KD vs supervised development | Complete ([report](docs/phase2/phase2_report.md)) |
| 3A. Causal experiments | Which part of KD's benefit comes from teacher frequency content vs target softness? | Exploratory runs done ([pilot](docs/phase3a/pilot_report.md), [temperature study](docs/phase3a/step2_report.md)); no large-scale confirmatory experiment yet |
| Intervention | Teacher-frequency-guided KD: auxiliary key-frequency alignment loss vs temperature-tuned KD and a random-frequency control | Pilot done, negative ([report](docs/phase3e/frequency_kd_report.md)); no confirmatory run |
| Final | Evaluate against strong baselines, including temperature-tuned KD, with full compute accounting | Not started |

## Findings
**Robust (30 paired runs, three teacher/split configurations).**
- *Phase 1:* KD reached 95% validation accuracy in 29/30 runs versus 23/30 supervised, and was earlier in 21/30 pairs. Marginal student-training FLOPs
  were about 22% lower (restricted mean under the 30,000-step cap; 11% to 29% by configuration). This uses the original T = 2 KD and excludes the
  teacher's cost, which dominates a single student's fully accounted cost (break-even roughly 7 students). Caveats: three independent teachers,
  right-censored runs, untuned hyperparameters.
- *Phase 2:* KD students' key Fourier frequencies overlap their teacher's far more than supervised students' do, and they depend on them in the
  embedding (all 30 pairs). Key-frequency dominance of the logits tracks the generalization step (Spearman 0.99) but does not lead it, and KD does not
  consistently speed up first detection of Fourier structure. This is frequency alignment, not demonstrated full circuit transfer.

**Exploratory (five outcome-selected pilot pairs, single runs, not confirmed on the 30).**
- *Phase 3A:* at T = 2 the teacher's targets are nearly one-hot, and the benefit of standard KD there is comparable to a numerical noise floor
  (the KD pipeline audit found tiny float32 differences shift convergence by thousands of steps; no bug).
- Target softness has a much larger effect than expected. Conventional KD with higher temperature (T = 8 to 16) reached 95% in roughly 850 to
  1,200 steps in 5/5 pairs. Teacher-only softening was about 1.8x faster (roughly 475 to 525 steps). Label smoothing at matched entropy did not
  reproduce it (1/5), so the teacher's structured soft probabilities matter. KD-gradient scale did not explain it.
- Teacher key frequencies carry the label signal in these targets, so their necessity cannot be separated from label structure. Removing them left
  students below 95%.

Temperature is a discovered confound and a baseline to beat, not a contribution of this project, and no novelty claim is made for soft targets.

## Direction
The chosen intervention (teacher-frequency-guided KD) showed no advantage over temperature-tuned KD in a five-pair pilot (exploratory); the final evaluation should be of the baseline ladder, evaluated against supervised training and strong temperature-tuned KD (including
teacher-only softening), with paired multi-seed comparisons and full compute accounting (teacher inference, interpretability analysis, student
training). Development-aware circuit scheduling remains a possible future direction.
Open methodological concerns are listed in [`PROGRESS.md`](PROGRESS.md).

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
    # Phase 3A steps 1-2 (audit, temperature study)
    .venv/bin/python scripts/audit_kd_pipelines.py && .venv/bin/python scripts/run_audit_repro.py && .venv/bin/python scripts/report_audit.py
    .venv/bin/python scripts/step2_prepare.py && .venv/bin/python scripts/run_phase3a_step2.py && .venv/bin/python scripts/analyze_phase3a_step2.py

## Documentation
- Reports: [`PHASE1_SUMMARY.md`](PHASE1_SUMMARY.md) · [`docs/phase2/phase2_report.md`](docs/phase2/phase2_report.md) · [`docs/phase3a/pilot_report.md`](docs/phase3a/pilot_report.md) · [`docs/phase3a/step2_report.md`](docs/phase3a/step2_report.md) · [`docs/phase3a/audit/kd_pipeline_audit.md`](docs/phase3a/audit/kd_pipeline_audit.md) · [`docs/phase3e/frequency_kd_report.md`](docs/phase3e/frequency_kd_report.md) · [`docs/phase3d/feasibility_report.md`](docs/phase3d/feasibility_report.md) (exploratory: circuit-importance data selection)
- Protocols: [`docs/phase2/analysis_protocol.md`](docs/phase2/analysis_protocol.md) (frozen) · [`docs/phase3a/pilot_protocol.md`](docs/phase3a/pilot_protocol.md) (with dated amendments)
- Supporting: [`docs/phase2/reference_methodology.md`](docs/phase2/reference_methodology.md) · [`docs/reference_setup.md`](docs/reference_setup.md) (comparison with the reference grokking setup) · [`docs/phase3a/target_diagnostics.md`](docs/phase3a/target_diagnostics.md) · tables and figures in `docs/phase1/`, `docs/phase2/`, `docs/phase3a/`
- Running log: [`PROGRESS.md`](PROGRESS.md)
