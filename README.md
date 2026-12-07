# Interpretability-Accelerated Knowledge Distillation

Code for the ESE 6800 (Fall 2026) final project report by Mark Hellwig and Alfred Hofmann.
**Can knowing how and when a circuit forms make training cheaper?**

We ran experiments on two different tasks:

- **Modular addition** (`modular_addition/`). One-layer transformers on (a + b) mod 113. We find that knowledge distillation (KD)
  transfers the teacher's key Fourier frequencies. Our intervention, an auxiliary loss on those frequencies, does not beat
  temperature-tuned KD.
- **Induction heads** (`induction_heads/`). Two-layer attention-only transformers on TinyStories + FineWeb. We find that a data
  schedule built from a finished teacher's induction circuit makes the student form the circuit in fewer tokens. However, scoring
  the data costs more compute than the schedule saves.

## Setup

```
pip install -r requirements.txt          # Python 3.12; PyTorch 2.11 (CUDA 12.8 wheel; see the file for CPU-only)
pip install -r requirements-data.txt     # only to download and tokenize the induction-head corpora
python -m pytest -q                      # smoke test of both pipelines on CPU, no downloads (~2 min)
```

## Reproducing the report

**Regenerate figures and numbers from the run data saved in the repo** (seconds, CPU). Writes `figures/` and prints the numbers quoted in
the report:

```
python modular_addition/figures.py
python induction_heads/figures.py
```

**Run everything from scratch** (GPU). Each `run.py` runs every step with the seeds we used. It skips finished steps, so an
interrupted run continues where it stopped. Outputs go to `results/`, which git ignores.

```
python modular_addition/run.py     # ~1.5 h of training on one RTX 5090
python induction_heads/run.py      # ~13 h of training on one Quadro RTX 6000, plus evaluation; 5.5 GB of corpora
```

Seeds (the defaults of `run.py`; the arguments accept other seeds):

| | seeds |
|---|---|
| modular addition | teachers 0, 1, 2 (initialization = data split = seed); students 100-109 for each teacher, supervised and KD (T = 2); frequency-loss pairs (teacher:student) 0:100, 0:104, 0:103, 1:102, 2:105 |
| induction heads | teacher 0 (initialization seed 1000); CE and CE + schedule students 0, 1, 2; KD and KD + schedule students 0, 1 |

Each step can also be run on its own. The docstring of each script explains its arguments.

| step | modular addition | induction heads |
|---|---|---|
| data | built in (all 12,769 pairs) | `prep_data.py`: TinyStories, FineWeb, the mix on a 32,768-token vocabulary, held-out domains |
| train a teacher | `train.py --role teacher --seed S --out DIR` | `train.py --role teacher --seed S --out DIR` |
| train a student | `train.py --role student --seed S --split_seed T` (supervised) or `--teacher_model DIR` (KD), plus `--temperature`, `--teacher_temperature`, `--freq_loss key\|random` | `train.py --role student --seed S [--teacher_model DIR] [--schedule SCORES]` |
| interpretability | in `analyze.py` | `score_passages.py`: circuit importance of training passages (the schedule's input), or with `--formation`, formation vs circuit importance (Fig. 3) |
| evaluation | `analyze.py` | `evaluate.py`: loss on held-out domains (Fig. 6) |
| figures and numbers | `figures.py` | `figures.py` |

Hyperparameters are in `*/configs/{teacher,student}.yaml`. Every run directory records its full config, seeds and library
versions in `run_info.json`, training curves in `metrics.jsonl`, and costs in `summary.json`.

## Where each result comes from

| report | content | script | output |
|---|---|---|---|
| Fig. 1 | Teacher Fourier frequencies (5, 8, 44, 50); accuracy 100% to 2.2% with the key frequencies removed | `modular_addition/analyze.py`, `figures.py` | `figures/fig1_fourier_circuits` |
| §3.1 | Recall of teacher frequencies: 0.78-0.95 for KD vs 0.17-0.25 for supervised students; KD has higher excess recall in 30/30 pairs; key frequencies hold 98-99% of teacher logit energy | `modular_addition/analyze.py` | printed |
| Fig. 4 | Student FLOPs to 95% validation accuracy; key-frequency loss +19% FLOPs, +26% wall-clock vs KD T = 8 | `modular_addition/analyze.py`, `figures.py` | `figures/fig4_frequency_kd` |
| Fig. 2 | Induction-head schematic | `induction_heads/figures.py` | `figures/fig2_induction_head` |
| Fig. 3 | Formation vs circuit importance of web passages (ρ = 0.47) | `induction_heads/score_passages.py --formation`, `figures.py` | `figures/fig3_attribution` |
| Fig. 5, §3.2 | Prefix matching and validation loss vs tokens and compute; 44% / 17% / 18% fewer steps to an induction head; scoring costs 8.2e15 FLOPs | `induction_heads/train.py`, `score_passages.py`, `figures.py` | `figures/fig5_students` |
| Fig. 6 | Share of the CE-to-teacher loss gap closed on the training mix and held-out domains | `induction_heads/evaluate.py`, `figures.py` | `figures/fig6_heldout` |
| Fig. 7 | Compute curves with a cheaper scoring method (an estimate, not an experiment) | `induction_heads/figures.py` | `figures/fig7_cheaper_scoring` |

The tracked run data are in `modular_addition/report_data/` and `induction_heads/report_data/`. They hold the small
outputs of our runs (metrics, summaries, configs, analysis results); checkpoints and corpora are not tracked. Running
`figures.py` on them reproduces the committed figures pixel for pixel.

Notes:
- "Formed an induction head" means a layer-1 prefix-matching score ≥ 0.3. The 44% and 17% use the first evaluation that
  reaches 0.3; the CE seed that never forms a head is charged its 20,000 steps. The KD + schedule figure (18%) uses the
  first evaluation from which the score stays ≥ 0.3 for 5 evaluations, because the score dips when the schedule stops;
  on first crossings that comparison is 34%. `induction_heads/figures.py` prints both.
- Modular-addition wall-clock is steps to convergence × time per step. `analyze.py` measures the time per step
  separately with nothing else on the GPU, because the training runs were timed while sharing it.
- Training uses fixed seeds, but CUDA kernels are not bit-deterministic. A rerun matches to within run-to-run noise
  (for modular addition up to ~450 steps to convergence), not bit for bit. The Hugging Face dataset revisions are not
  pinned; `prep_data.py` streams them in stored order, so the same documents are selected while the datasets are
  unchanged.
- Hardware: we ran modular addition on one NVIDIA RTX 5090. Induction heads on one Quadro RTX 6000 (14 vCPUs, 46 GB RAM).
  Measured there: teacher 1.2 h, CE students 0.8 h each, KD students 1.8 h each (live teacher), passage scoring 10 min.

## Layout

```
modular_addition/   run.py, train.py, analyze.py, figures.py, configs/, report_data/
induction_heads/    run.py, prep_data.py, train.py, score_passages.py, evaluate.py, figures.py, configs/, report_data/
src/                models, training loops, losses, data, analysis (Fourier circuits, induction progress measures,
                    circuit and formation importance)
figures/            the report figures
tests/test_smoke.py end-to-end smoke test of both pipelines
```
