# Reproduction entry points. See REPRODUCIBILITY.md for what each level does and which paper figure it produces.
#   make setup      create .venv and install pinned dependencies           (level 0)
#   make test       unit tests (CPU or GPU)                                  (level 0)
#   make smoke      ~15 s end-to-end pipeline smoke test, both tracks        (level 1)
#   make check      verify that documented scripts, configs and files exist       (level 1)
#   make figures    regenerate report figures from tracked results           (level 2)
#   make replicate-* retrain from scratch (GPU, minutes to hours; see REPRODUCIBILITY.md) (level 3)
PY ?= .venv/bin/python
FIG ?= results/repro_figures
IND ?= docs/induction/data

.PHONY: setup test smoke check figures figures-modadd figures-induction replicate-modadd replicate-temperature-screen replicate-ladder replicate-freq-pilot replicate-induction-data replicate-induction-text help

help:
	@sed -n '2,8p' Makefile

setup:
	python3 -m venv .venv
	.venv/bin/pip install -r requirements.txt
	@echo "tokenizing text for the induction experiments also needs: .venv/bin/pip install -r requirements-data.txt"

test:
	$(PY) -m pytest -q

smoke:
	PYTHON=$(PY) scripts/smoke_test.sh

check:
	$(PY) scripts/check_repo.py

# --- level 2: figures from tracked files (written to $(FIG), the committed copies in docs/final/ are not touched) ---
figures: figures-modadd figures-induction

figures-modadd:
	mkdir -p $(FIG)/modadd
	$(PY) scripts/plot_report_figures.py $(FIG)/modadd         # paper Fig. 1 and Fig. 4 (+ three extra figures)

figures-induction:
	mkdir -p $(FIG)/induction
	$(PY) scripts/plot_induction_diagram.py $(FIG)/induction   # paper Fig. 2 (schematic, needs no data)
	@if [ -f $(IND)/attribution_mix.npz ] && [ -f $(IND)/transfer_eval.jsonl ]; then \
	  $(PY) scripts/plot_attribution_windows.py $(IND)/attribution_mix.npz --out $(FIG)/induction/attribution_windows.pdf && \
	  $(PY) scripts/plot_students_report.py --root $(IND) --out-dir $(FIG)/induction && \
	  $(PY) scripts/plot_students_report.py --root $(IND) --out-dir $(FIG)/induction --full && \
	  $(PY) scripts/plot_transfer_report.py $(IND)/transfer_eval.jsonl --out $(FIG)/induction/transfer_report.pdf ; \
	else \
	  echo "SKIPPED paper Figs 3, 5, 6, 7: their input data is not in the repository ($(IND) is empty)."; \
	  echo "  The runs live outside git; see REPRODUCIBILITY.md (Known gaps) and scripts/export_induction_results.sh."; \
	fi

# --- level 3: full replication (retrains models; GPU; see REPRODUCIBILITY.md) ---
replicate-modadd:           # Phases 1-2: teachers A/B/C, 30 paired students (10 seeds each), Fourier/circuit analysis
	$(PY) scripts/run_teacher.py configs/teacher.yaml
	$(PY) scripts/run_teacher.py configs/teacher.yaml model.init_seed=1 train.seed=1 data.split_seed=1 train.run_dir=results/config_B/teacher
	$(PY) scripts/run_teacher.py configs/teacher.yaml model.init_seed=2 train.seed=2 data.split_seed=2 train.run_dir=results/config_C/teacher
	$(PY) scripts/run_seeds.py
	$(PY) scripts/run_seeds.py --root results/config_B/seeds --teacher-dir results/config_B/teacher --split-seed 1
	$(PY) scripts/run_seeds.py --root results/config_C/seeds --teacher-dir results/config_C/teacher --split-seed 2
	PYTHON=$(PY) ./scripts/run_all_pair_analyses.sh && $(PY) scripts/aggregate_phase2.py

replicate-temperature-screen: # Phase 3A pilot + temperature screen: produces the T=8 / teacher-only runs the pilot and ladder reuse
	$(PY) scripts/build_teacher_targets.py A:100 A:104 A:103 B:102 C:105 && $(PY) scripts/run_phase3a_pilot.py
	$(PY) scripts/step2_prepare.py && $(PY) scripts/run_phase3a_step2.py && $(PY) scripts/analyze_phase3a_step2.py

replicate-freq-pilot:       # five-pair frequency-guided KD pilot incl. random-frequency control (paper Fig. 4); needs the screen above
	$(PY) scripts/freq_prepare.py && $(PY) scripts/run_freq_pilot.py --protocol && $(PY) scripts/run_freq_pilot.py && $(PY) scripts/analyze_freq_pilot.py

replicate-ladder:           # baseline ladder (T=8, teacher-only) on the 25 out-of-pilot pairs, accounting, circuit timing
	$(PY) scripts/run_ladder.py && $(PY) scripts/bench_ladder.py && $(PY) scripts/analyze_ladder.py
	$(PY) scripts/run_ladder_dense.py --all && $(PY) scripts/analyze_fast_students.py --all && $(PY) scripts/analyze_fast_students.py --summarize
	./scripts/export_final_results.sh && $(PY) scripts/plot_report_figures.py

replicate-induction-data:   # tokenize + mix + compact vocabulary (needs requirements-data.txt and internet); see REPRODUCIBILITY.md
	@echo "see REPRODUCIBILITY.md, section 'Induction heads'"

replicate-induction-text:   # teacher + student arms, scoring, attribution; see REPRODUCIBILITY.md for the exact commands
	@echo "see REPRODUCIBILITY.md, section 'Induction heads'"
