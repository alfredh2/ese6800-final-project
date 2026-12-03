# Induction-head reproducibility: open items for Mark

The report's Figures 3, 5, 6 and 7 are drawn from files produced on the cloud machine that trained the induction-head
models. They were never committed (`results/` is gitignored); only rendered figures are tracked
(`docs/final/attribution_windows.*`, `students_main*.*`, `transfer_report.*`, `bsched_cheap.*`).
Context: `REPRODUCIBILITY.md`, sections 3 to 5. Check each box when done.

## 1. Commit the figure data (blocks Figs. 3, 5, 6, 7)
- [ ] On the machine that holds `results/text/`, run `scripts/export_induction_results.sh` (it lists any missing file and exits non-zero).
      It copies, for the 10 student runs and the teacher (`mix_32k_d512`): `metrics.jsonl`, `summary.json`, `run_info.json`; plus
      `attribution_mix.npz/.json`, `transfer_eval.jsonl`, `transfer/info.json`, and `priority_B_l1_summary.json` (cost and settings of the
      200,000-window scoring run). The script was only tested on synthetic input; fix it if a file name differs.
- [ ] `git add docs/induction/data && git commit` (expected size: a few MB; check with `du -sh`).
- [ ] Run `make figures` from a clean clone. Expected: it writes `attribution_windows`, `students_main`, `students_main_mean`, `students_main_full`,
      `students_main_mean_full`, `bsched_cheap`, `transfer_report` into `results/repro_figures/induction/`. Compare with the tracked files in
      `docs/final/`. If the Makefile call is wrong for your data (e.g. `plot_students_report.py` also writes `bsched_cheap`), fix the Makefile.
- [ ] Confirm the 8.2e15 FLOPs in `priority_B_l1_summary.json` (`flops`); `REPRODUCIBILITY.md` currently only has an analytic recomputation (8.16e15).

## 2. Record details that are missing from tracked files
- [ ] Exact FineWeb arguments for the reported 889M-token TinyStories + FineWeb mix (`tokenize_text.py --max-train/--max-val`, `mix_text.py --max-tokens`);
      `REPRODUCIBILITY.md` uses the docstring example, which may not match.
- [ ] Command used to create `mix_replay` (replay of the teacher with dense optimizer checkpoints) and `mix_replay_early`; needed for `circuit_attribution.py --opt-run`.
- [ ] Overrides used for the `_s1` / `_s2` seed runs (`model.init_seed`, `train.data_seed`, any `train.run_dir`); they are in each `run_info.json`, but write them in `REPRODUCIBILITY.md`.
- [ ] Wall-clock of teacher training (22,500 steps) and of one student run, if logged (`summary.json` `elapsed_s`), for the runtime table.
- [ ] Hardware actually used for each stage and peak memory, if known (paper: Quadro RTX 6000, 14 vCPU, 46 GB RAM).

## 3. Resolve the paper-vs-notes discrepancy
- [ ] Paper: KD + schedule formed an induction head in 18% fewer steps than KD. `docs/induction/facts.md`: KD 6,100 / 3,600 steps, KD + schedule 3,600 / 2,800,
      i.e. about 34% fewer on the means (41% and 22% per seed). Recompute from the exported `metrics.jsonl` (first step with `max_induction_l1plus` >= 0.3) and fix the paper or the notes.
- [ ] Paper Fig. 4 shows four methods; the repo's `docs/final/figures/fig4_*.png` also has a standard-CE bar and legend. Decide which version goes in the report (the modular-addition
      track's figure, not induction heads).

## 4. Optional
- [ ] Re-run `scripts/smoke_test.sh` on the cloud machine, and one short text-pipeline check (e.g. `tokenize_text.py --max-train 20000 --max-val 2000` then a few training steps) to confirm the data steps run end to end.
