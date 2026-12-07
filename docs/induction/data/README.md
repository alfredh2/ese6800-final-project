# Induction-head result data

Small files exported from the cloud machine's (gitignored) `results/text/` by `scripts/export_induction_results.sh`, so that
the report's Figures 3, 5, 6 and 7 can be regenerated from a fresh clone with `make figures` (output in `results/repro_figures/induction/`).
Context: `REPRODUCIBILITY.md`, sections 3 to 5.

| Path | Contents | Used by |
|---|---|---|
| `stu_{ce,bsched,kd,kdbsched}[_s1,_s2]/` | `metrics.jsonl`, `summary.json`, `run_info.json` of the ten student runs | Figs. 5, 7 |
| `mix_32k_d512/` | `metrics.jsonl`, `run_info.json` of the teacher (no `summary.json`: stopped at step 22,500 of a 100k-step budget) | reference |
| `attribution_mix.npz`, `.json` | per-passage formation importance A and circuit importance `B_all`; per-token `B_l1` and end-of-text mask; 512 passages | Figs. 3, 7 |
| `transfer_eval.jsonl`, `transfer/info.json` | held-out losses (Wikipedia, books, arXiv, code, plus the training mix) and the held-out sources | Fig. 6 |
| `priority_B_l1_summary.json` | settings and cost of the 200,000-window scoring run (8.16e15 FLOPs, 563 s) | text |

Checkpoints, token arrays and the full 200,000-window score array are not exported.

## Status of the open items
- [x] Export the figure data and regenerate Figs. 3, 5, 6, 7 (pixel-identical to `docs/final/`).
- [x] Logged scoring cost: 8.16e15 FLOPs.
- [x] `mix_replay` command and `_s1` / `_s2` seed overrides: `REPRODUCIBILITY.md`, section 4.
- [x] KD + schedule "18% fewer steps": first step held at >= 0.3 for 5 evaluations (`REPRODUCIBILITY.md`, section 5, item 4).
- [ ] Exact FineWeb arguments for the 889M-token mix (`tokenize_text.py --max-train/--max-val`, `mix_text.py --max-tokens`): in the corpus
      `info.json` files on the cloud machine, not exported.
- [x] Wall-clock of teacher and student training: `REPRODUCIBILITY.md`, section 4.
