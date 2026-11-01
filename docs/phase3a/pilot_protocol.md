# Phase 3A pilot protocol: is the teacher's key-frequency content necessary or sufficient for KD's benefit?

Written and committed **before any Phase 3A student was trained** (and before the target diagnostics were viewed). The frozen Phase 2 protocol (`docs/phase2/analysis_protocol.md`, hash `1f88e514aece`) is not changed; Phase 3A uses it only to define each teacher's key-frequency set (reference MLP-activation rule on the teacher's final checkpoint, grid-wide projection of final logits).

## Pilot pairs (documented selection criteria)
The five pairs analysed in Phase 2 Step 4, which were chosen from **Phase 1 convergence outcomes only** (no Phase 3 result existed):
| pair | criterion |
|---|---|
| A/100 | supervised fails to reach sustained 95% val accuracy in 30,000 steps, KD succeeds |
| A/104 | both converge, KD substantially earlier (16,000 vs 9,750 steps) |
| A/103 | both converge, supervised faster (8,250 vs 17,500) |
| C/105 | configuration C representative, chosen by the pre-fixed median-difference rule (`docs/phase2/pair_selection_C.json`) |
| B/102 | neither reaches 95% (hard case; KD reaches higher val accuracy) |
Each uses its configuration's teacher (A, B, C) and key set (A {5,8,44,50}, B {11,16,26}, C {5,10,14,53}), the pair's saved student initialization (`init.pt`), the configuration's dataset split, AdamW lr 1e-3, weight decay 1.0, full batch, 30,000 steps, α = 0.5, T = 2 (no tuning). Teacher B and C are not used for A pairs.

## Conditions per pair
Reused (identical configuration, not rerun): **supervised CE** and **standard KD** (`results/seeds`, `results/config_{B,C}/seeds`). New, all KD with the same loss and the same cached-target mechanism (targets are fixed logits for the training rows, computed once):
1. `full_grid` — full teacher logits obtained through the same grid-based pipeline as the filtered variants (pipeline control; should reproduce standard KD up to floating-point noise, which defines this pilot's numerical noise floor).
2. `key_only` — B + K (key cos/sin(a+b) components plus the per-class constant term).
3. `key_removed` — L − K (key components removed, all else and the constant term kept).
4. `rand_removed` — L − K_rand, K_rand = same projection for an equal-size set of random non-key frequencies (seeded per pair; necessity control).
5. `rand_only` — B + K_rand (sufficiency control).
6. `scaled_to_key_removed` / 7. `scaled_to_key_only` — full logits multiplied by a scalar chosen so the mean soft-target entropy (T = 2, over training rows) equals that of the matched variant (calibration control: full information, different confidence).
Decomposition L = B + K + R (B per-class grid mean, K key components, R rest); key_only + key_removed − B = L exactly. The projection integrates the teacher's logits over the full input grid (label-free, as in Phase 2); students only ever receive the training rows of the targets; no test labels or tuning on held-out data are involved. This uses teacher outputs at held-out inputs through the projection, which standard KD does not; the full-logit variants are unaffected.

## Measurements
Steps to sustained 95% validation accuracy (5 consecutive evals; non-converged flagged, truncated at 30,000 for paired differences), convergence within budget, final validation accuracy, validation accuracy vs cumulative student FLOPs, wall-clock training time, fully accounted cost (teacher training 4.18e14 FLOPs + target construction + student training), and at the final checkpoint the student's own key frequencies (reference rule), recall of the teacher's key set, excess recall (recall − |S|/56), effective number of embedding frequencies, and key-logit-energy share. Test data are not used.

## Pre-stated reading rules (descriptive; 5 pairs, deterministic runs, no significance claims)
Let T_v be the truncated convergence step. Standard-KD benefit B = mean over pairs of (T_supervised − T_full_grid). Retained fraction of variant v: R_v = mean(T_supervised − T_v) / B.
- `key_removed` with R < 0.5 → teacher key frequencies may be *necessary* for the benefit; R ≥ 0.75 → frequency inheritance is not the mechanism of the advantage in this setting.
- `key_only` with R ≥ 0.75 → key-frequency information may be *sufficient*; R < 0.5 → not sufficient.
- If `rand_removed` and the scale-matched controls give R similar to the corresponding frequency variants, simpler target-distribution effects (entropy/confidence, removing any components) can explain the result.
- Differences smaller than the `full_grid` vs standard-KD discrepancy are treated as noise. With five pairs the results are a pilot: they guide whether to expand, they do not establish causation.
