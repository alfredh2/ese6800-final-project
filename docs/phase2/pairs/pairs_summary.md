# Step 4: representative pair milestones (auto-generated)

Own = key frequencies selected from that model's own final checkpoint (reference MLP-activation rule). Teacher-ref = the configuration's teacher key set. `candidate` = not an established circuit (see label rules in docs/phase2/step4_representative_pairs.md). `-` = never reached. All steps are absolute training steps.

## Frequency sets

| pair | model | status | final val acc | own key frequencies | n | teacher key freqs | overlap | P(overlap ≥ obs) under random sets | specialized neurons (≥85%) |
|---|---|---|---|---|---|---|---|---|---|
| A/100 | supervised | candidate | 0.016 | [1, 3, 7, 9, 10, 14, 17, 19, 21, 23, 24, 25, 26, 27, 30, 32, 35, 36, 38, 39, 44, 45, 46, 48, 51, 53, 56] | 27 | [5, 8, 44, 50] | 1 | 0.935 | 0.00 |
| A/100 | kd | established | 1.000 | [3, 5, 8, 16, 25, 39, 44, 55] | 8 | [5, 8, 44, 50] | 3 | 0.008 | 0.59 |
| A/104 | supervised | established | 1.000 | [21, 26, 30] | 3 | [5, 8, 44, 50] | 0 | 1.000 | 0.68 |
| A/104 | kd | established | 1.000 | [3, 5, 13, 26, 44, 50] | 6 | [5, 8, 44, 50] | 3 | 0.003 | 0.75 |
| A/103 | supervised | established | 1.000 | [18, 26, 48, 49] | 4 | [5, 8, 44, 50] | 0 | 1.000 | 0.82 |
| A/103 | kd | established | 1.000 | [5, 8, 39, 49, 55] | 5 | [5, 8, 44, 50] | 2 | 0.036 | 0.59 |
| B/102 | supervised | candidate | 0.046 | [2, 3, 4, 7, 16, 17, 18, 19, 26, 27, 29, 30, 31, 32, 34, 37, 42, 43, 48, 49, 51, 53, 54, 55] | 24 | [11, 16, 26] | 2 | 0.392 | 0.00 |
| B/102 | kd | candidate | 0.502 | [5, 6, 9, 11, 15, 16, 17, 18, 19, 26, 27, 30, 31, 37, 38, 41, 42, 51] | 18 | [11, 16, 26] | 3 | 0.029 | 0.00 |
| C/105 | supervised | established | 1.000 | [10, 25, 42] | 3 | [5, 10, 14, 53] | 1 | 0.203 | 0.77 |
| C/105 | kd | established | 1.000 | [5, 10, 14, 53] | 4 | [5, 10, 14, 53] | 4 | 0.000 | 0.81 |

## Own-frequency milestones

| pair | model | detect | sufficient | dependence | dependence_emb | dominate | generalize | gen − sufficient | gen − dependence |
|---|---|---|---|---|---|---|---|---|---|
| A/100 | supervised | - | 28500 | - | - | - | - | - | - |
| A/100 | kd | 22250 | 15250 | 21500 | 20250 | 27000 | 26750 | 11500 | 5250 |
| A/104 | supervised | 3500 | 14500 | 5000 | 642 | 16500 | 16000 | 1500 | 11000 |
| A/104 | kd | 3500 | 3095 | 6225 | 3250 | 10000 | 9750 | 6655 | 3525 |
| A/103 | supervised | 6225 | 6750 | 5227 | 1250 | 8500 | 8250 | 1500 | 3023 |
| A/103 | kd | 6500 | 10250 | 12000 | 1750 | 18500 | 17500 | 7250 | 5500 |
| B/102 | supervised | - | 27250 | - | - | - | - | - | - |
| B/102 | kd | - | 2500 | 13750 | 29000 | - | - | - | - |
| C/105 | supervised | 2250 | 4500 | 2182 | 453 | 7000 | 7000 | 2500 | 4818 |
| C/105 | kd | 1250 | 3250 | 3500 | 911 | 6500 | 6500 | 3250 | 3000 |


## Teacher-referenced milestones (teacher's key frequencies tracked in the student)

| pair | model | detect | sufficient | dependence | dependence_emb | dominate | generalize | gen − sufficient | gen − dependence |
|---|---|---|---|---|---|---|---|---|---|
| A/100 | supervised | - | - | - | - | - | - | - | - |
| A/100 | kd | 20000 | 23750 | 27000 | 18500 | 27500 | 26750 | 3000 | -250 |
| A/104 | supervised | - | - | - | - | - | 16000 | - | - |
| A/104 | kd | 2750 | 9750 | 9250 | 1500 | - | 9750 | 0 | 500 |
| A/103 | supervised | - | - | - | - | - | 8250 | - | - |
| A/103 | kd | 7750 | 15500 | - | 7414 | - | 17500 | 2000 | - |
| B/102 | supervised | - | - | - | - | - | - | - | - |
| B/102 | kd | 21152 | 26000 | 29000 | 16250 | - | - | - | - |
| C/105 | supervised | 3095 | - | 5227 | 1085 | - | 7000 | - | 1773 |
| C/105 | kd | 1250 | 3250 | 3500 | 911 | 6500 | 6500 | 3250 | 3000 |

## Reference teachers (same thresholds, own key set)

| config | detect | sufficient | dependence | dependence_emb | dominate | generalize |
|---|---|---|---|---|---|---|
| A | 2250 | 6225 | 4750 | 1085 | 8000 | 7414 |
| B | 225 | 4500 | 911 | 133 | 6225 | 6000 |
| C | 3000 | 4000 | 3686 | 189 | 5250 | 5000 |

## Paired differences (supervised − KD; positive = KD earlier), own-frequency milestones, pairs where both reached the milestone

| pair | detect | sufficient | dependence | dependence_emb | dominate | generalize |
|---|---|---|---|---|---|---|
| A/100 | - | 13250 | - | - | - | - |
| A/104 | 0 | 11405 | -1225 | -2608 | 6500 | 6250 |
| A/103 | -275 | -3500 | -6773 | -500 | -10000 | -9250 |
| B/102 | - | 24750 | - | - | - | - |
| C/105 | 1000 | 1250 | -1318 | -458 | 500 | 500 |

## Final-checkpoint ablations (validation rows; logit = post-hoc projection of final logits, embed = frequencies projected out of W_E and network re-run)

| pair | model | key set | n | base val acc | logit: key removed acc / loss | logit: random non-key acc (mean) | logit: matched acc (energy ratio) | embed: key removed acc / loss | embed: random acc (mean, min) | embed: matched acc (energy ratio) | embed: keep-only-key acc | key-freq logit energy |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A/100 | supervised | own | 27 | 0.016 | 0.001 / 43.1 | 0.012 | 0.013 (0.27) | 0.009 / 23.9 | 0.021, 0.015 | 0.023 (0.56) | 0.021 | 0.049 |
| A/100 | supervised | teacher-ref | 4 | 0.016 | 0.016 / 31.7 | 0.015 | 0.016 (0.99) | 0.020 / 30.7 | 0.020, 0.011 | 0.022 (1) | 0.009 | 0.000 |
| A/100 | kd | own | 8 | 1.000 | 0.052 / 6.31 | 1.000 | 1.000 (0.048) | 0.013 / 6.66 | 1.000, 1.000 | 1.000 (0.045) | 1.000 | 0.984 |
| A/100 | kd | teacher-ref | 4 | 1.000 | 0.426 / 3.38 | 1.000 | 1.000 (0.27) | 0.168 / 11.4 | 0.991, 0.829 | 0.777 (0.54) | 0.925 | 0.945 |
| A/104 | supervised | own | 3 | 1.000 | 0.048 / 8.2 | 1.000 | 1.000 (0.0024) | 0.005 / 57.3 | 1.000, 1.000 | 1.000 (0.01) | 1.000 | 0.992 |
| A/104 | supervised | teacher-ref | 4 | 1.000 | 1.000 / 1.68e-07 | 0.937 | 1.000 (0.95) | 1.000 / 2.25e-07 | 0.807, 0.197 | 1.000 (0.98) | 0.005 | 0.000 |
| A/104 | kd | own | 6 | 1.000 | 0.020 / 6.28 | 1.000 | 1.000 (0.0012) | 0.020 / 21.7 | 1.000, 1.000 | 1.000 (0.082) | 1.000 | 0.986 |
| A/104 | kd | teacher-ref | 4 | 1.000 | 0.435 / 2.64 | 1.000 | 0.989 (0.26) | 0.126 / 16.1 | 0.983, 0.739 | 0.500 (0.68) | 0.481 | 0.899 |
| A/103 | supervised | own | 4 | 1.000 | 0.031 / 6.19 | 1.000 | 1.000 (0.0023) | 0.019 / 29.4 | 1.000, 0.999 | 1.000 (0.082) | 1.000 | 0.988 |
| A/103 | supervised | teacher-ref | 4 | 1.000 | 1.000 / 3.26e-07 | 0.975 | 1.000 (0.94) | 1.000 / 3.07e-07 | 0.802, 0.131 | 1.000 (1) | 0.009 | 0.000 |
| A/103 | kd | own | 5 | 1.000 | 0.013 / 6.05 | 1.000 | 1.000 (0.0012) | 0.013 / 16.7 | 1.000, 1.000 | 1.000 (0.11) | 1.000 | 0.978 |
| A/103 | kd | teacher-ref | 4 | 1.000 | 0.928 / 0.289 | 1.000 | 0.991 (0.81) | 0.266 / 6.46 | 0.948, 0.581 | 0.301 (0.94) | 0.185 | 0.581 |
| B/102 | supervised | own | 24 | 0.046 | 0.001 / 41.2 | 0.026 | 0.024 (0.36) | 0.009 / 23.2 | 0.030, 0.020 | 0.020 (0.6) | 0.027 | 0.069 |
| B/102 | supervised | teacher-ref | 3 | 0.046 | 0.041 / 29.2 | 0.038 | 0.042 (0.99) | 0.030 / 28.3 | 0.032, 0.016 | 0.032 (1) | 0.006 | 0.001 |
| B/102 | kd | own | 18 | 0.502 | 0.005 / 26.9 | 0.478 | 0.466 (0.36) | 0.012 / 17 | 0.431, 0.392 | 0.403 (0.6) | 0.424 | 0.648 |
| B/102 | kd | teacher-ref | 3 | 0.502 | 0.043 / 19.3 | 0.481 | 0.312 (0.073) | 0.052 / 17.4 | 0.467, 0.312 | 0.294 (0.5) | 0.399 | 0.574 |
| C/105 | supervised | own | 3 | 1.000 | 0.038 / 8.66 | 1.000 | 1.000 (0.0022) | 0.009 / 53.6 | 1.000, 1.000 | 1.000 (0.011) | 1.000 | 0.991 |
| C/105 | supervised | teacher-ref | 4 | 1.000 | 0.496 / 2 | 0.920 | 0.703 (1) | 0.262 / 20.2 | 0.858, 0.037 | 0.244 (0.98) | 0.037 | 0.356 |
| C/105 | kd | own | 4 | 1.000 | 0.005 / 8.93 | 1.000 | 1.000 (0.0033) | 0.014 / 27.8 | 1.000, 1.000 | 1.000 (0.068) | 1.000 | 0.986 |
| C/105 | kd | teacher-ref | 4 | 1.000 | 0.005 / 8.93 | 1.000 | 1.000 (0.0033) | 0.014 / 27.8 | 1.000, 1.000 | 1.000 (0.068) | 1.000 | 0.986 |
