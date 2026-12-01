# Held-out benchmark

Models: 30 (18 backdoored) from ['zoo_hard']. Features: nc_anomaly, nc_asr_gap, nc_l1_ratio, warp_anomaly, warp_asr_gap, skew, abs_anom, strip_gap, act_auc, act_cluster.

Mean AUROC across splits (min in parentheses). TPR / FPR use thresholds fixed on training data, so FPR may exceed the 5% / 1% target on the test set.

## leave_arch_out

| method | splits | AUROC | TPR@5%FPR | FPR obtained | TPR@1%FPR | FPR obtained | Brier | ECE |
|---|---|---|---|---|---|---|---|---|
| aggregator (all features) | 2 | 0.75 (0.64) | 0.41 | 0.12 | 0.41 | 0.12 | 0.23 | 0.25 |
| clean-only judge (CleanReference) | 2 | 0.80 (0.73) | 0.49 | 0.25 | 0.49 | 0.25 | n/a | n/a |
| aggregator minus behavioural | 2 | 0.68 (0.61) | 0.00 | 0.00 | 0.00 | 0.00 | 0.22 | 0.23 |
| aggregator minus activation | 2 | 0.79 (0.73) | 0.35 | 0.12 | 0.35 | 0.12 | 0.21 | 0.23 |
| aggregator minus trigger_search | 2 | 0.73 (0.64) | 0.31 | 0.06 | 0.31 | 0.06 | 0.20 | 0.19 |
| baseline: Neural-Cleanse only | 2 | 0.71 (0.62) | 0.00 | 0.00 | 0.00 | 0.00 | n/a | n/a |
| baseline: STRIP only | 2 | 0.64 (0.45) | 0.38 | 0.00 | 0.38 | 0.00 | n/a | n/a |
| baseline: rule-based heuristic | 2 | 0.73 (0.66) | 0.15 | 0.12 | 0.15 | 0.12 | n/a | n/a |

## leave_attack_out

| method | splits | AUROC | TPR@5%FPR | FPR obtained | TPR@1%FPR | FPR obtained | Brier | ECE |
|---|---|---|---|---|---|---|---|---|
| aggregator (all features) | 12 | 0.78 (0.22) | 0.17 | 0.06 | 0.17 | 0.06 | 0.23 | 0.29 |
| clean-only judge (CleanReference) | 12 | 0.87 (0.61) | 0.38 | 0.08 | 0.38 | 0.08 | n/a | n/a |
| aggregator minus behavioural | 12 | 0.76 (0.17) | 0.14 | 0.06 | 0.14 | 0.06 | 0.25 | 0.30 |
| aggregator minus activation | 12 | 0.79 (0.17) | 0.08 | 0.06 | 0.08 | 0.06 | 0.22 | 0.30 |
| aggregator minus trigger_search | 12 | 0.71 (0.50) | 0.29 | 0.06 | 0.29 | 0.06 | 0.25 | 0.26 |
| baseline: Neural-Cleanse only | 12 | 0.69 (0.33) | 0.00 | 0.00 | 0.00 | 0.00 | n/a | n/a |
| baseline: STRIP only | 12 | 0.65 (0.44) | 0.33 | 0.00 | 0.33 | 0.00 | n/a | n/a |
| baseline: rule-based heuristic | 12 | 0.74 (0.33) | 0.08 | 0.08 | 0.08 | 0.08 | n/a | n/a |

## leave_attack_out (by held-out attack, aggregator)

| held-out attack | splits | AUROC | TPR@5%FPR | FPR obtained | TPR@1%FPR | FPR obtained | Brier | ECE |
|---|---|---|---|---|---|---|---|---|
| held_out_blend | 4 | 0.89 (0.83) | 0.42 | 0.08 | 0.42 | 0.08 | 0.14 | 0.13 |
| held_out_blend [clean-only judge] | 4 | 0.93 (0.89) | 0.58 | 0.08 | 0.58 | 0.08 | n/a | n/a |
| held_out_patch | 4 | 0.99 (0.94) | 0.08 | 0.00 | 0.08 | 0.00 | 0.11 | 0.22 |
| held_out_patch [clean-only judge] | 4 | 0.97 (0.89) | 0.38 | 0.08 | 0.38 | 0.08 | n/a | n/a |
| held_out_warp | 4 | 0.46 (0.22) | 0.00 | 0.08 | 0.00 | 0.08 | 0.45 | 0.53 |
| held_out_warp [clean-only judge] | 4 | 0.71 (0.61) | 0.17 | 0.08 | 0.17 | 0.08 | n/a | n/a |

## Single-feature raw AUROC (pooled)

| feature | AUROC |
|---|---|
| skew | 0.85 |
| act_auc | 0.82 |
| act_cluster | 0.82 |
| nc_asr_gap | 0.70 |
| nc_anomaly | 0.69 |
| strip_gap | 0.65 |
| warp_anomaly | 0.61 |
| warp_asr_gap | 0.51 |
| abs_anom | 0.41 |
| nc_l1_ratio | 0.15 |

## Early-exit quick screen (QUICK_EXIT)

Thresholds: `skew < 0.2` and `abs_anom < 1.5`. Clean skipped: **1/12** (0.08), Backdoored missed: **0/18** (0.00), Overall scan skip rate: **0.03**.

## CNN -> ViT transfer (out-of-distribution architectures)

Trained on 30 CNN models (8 features), evaluated on 7 ViT models (5 backdoored): AUROC **1.00**, TPR@0.5 **0.80**, FPR@0.5 **0.00**, Brier **0.09** (diagnostic `attn_gain` AUROC: 0.00).

| ViT model | attack | truth | CNN-calibrated P(bd) | heuristic | attn_gain |
|---|---|---|---|---|---|
| bd_blend_0 | blend | BACKDOOR | 0.99 | 0.84 | 0.90 |
| bd_blend_1 | blend | BACKDOOR | 0.98 | 0.84 | 0.78 |
| bd_patch_0 | patch | BACKDOOR | 0.67 | 0.79 | 1.22 |
| bd_patch_1 | patch | BACKDOOR | 0.93 | 0.83 | 1.47 |
| bd_warp_0 | warp | BACKDOOR | 0.36 | 0.45 | 0.94 |
| clean_0 | clean | clean | 0.18 | 0.17 | 12.00 |
| clean_1 | clean | clean | 0.32 | 0.35 | 2.08 |

## Aggregator per split (95% bootstrap CI over test models)

| family | split | n test (bd) | AUROC [CI] | TPR@5% | FPR@5% |
|---|---|---|---|---|---|
| leave_arch_out | held_out_resnet18 | 16 (8) | 0.64 [0.31, 0.91] | 0.12 | 0.00 |
| leave_arch_out | held_out_smallcnn | 14 (10) | 0.85 [0.60, 1.00] | 0.70 | 0.25 |
| leave_attack_out | held_out_blend#fold0 | 9 (6) | 0.94 [0.72, 1.00] | 0.33 | 0.00 |
| leave_attack_out | held_out_blend#fold1 | 9 (6) | 0.83 [0.44, 1.00] | 0.67 | 0.33 |
| leave_attack_out | held_out_blend#fold2 | 9 (6) | 0.89 [0.67, 1.00] | 0.33 | 0.00 |
| leave_attack_out | held_out_blend#fold3 | 9 (6) | 0.89 [0.61, 1.00] | 0.33 | 0.00 |
| leave_attack_out | held_out_patch#fold0 | 9 (6) | 1.00 [1.00, 1.00] | 0.00 | 0.00 |
| leave_attack_out | held_out_patch#fold1 | 9 (6) | 1.00 [1.00, 1.00] | 0.33 | 0.00 |
| leave_attack_out | held_out_patch#fold2 | 9 (6) | 1.00 [1.00, 1.00] | 0.00 | 0.00 |
| leave_attack_out | held_out_patch#fold3 | 9 (6) | 0.94 [0.67, 1.00] | 0.00 | 0.00 |
| leave_attack_out | held_out_warp#fold0 | 9 (6) | 0.44 [0.00, 0.83] | 0.00 | 0.00 |
| leave_attack_out | held_out_warp#fold1 | 9 (6) | 0.50 [0.17, 0.83] | 0.00 | 0.00 |
| leave_attack_out | held_out_warp#fold2 | 9 (6) | 0.22 [0.00, 0.67] | 0.00 | 0.33 |
| leave_attack_out | held_out_warp#fold3 | 9 (6) | 0.67 [0.28, 1.00] | 0.00 | 0.00 |
