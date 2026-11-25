# Held-out benchmark

Models: 30 (18 backdoored) from ['zoo_hard']. Features: nc_anomaly, nc_asr_gap, nc_l1_ratio, warp_anomaly, warp_asr_gap, skew, abs_anom, strip_gap, act_auc, act_cluster.

Mean AUROC across splits (min in parentheses). TPR / FPR use thresholds fixed on training data, so FPR may exceed the 5% / 1% target on the test set.

## leave_arch_out

| method | splits | AUROC | TPR@5%FPR | FPR obtained | TPR@1%FPR | FPR obtained | Brier |
|---|---|---|---|---|---|---|---|
| aggregator (all features) | 2 | 0.75 (0.64) | 0.41 | 0.12 | 0.41 | 0.12 | 0.23 |
| aggregator minus behavioural | 2 | 0.68 (0.61) | 0.00 | 0.00 | 0.00 | 0.00 | 0.22 |
| aggregator minus activation | 2 | 0.79 (0.73) | 0.35 | 0.12 | 0.35 | 0.12 | 0.21 |
| aggregator minus trigger_search | 2 | 0.73 (0.64) | 0.31 | 0.06 | 0.31 | 0.06 | 0.20 |
| baseline: Neural-Cleanse only | 2 | 0.71 (0.62) | n/a | n/a | n/a | n/a | n/a |
| baseline: STRIP only | 2 | 0.64 (0.45) | n/a | n/a | n/a | n/a | n/a |
| baseline: rule-based heuristic | 2 | 0.73 (0.66) | n/a | n/a | n/a | n/a | n/a |

## leave_attack_out

| method | splits | AUROC | TPR@5%FPR | FPR obtained | TPR@1%FPR | FPR obtained | Brier |
|---|---|---|---|---|---|---|---|
| aggregator (all features) | 12 | 0.78 (0.22) | 0.17 | 0.06 | 0.17 | 0.06 | 0.23 |
| aggregator minus behavioural | 12 | 0.76 (0.17) | 0.14 | 0.06 | 0.14 | 0.06 | 0.25 |
| aggregator minus activation | 12 | 0.79 (0.17) | 0.08 | 0.06 | 0.08 | 0.06 | 0.22 |
| aggregator minus trigger_search | 12 | 0.71 (0.50) | 0.29 | 0.06 | 0.29 | 0.06 | 0.25 |
| baseline: Neural-Cleanse only | 12 | 0.69 (0.33) | n/a | n/a | n/a | n/a | n/a |
| baseline: STRIP only | 12 | 0.65 (0.44) | n/a | n/a | n/a | n/a | n/a |
| baseline: rule-based heuristic | 12 | 0.74 (0.33) | n/a | n/a | n/a | n/a | n/a |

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
