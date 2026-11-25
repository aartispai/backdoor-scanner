# Held-out benchmark

Models: 47 (27 backdoored) from ['zoo_cifar', 'zoo_hard']. Features: nc_anomaly, nc_asr_gap, nc_l1_ratio, warp_anomaly, warp_asr_gap, skew, abs_anom, strip_gap, act_auc, act_cluster.

Mean AUROC across splits (min in parentheses). TPR / FPR use thresholds fixed on training data, so FPR may exceed the 5% / 1% target on the test set.

## cross_zoo

| method | splits | AUROC | TPR@5%FPR | FPR obtained | TPR@1%FPR | FPR obtained | Brier |
|---|---|---|---|---|---|---|---|
| aggregator (all features) | 2 | 0.89 (0.78) | 0.72 | 0.17 | 0.72 | 0.17 | 0.13 |
| aggregator minus behavioural | 2 | 0.86 (0.72) | 0.36 | 0.17 | 0.36 | 0.17 | 0.15 |
| aggregator minus activation | 2 | 0.94 (0.88) | 0.53 | 0.00 | 0.53 | 0.00 | 0.10 |
| aggregator minus trigger_search | 2 | 0.81 (0.65) | 0.67 | 0.17 | 0.67 | 0.17 | 0.17 |
| baseline: Neural-Cleanse only | 2 | 0.79 (0.69) | n/a | n/a | n/a | n/a | n/a |
| baseline: STRIP only | 2 | 0.80 (0.65) | n/a | n/a | n/a | n/a | n/a |
| baseline: rule-based heuristic | 2 | 0.87 (0.74) | n/a | n/a | n/a | n/a | n/a |

## leave_arch_out

| method | splits | AUROC | TPR@5%FPR | FPR obtained | TPR@1%FPR | FPR obtained | Brier |
|---|---|---|---|---|---|---|---|
| aggregator (all features) | 2 | 0.80 (0.70) | 0.65 | 0.04 | 0.65 | 0.04 | 0.19 |
| aggregator minus behavioural | 2 | 0.77 (0.67) | 0.31 | 0.06 | 0.31 | 0.06 | 0.20 |
| aggregator minus activation | 2 | 0.82 (0.75) | 0.60 | 0.04 | 0.60 | 0.04 | 0.16 |
| aggregator minus trigger_search | 2 | 0.76 (0.61) | 0.06 | 0.00 | 0.06 | 0.00 | 0.20 |
| baseline: Neural-Cleanse only | 2 | 0.77 (0.74) | n/a | n/a | n/a | n/a | n/a |
| baseline: STRIP only | 2 | 0.67 (0.45) | n/a | n/a | n/a | n/a | n/a |
| baseline: rule-based heuristic | 2 | 0.78 (0.66) | n/a | n/a | n/a | n/a | n/a |

## leave_attack_out

| method | splits | AUROC | TPR@5%FPR | FPR obtained | TPR@1%FPR | FPR obtained | Brier |
|---|---|---|---|---|---|---|---|
| aggregator (all features) | 12 | 0.83 (0.47) | 0.35 | 0.02 | 0.35 | 0.02 | 0.17 |
| aggregator minus behavioural | 12 | 0.81 (0.33) | 0.25 | 0.02 | 0.25 | 0.02 | 0.18 |
| aggregator minus activation | 12 | 0.84 (0.47) | 0.27 | 0.02 | 0.27 | 0.02 | 0.17 |
| aggregator minus trigger_search | 12 | 0.79 (0.53) | 0.43 | 0.05 | 0.43 | 0.05 | 0.20 |
| baseline: Neural-Cleanse only | 12 | 0.71 (0.37) | n/a | n/a | n/a | n/a | n/a |
| baseline: STRIP only | 12 | 0.74 (0.57) | n/a | n/a | n/a | n/a | n/a |
| baseline: rule-based heuristic | 12 | 0.79 (0.43) | n/a | n/a | n/a | n/a | n/a |

## Aggregator per split (95% bootstrap CI over test models)

| family | split | n test (bd) | AUROC [CI] | TPR@5% | FPR@5% |
|---|---|---|---|---|---|
| cross_zoo | zoo_cifar->zoo_hard | 30 (18) | 0.78 [0.58, 0.93] | 0.78 | 0.33 |
| cross_zoo | zoo_hard->zoo_cifar | 17 (9) | 1.00 [1.00, 1.00] | 0.67 | 0.00 |
| leave_arch_out | held_out_resnet18 | 16 (8) | 0.70 [0.40, 0.97] | 0.62 | 0.00 |
| leave_arch_out | held_out_smallcnn | 31 (19) | 0.90 [0.77, 0.97] | 0.68 | 0.08 |
| leave_attack_out | held_out_blend#fold0 | 14 (9) | 0.96 [0.82, 1.00] | 0.78 | 0.00 |
| leave_attack_out | held_out_blend#fold1 | 14 (9) | 0.98 [0.91, 1.00] | 0.56 | 0.00 |
| leave_attack_out | held_out_blend#fold2 | 14 (9) | 1.00 [1.00, 1.00] | 0.78 | 0.00 |
| leave_attack_out | held_out_blend#fold3 | 14 (9) | 0.96 [0.82, 1.00] | 0.78 | 0.00 |
| leave_attack_out | held_out_patch#fold0 | 17 (12) | 0.87 [0.60, 1.00] | 0.67 | 0.20 |
| leave_attack_out | held_out_patch#fold1 | 17 (12) | 1.00 [1.00, 1.00] | 0.08 | 0.00 |
| leave_attack_out | held_out_patch#fold2 | 17 (12) | 1.00 [1.00, 1.00] | 0.50 | 0.00 |
| leave_attack_out | held_out_patch#fold3 | 17 (12) | 1.00 [1.00, 1.00] | 0.08 | 0.00 |
| leave_attack_out | held_out_warp#fold0 | 11 (6) | 0.60 [0.17, 0.90] | 0.00 | 0.00 |
| leave_attack_out | held_out_warp#fold1 | 11 (6) | 0.60 [0.23, 0.90] | 0.00 | 0.00 |
| leave_attack_out | held_out_warp#fold2 | 11 (6) | 0.53 [0.17, 0.90] | 0.00 | 0.00 |
| leave_attack_out | held_out_warp#fold3 | 11 (6) | 0.47 [0.10, 0.80] | 0.00 | 0.00 |
