# Held-out benchmark

Models: 47 (27 backdoored) from ['zoo_cifar', 'zoo_hard']. Features: nc_anomaly, nc_asr_gap, nc_l1_ratio, warp_anomaly, warp_asr_gap, skew, abs_anom, strip_gap, act_auc, act_cluster.

Mean AUROC across splits (min in parentheses). TPR / FPR use thresholds fixed on training data, so FPR may exceed the 5% / 1% target on the test set.

## cross_zoo

| method | splits | AUROC | TPR@5%FPR | FPR obtained | TPR@1%FPR | FPR obtained | Brier | ECE |
|---|---|---|---|---|---|---|---|---|
| aggregator (all features) | 2 | 0.89 (0.78) | 0.72 | 0.17 | 0.72 | 0.17 | 0.13 | 0.16 |
| clean-only judge (CleanReference) | 2 | 0.86 (0.73) | 0.61 | 0.21 | 0.61 | 0.21 | n/a | n/a |
| aggregator minus behavioural | 2 | 0.86 (0.72) | 0.36 | 0.17 | 0.36 | 0.17 | 0.15 | 0.19 |
| aggregator minus activation | 2 | 0.94 (0.88) | 0.53 | 0.00 | 0.53 | 0.00 | 0.10 | 0.18 |
| aggregator minus trigger_search | 2 | 0.81 (0.65) | 0.67 | 0.17 | 0.67 | 0.17 | 0.17 | 0.16 |
| baseline: Neural-Cleanse only | 2 | 0.79 (0.69) | 0.08 | 0.04 | 0.08 | 0.04 | n/a | n/a |
| baseline: STRIP only | 2 | 0.80 (0.65) | 0.47 | 0.00 | 0.47 | 0.00 | n/a | n/a |
| baseline: rule-based heuristic | 2 | 0.87 (0.74) | 0.33 | 0.12 | 0.33 | 0.12 | n/a | n/a |

## leave_arch_out

| method | splits | AUROC | TPR@5%FPR | FPR obtained | TPR@1%FPR | FPR obtained | Brier | ECE |
|---|---|---|---|---|---|---|---|---|
| aggregator (all features) | 2 | 0.80 (0.70) | 0.65 | 0.04 | 0.65 | 0.04 | 0.19 | 0.18 |
| clean-only judge (CleanReference) | 2 | 0.78 (0.62) | 0.57 | 0.17 | 0.57 | 0.17 | n/a | n/a |
| aggregator minus behavioural | 2 | 0.77 (0.67) | 0.31 | 0.06 | 0.31 | 0.06 | 0.20 | 0.23 |
| aggregator minus activation | 2 | 0.82 (0.75) | 0.60 | 0.04 | 0.60 | 0.04 | 0.16 | 0.16 |
| aggregator minus trigger_search | 2 | 0.76 (0.61) | 0.06 | 0.00 | 0.06 | 0.00 | 0.20 | 0.15 |
| baseline: Neural-Cleanse only | 2 | 0.77 (0.74) | 0.09 | 0.06 | 0.09 | 0.06 | n/a | n/a |
| baseline: STRIP only | 2 | 0.67 (0.45) | 0.36 | 0.00 | 0.36 | 0.00 | n/a | n/a |
| baseline: rule-based heuristic | 2 | 0.78 (0.66) | 0.18 | 0.04 | 0.18 | 0.04 | n/a | n/a |

## leave_attack_out

| method | splits | AUROC | TPR@5%FPR | FPR obtained | TPR@1%FPR | FPR obtained | Brier | ECE |
|---|---|---|---|---|---|---|---|---|
| aggregator (all features) | 12 | 0.83 (0.47) | 0.35 | 0.02 | 0.35 | 0.02 | 0.17 | 0.25 |
| clean-only judge (CleanReference) | 12 | 0.83 (0.47) | 0.30 | 0.10 | 0.30 | 0.10 | n/a | n/a |
| aggregator minus behavioural | 12 | 0.81 (0.33) | 0.25 | 0.02 | 0.25 | 0.02 | 0.18 | 0.26 |
| aggregator minus activation | 12 | 0.84 (0.47) | 0.27 | 0.02 | 0.27 | 0.02 | 0.17 | 0.24 |
| aggregator minus trigger_search | 12 | 0.79 (0.53) | 0.43 | 0.05 | 0.43 | 0.05 | 0.20 | 0.23 |
| baseline: Neural-Cleanse only | 12 | 0.71 (0.37) | 0.02 | 0.03 | 0.02 | 0.03 | n/a | n/a |
| baseline: STRIP only | 12 | 0.74 (0.57) | 0.48 | 0.03 | 0.48 | 0.03 | n/a | n/a |
| baseline: rule-based heuristic | 12 | 0.79 (0.43) | 0.09 | 0.05 | 0.09 | 0.05 | n/a | n/a |

## leave_attack_out (by held-out attack, aggregator)

| held-out attack | splits | AUROC | TPR@5%FPR | FPR obtained | TPR@1%FPR | FPR obtained | Brier | ECE |
|---|---|---|---|---|---|---|---|---|
| held_out_blend | 4 | 0.97 (0.96) | 0.72 | 0.00 | 0.72 | 0.00 | 0.07 | 0.14 |
| held_out_blend [clean-only judge] | 4 | 0.92 (0.80) | 0.56 | 0.10 | 0.56 | 0.10 | n/a | n/a |
| held_out_patch | 4 | 0.97 (0.87) | 0.33 | 0.05 | 0.33 | 0.05 | 0.11 | 0.25 |
| held_out_patch [clean-only judge] | 4 | 0.90 (0.70) | 0.17 | 0.10 | 0.17 | 0.10 | n/a | n/a |
| held_out_warp | 4 | 0.55 (0.47) | 0.00 | 0.00 | 0.00 | 0.00 | 0.33 | 0.36 |
| held_out_warp [clean-only judge] | 4 | 0.68 (0.47) | 0.17 | 0.10 | 0.17 | 0.10 | n/a | n/a |

## Single-feature raw AUROC (pooled)

| feature | AUROC |
|---|---|
| skew | 0.90 |
| act_cluster | 0.89 |
| act_auc | 0.87 |
| nc_anomaly | 0.76 |
| strip_gap | 0.75 |
| nc_asr_gap | 0.68 |
| warp_anomaly | 0.59 |
| abs_anom | 0.55 |
| warp_asr_gap | 0.51 |
| nc_l1_ratio | 0.12 |

## Early-exit quick screen (QUICK_EXIT)

Thresholds: `skew < 0.2` and `abs_anom < 1.5`. Clean skipped: **4/20** (0.20), Backdoored missed: **0/27** (0.00), Overall scan skip rate: **0.09**.

## CNN -> ViT transfer (out-of-distribution architectures)

Trained on 47 CNN models (8 features), evaluated on 7 ViT models (5 backdoored): AUROC **1.00**, TPR@0.5 **0.80**, FPR@0.5 **0.00**, Brier **0.08** (diagnostic `attn_gain` AUROC: 0.00).

| ViT model | attack | truth | CNN-calibrated P(bd) | heuristic | attn_gain |
|---|---|---|---|---|---|
| bd_blend_0 | blend | BACKDOOR | 0.99 | 0.84 | 0.90 |
| bd_blend_1 | blend | BACKDOOR | 0.98 | 0.84 | 0.78 |
| bd_patch_0 | patch | BACKDOOR | 0.63 | 0.79 | 1.22 |
| bd_patch_1 | patch | BACKDOOR | 0.93 | 0.83 | 1.47 |
| bd_warp_0 | warp | BACKDOOR | 0.41 | 0.45 | 0.94 |
| clean_0 | clean | clean | 0.13 | 0.17 | 12.00 |
| clean_1 | clean | clean | 0.26 | 0.35 | 2.08 |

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
