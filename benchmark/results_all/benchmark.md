# Held-out benchmark

Models: 57 (33 backdoored) from ['zoo_cifar', 'zoo_gtsrb', 'zoo_hard']. Features: nc_anomaly, nc_asr_gap, nc_l1_ratio, warp_anomaly, warp_asr_gap, skew, abs_anom, strip_gap, act_auc, act_cluster.

Mean AUROC across splits (min in parentheses). TPR / FPR use thresholds fixed on training data, so FPR may exceed the 5% / 1% target on the test set.

## cross_zoo

| method | splits | AUROC | TPR@5%FPR | FPR obtained | TPR@1%FPR | FPR obtained | Brier | ECE |
|---|---|---|---|---|---|---|---|---|
| aggregator (all features) | 6 | 0.93 (0.78) | 0.68 | 0.07 | 0.68 | 0.07 | 0.13 | 0.20 |
| clean-only judge (CleanReference) | 6 | 0.91 (0.73) | 0.57 | 0.07 | 0.57 | 0.07 | n/a | n/a |
| aggregator minus behavioural | 6 | 0.90 (0.72) | 0.36 | 0.08 | 0.36 | 0.08 | 0.15 | 0.23 |
| aggregator minus activation | 6 | 0.95 (0.80) | 0.56 | 0.00 | 0.56 | 0.00 | 0.12 | 0.21 |
| aggregator minus trigger_search | 6 | 0.89 (0.65) | 0.71 | 0.12 | 0.71 | 0.12 | 0.13 | 0.18 |
| baseline: Neural-Cleanse only | 6 | 0.86 (0.69) | 0.13 | 0.06 | 0.13 | 0.06 | n/a | n/a |
| baseline: STRIP only | 6 | 0.81 (0.65) | 0.57 | 0.00 | 0.57 | 0.00 | n/a | n/a |
| baseline: rule-based heuristic | 6 | 0.91 (0.74) | 0.47 | 0.04 | 0.47 | 0.04 | n/a | n/a |

## leave_arch_out

| method | splits | AUROC | TPR@5%FPR | FPR obtained | TPR@1%FPR | FPR obtained | Brier | ECE |
|---|---|---|---|---|---|---|---|---|
| aggregator (all features) | 2 | 0.81 (0.70) | 0.69 | 0.03 | 0.69 | 0.03 | 0.16 | 0.16 |
| clean-only judge (CleanReference) | 2 | 0.84 (0.72) | 0.55 | 0.09 | 0.55 | 0.09 | n/a | n/a |
| aggregator minus behavioural | 2 | 0.79 (0.73) | 0.25 | 0.00 | 0.25 | 0.00 | 0.17 | 0.12 |
| aggregator minus activation | 2 | 0.84 (0.75) | 0.65 | 0.03 | 0.65 | 0.03 | 0.16 | 0.16 |
| aggregator minus trigger_search | 2 | 0.78 (0.61) | 0.06 | 0.00 | 0.06 | 0.00 | 0.18 | 0.14 |
| baseline: Neural-Cleanse only | 2 | 0.79 (0.78) | 0.08 | 0.06 | 0.08 | 0.06 | n/a | n/a |
| baseline: STRIP only | 2 | 0.67 (0.45) | 0.39 | 0.00 | 0.39 | 0.00 | n/a | n/a |
| baseline: rule-based heuristic | 2 | 0.80 (0.66) | 0.26 | 0.03 | 0.26 | 0.03 | n/a | n/a |

## leave_attack_out

| method | splits | AUROC | TPR@5%FPR | FPR obtained | TPR@1%FPR | FPR obtained | Brier | ECE |
|---|---|---|---|---|---|---|---|---|
| aggregator (all features) | 12 | 0.84 (0.53) | 0.48 | 0.01 | 0.48 | 0.01 | 0.15 | 0.21 |
| clean-only judge (CleanReference) | 12 | 0.84 (0.56) | 0.43 | 0.08 | 0.43 | 0.08 | n/a | n/a |
| aggregator minus behavioural | 12 | 0.84 (0.47) | 0.40 | 0.01 | 0.40 | 0.01 | 0.15 | 0.22 |
| aggregator minus activation | 12 | 0.84 (0.47) | 0.43 | 0.03 | 0.43 | 0.03 | 0.15 | 0.22 |
| aggregator minus trigger_search | 12 | 0.84 (0.58) | 0.46 | 0.01 | 0.46 | 0.01 | 0.17 | 0.20 |
| baseline: Neural-Cleanse only | 12 | 0.72 (0.36) | 0.01 | 0.03 | 0.01 | 0.03 | n/a | n/a |
| baseline: STRIP only | 12 | 0.74 (0.53) | 0.53 | 0.03 | 0.53 | 0.03 | n/a | n/a |
| baseline: rule-based heuristic | 12 | 0.82 (0.50) | 0.22 | 0.04 | 0.22 | 0.04 | n/a | n/a |

## leave_attack_out (by held-out attack, aggregator)

| held-out attack | splits | AUROC | TPR@5%FPR | FPR obtained | TPR@1%FPR | FPR obtained | Brier | ECE |
|---|---|---|---|---|---|---|---|---|
| held_out_blend | 4 | 0.97 (0.94) | 0.83 | 0.00 | 0.83 | 0.00 | 0.06 | 0.12 |
| held_out_blend [clean-only judge] | 4 | 0.97 (0.93) | 0.73 | 0.08 | 0.73 | 0.08 | n/a | n/a |
| held_out_patch | 4 | 0.98 (0.93) | 0.53 | 0.00 | 0.53 | 0.00 | 0.09 | 0.19 |
| held_out_patch [clean-only judge] | 4 | 0.92 (0.79) | 0.35 | 0.08 | 0.35 | 0.08 | n/a | n/a |
| held_out_warp | 4 | 0.56 (0.53) | 0.08 | 0.04 | 0.08 | 0.04 | 0.29 | 0.31 |
| held_out_warp [clean-only judge] | 4 | 0.64 (0.56) | 0.21 | 0.08 | 0.21 | 0.08 | n/a | n/a |

## Single-feature raw AUROC (pooled)

| feature | AUROC |
|---|---|
| skew | 0.93 |
| act_auc | 0.84 |
| act_cluster | 0.83 |
| nc_anomaly | 0.78 |
| strip_gap | 0.76 |
| nc_asr_gap | 0.71 |
| warp_anomaly | 0.59 |
| abs_anom | 0.54 |
| warp_asr_gap | 0.52 |
| nc_l1_ratio | 0.11 |

## Early-exit quick screen (QUICK_EXIT)

Thresholds: `skew < 0.2` and `abs_anom < 1.5`. Clean skipped: **4/24** (0.17), Backdoored missed: **0/33** (0.00), Overall scan skip rate: **0.07**.

## CNN -> ViT transfer (out-of-distribution architectures)

Trained on 57 CNN models (8 features), evaluated on 7 ViT models (5 backdoored): AUROC **1.00**, TPR@0.5 **0.80**, FPR@0.5 **0.00**, Brier **0.08** (diagnostic `attn_gain` AUROC: 0.00).

| ViT model | attack | truth | CNN-calibrated P(bd) | heuristic | attn_gain |
|---|---|---|---|---|---|
| bd_blend_0 | blend | BACKDOOR | 0.98 | 0.84 | 0.90 |
| bd_blend_1 | blend | BACKDOOR | 0.98 | 0.84 | 0.78 |
| bd_patch_0 | patch | BACKDOOR | 0.69 | 0.79 | 1.22 |
| bd_patch_1 | patch | BACKDOOR | 0.93 | 0.83 | 1.47 |
| bd_warp_0 | warp | BACKDOOR | 0.38 | 0.45 | 0.94 |
| clean_0 | clean | clean | 0.12 | 0.17 | 12.00 |
| clean_1 | clean | clean | 0.25 | 0.35 | 2.08 |

## Aggregator per split (95% bootstrap CI over test models)

| family | split | n test (bd) | AUROC [CI] | TPR@5% | FPR@5% |
|---|---|---|---|---|---|
| cross_zoo | zoo_cifar->zoo_gtsrb | 10 (6) | 1.00 [1.00, 1.00] | 1.00 | 0.00 |
| cross_zoo | zoo_cifar->zoo_hard | 30 (18) | 0.78 [0.58, 0.93] | 0.78 | 0.33 |
| cross_zoo | zoo_gtsrb->zoo_cifar | 17 (9) | 1.00 [1.00, 1.00] | 0.44 | 0.00 |
| cross_zoo | zoo_gtsrb->zoo_hard | 30 (18) | 0.79 [0.58, 0.98] | 0.17 | 0.08 |
| cross_zoo | zoo_hard->zoo_cifar | 17 (9) | 1.00 [1.00, 1.00] | 0.67 | 0.00 |
| cross_zoo | zoo_hard->zoo_gtsrb | 10 (6) | 1.00 [1.00, 1.00] | 1.00 | 0.00 |
| leave_arch_out | held_out_resnet18 | 16 (8) | 0.70 [0.38, 0.97] | 0.62 | 0.00 |
| leave_arch_out | held_out_smallcnn | 41 (25) | 0.92 [0.83, 0.98] | 0.76 | 0.06 |
| leave_attack_out | held_out_blend#fold0 | 18 (12) | 0.99 [0.92, 1.00] | 0.92 | 0.00 |
| leave_attack_out | held_out_blend#fold1 | 18 (12) | 0.99 [0.92, 1.00] | 0.67 | 0.00 |
| leave_attack_out | held_out_blend#fold2 | 18 (12) | 0.94 [0.81, 1.00] | 0.83 | 0.00 |
| leave_attack_out | held_out_blend#fold3 | 18 (12) | 0.97 [0.89, 1.00] | 0.92 | 0.00 |
| leave_attack_out | held_out_patch#fold0 | 21 (15) | 0.98 [0.91, 1.00] | 0.40 | 0.00 |
| leave_attack_out | held_out_patch#fold1 | 21 (15) | 0.93 [0.79, 1.00] | 0.53 | 0.00 |
| leave_attack_out | held_out_patch#fold2 | 21 (15) | 1.00 [1.00, 1.00] | 0.60 | 0.00 |
| leave_attack_out | held_out_patch#fold3 | 21 (15) | 1.00 [1.00, 1.00] | 0.60 | 0.00 |
| leave_attack_out | held_out_warp#fold0 | 12 (6) | 0.53 [0.17, 0.89] | 0.17 | 0.00 |
| leave_attack_out | held_out_warp#fold1 | 12 (6) | 0.61 [0.22, 0.96] | 0.00 | 0.00 |
| leave_attack_out | held_out_warp#fold2 | 12 (6) | 0.56 [0.17, 0.89] | 0.00 | 0.00 |
| leave_attack_out | held_out_warp#fold3 | 12 (6) | 0.53 [0.17, 0.86] | 0.17 | 0.17 |
