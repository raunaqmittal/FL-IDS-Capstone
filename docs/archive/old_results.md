# Older results (record only)

These runs were replaced as the method changed. Their files were removed from `artifacts/` on 2026-12-23;
they remain in git history (commit `90fc95d` and earlier; the `old_simplex_projection` runs are there under their original names in `results/`). Never compare them with current results:
the method, the round count or the attacks differ. Values are means over the last 5 rounds.
`Honest flagged` is the share of honest client-rounds flagged from round 11 on; `-` means not recorded.

## `old_30_rounds`

First runs on the new datasets, 30 rounds. Replaced when runs were lengthened to 50 rounds. Defences still scored whole weights. One seed (42).

### nf_ton_iot_v2

| Run | Rounds | Macro F1 | Accuracy | Attacked-class recall | Backdoor success | Honest flagged | Attackers flagged |
|---|---|---|---|---|---|---|---|
| `ae_sign_flip_30pct` | 30 | 0.516 | 0.753 | - | - | - | - |
| `clean_ae` | 30 | 0.556 | 0.765 | - | - | - | - |
| `clean_fedavg` | 30 | 0.606 | 0.784 | - | - | - | - |
| `clean_fedavg_uniform` | 30 | 0.571 | 0.772 | - | - | - | - |
| `clean_geomed` | 30 | 0.559 | 0.766 | - | - | - | - |
| `clean_hra` | 30 | 0.519 | 0.744 | - | - | - | - |
| `clean_krum` | 30 | 0.460 | 0.690 | - | - | - | - |
| `clean_layerwise_cosine_krum` | 30 | 0.446 | 0.691 | - | - | - | - |
| `clean_robust` | 30 | 0.551 | 0.764 | - | - | - | - |
| `clean_ssfg` | 30 | 0.552 | 0.765 | - | - | - | - |
| `clean_triage` | 30 | 0.551 | 0.764 | - | - | - | - |
| `clean_trimmed_mean` | 30 | 0.555 | 0.766 | - | - | - | - |
| `perclass_ae_label_flip_30pct` | 30 | 0.544 | 0.747 | - | - | - | - |
| `perclass_label_flip_30pct` | 30 | 0.545 | 0.750 | - | - | - | - |

### ciciot2023

| Run | Rounds | Macro F1 | Accuracy | Attacked-class recall | Backdoor success | Honest flagged | Attackers flagged |
|---|---|---|---|---|---|---|---|
| `clean_fedavg` | 30 | 0.663 | 0.765 | - | - | - | - |
| `clean_fedavg_uniform` | 30 | 0.654 | 0.756 | - | - | - | - |
| `clean_geomed` | 30 | 0.652 | 0.753 | - | - | - | - |
| `clean_hra` | 30 | 0.632 | 0.731 | - | - | - | - |
| `clean_krum` | 30 | 0.590 | 0.695 | - | - | - | - |
| `clean_layerwise_cosine_krum` | 30 | 0.592 | 0.696 | - | - | - | - |
| `clean_robust` | 30 | 0.649 | 0.749 | - | - | - | - |
| `clean_ssfg` | 30 | 0.650 | 0.750 | - | - | - | - |
| `clean_triage` | 30 | 0.650 | 0.749 | - | - | - | - |
| `clean_trimmed_mean` | 30 | 0.651 | 0.752 | - | - | - | - |

## `old_weight_scoring`

50 rounds, seed 42. Defences scored and clipped whole client weights. Replaced on 2026-12-22 when they were changed to score and clip updates (weights minus the global model). Min-Max and Min-Sum here are the old, weaker versions.

### nf_ton_iot_v2

| Run | Rounds | Macro F1 | Accuracy | Attacked-class recall | Backdoor success | Honest flagged | Attackers flagged |
|---|---|---|---|---|---|---|---|
| `ae_clean_s42` | 50 | 0.589 | 0.780 | 0.934 | - | 9.6% | - |
| `fedavg_uniform_min_max_30pct_s42` | 50 | 0.605 | 0.788 | 0.936 | - | - | - |
| `fedavg_uniform_min_sum_30pct_s42` | 50 | 0.606 | 0.788 | 0.936 | - | - | - |
| `final_no_simplex_clean_s42` | 50 | 0.561 | 0.769 | 0.930 | - | 11.8% | - |
| `full_model_cosine_clean_s42` | 50 | 0.590 | 0.779 | 0.934 | - | 6.8% | - |
| `hra_clean_s42` | 50 | 0.553 | 0.762 | 0.921 | - | 26.4% | - |
| `layerwise_cosine_krum_clean_s42` | 50 | 0.500 | 0.721 | 0.904 | - | - | - |
| `perclass_ae_clean_s42` | 50 | 0.589 | 0.781 | 0.934 | - | 10.0% | - |
| `perclass_clean_s42` | 50 | 0.591 | 0.782 | 0.934 | - | 10.6% | - |
| `robust_clean_s42` | 50 | 0.590 | 0.780 | 0.934 | - | 11.5% | - |
| `ssfg_clean_s42` | 50 | 0.592 | 0.780 | 0.934 | - | 11.0% | - |
| `triage_clean_s42` | 50 | 0.590 | 0.780 | 0.934 | - | 15.4% | - |

### ciciot2023

| Run | Rounds | Macro F1 | Accuracy | Attacked-class recall | Backdoor success | Honest flagged | Attackers flagged |
|---|---|---|---|---|---|---|---|
| `ae_clean_s42` | 50 | 0.655 | 0.755 | 0.800 | - | 12.2% | - |
| `fedavg_uniform_min_max_30pct_s42` | 50 | 0.660 | 0.760 | 0.796 | - | - | - |
| `fedavg_uniform_min_sum_30pct_s42` | 50 | 0.660 | 0.760 | 0.795 | - | - | - |
| `final_no_simplex_clean_s42` | 50 | 0.650 | 0.749 | 0.800 | - | 9.8% | - |
| `full_model_cosine_clean_s42` | 50 | 0.656 | 0.755 | 0.799 | - | 8.6% | - |
| `hra_clean_s42` | 50 | 0.632 | 0.734 | 0.788 | - | 39.1% | - |
| `layerwise_cosine_krum_clean_s42` | 50 | 0.603 | 0.707 | 0.780 | - | - | - |
| `perclass_ae_clean_s42` | 50 | 0.656 | 0.756 | 0.795 | - | 10.2% | - |
| `perclass_clean_s42` | 50 | 0.657 | 0.756 | 0.795 | - | 12.6% | - |
| `robust_clean_s42` | 50 | 0.657 | 0.756 | 0.798 | - | 10.1% | - |
| `ssfg_clean_s42` | 50 | 0.657 | 0.756 | 0.800 | - | 9.2% | - |
| `triage_clean_s42` | 50 | 0.657 | 0.756 | 0.799 | - | 15.1% | - |

## `old_simplex_projection`

50 rounds, seed 42. Defences scored updates, but weights went through the capped-simplex projection, which hands weight back to distrusted clients. Replaced on 2026-12-23 by the cap that keeps weight ratios.

### nf_ton_iot_v2

| Run | Rounds | Macro F1 | Accuracy | Attacked-class recall | Backdoor success | Honest flagged | Attackers flagged |
|---|---|---|---|---|---|---|---|
| `ae_clean_s42` | 50 | 0.584 | 0.778 | 0.934 | - | 3.4% | - |
| `full_model_cosine_clean_s42` | 50 | 0.610 | 0.788 | 0.934 | - | 1.1% | - |
| `perclass_ae_clean_s42` | 50 | 0.587 | 0.780 | 0.934 | - | 4.0% | - |
| `perclass_clean_s42` | 50 | 0.602 | 0.785 | 0.934 | - | 3.5% | - |
| `perclass_label_flip_30pct_s42` | 50 | 0.583 | 0.744 | 0.738 | - | 3.6% | 2.4% |
| `robust_clean_s42` | 50 | 0.604 | 0.786 | 0.933 | - | 0.4% | - |
| `robust_label_flip_30pct_s42` | 50 | 0.575 | 0.734 | 0.690 | - | 0.9% | 0.8% |
| `ssfg_clean_s42` | 50 | 0.602 | 0.785 | 0.933 | - | 0.5% | - |
| `triage_clean_s42` | 50 | 0.603 | 0.786 | 0.933 | - | 2.1% | - |

### ciciot2023

| Run | Rounds | Macro F1 | Accuracy | Attacked-class recall | Backdoor success | Honest flagged | Attackers flagged |
|---|---|---|---|---|---|---|---|
| `ae_clean_s42` | 50 | 0.654 | 0.754 | 0.801 | - | 2.8% | - |
| `full_model_cosine_clean_s42` | 50 | 0.658 | 0.756 | 0.803 | - | 1.6% | - |
| `perclass_ae_clean_s42` | 50 | 0.657 | 0.757 | 0.795 | - | 3.6% | - |
| `perclass_clean_s42` | 50 | 0.658 | 0.758 | 0.805 | - | 2.2% | - |
| `perclass_label_flip_30pct_s42` | 50 | 0.648 | 0.746 | 0.648 | - | 2.5% | 6.0% |
| `robust_clean_s42` | 50 | 0.658 | 0.757 | 0.801 | - | 0.5% | - |
| `robust_label_flip_30pct_s42` | 50 | 0.634 | 0.735 | 0.549 | - | 0.2% | 1.6% |
| `ssfg_clean_s42` | 50 | 0.658 | 0.757 | 0.802 | - | 0.5% | - |
| `triage_clean_s42` | 50 | 0.658 | 0.757 | 0.805 | - | 3.2% | - |

## Layerwise cosine Krum without clipping (replaced 2026-12-24)

The baseline did not clip the chosen layer update to the median layer norm, which the paper and the authors' code do.
It was fixed and rerun; these are the earlier results (mean of seeds 42-44, last 10 rounds, from `summary.csv`). Their files were removed.

| Dataset | Setting | Macro F1 | Macro F1 spread | Attacked-class recall |
|---|---|---|---|---|
| `nf_ton_iot_v2` | `clean` | 0.575 | 0.011 | 0.937 |
| `nf_ton_iot_v2` | `label_flip_30pct` | 0.491 | 0.020 | 0.480 |
| `nf_ton_iot_v2` | `min_max_30pct` | 0.510 | 0.019 | 0.892 |
| `nf_ton_iot_v2` | `sign_flip_30pct` | 0.574 | 0.021 | 0.936 |
| `ciciot2023` | `clean` | 0.617 | 0.004 | 0.758 |
| `ciciot2023` | `label_flip_30pct` | 0.565 | 0.027 | 0.424 |
| `ciciot2023` | `min_max_30pct` | 0.602 | 0.012 | 0.692 |
| `ciciot2023` | `sign_flip_30pct` | 0.616 | 0.004 | 0.758 |
