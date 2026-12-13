# FlowSynth AI — Synthetic Traffic Evaluation Report

- **Checkpoint:** `models/checkpoints/timegan_full_v1.pt`
- **Synthetic CSV:** `data/synthetic/synthetic_full_v1.csv`
- **Held-out validation runs:** `['congestion_seed_406', 'incident_seed_507', 'normal_seed_305']`
- **Feature ordering & conditioning verified:** `True` (roundtrip inverse-scale max err = `0.00e+00`)

## 1. Valid Ranges & Zero-Speed Check

| scenario | real_seqs | syn_seqs | syn_nans | syn_infs | syn_negatives | syn_occ_oob | real_zero_spd_pct | syn_lt_0.1_spd_pct | real_empty_pct | syn_lt_0.5_veh_pct |
|---|---|---|---|---|---|---|---|---|---|---|
| normal | 3140 | 50 | 0 | 0 | 0 | 0 | 14.6 | 12.92 | 11.71 | 11.92 |
| congestion | 3140 | 50 | 0 | 0 | 0 | 0 | 19.33 | 12.92 | 14.42 | 13.17 |
| incident | 3140 | 50 | 0 | 0 | 0 | 0 | 14.24 | 13.25 | 11.31 | 9.58 |

## 2. Distributional & Temporal Metrics (Real Val vs. Synthetic)

| scenario | feature | real_mean | syn_mean | real_std | syn_std | real_median | syn_median | wasserstein | ks_stat | real_lag1_corr | syn_lag1_corr |
|---|---|---|---|---|---|---|---|---|---|---|---|
| normal | vehicle_count | 2.9888 | 3.2651 | 2.6298 | 2.6995 | 2.0 | 2.6765 | 0.4881 | 0.2208 | 0.8096 | 0.6697 |
| normal | average_speed | 7.8442 | 6.9294 | 4.5275 | 4.7281 | 9.5046 | 7.4051 | 1.0137 | 0.1521 | 0.473 | 0.4854 |
| normal | traffic_flow | 322.36 | 279.5731 | 320.9253 | 297.0045 | 177.3877 | 203.0623 | 50.7529 | 0.1789 | 0.6623 | 0.4546 |
| normal | density | 11.0041 | 12.8423 | 8.9485 | 11.7676 | 8.3472 | 9.9025 | 2.0343 | 0.1991 | 0.7864 | 0.5597 |
| normal | occupancy | 3.3336 | 3.9015 | 2.1069 | 2.9457 | 3.15 | 3.2618 | 0.6936 | 0.1398 | 0.6496 | 0.5724 |
| normal | waiting_time | 14.5185 | 18.8735 | 40.94 | 51.1166 | 0.0 | 0.0 | 4.355 | 0.1128 | 0.5475 | 0.5075 |
| congestion | vehicle_count | 17.0125 | 18.893 | 21.0092 | 18.863 | 6.0 | 11.7202 | 4.2573 | 0.1366 | 0.9919 | 0.9733 |
| congestion | average_speed | 5.2293 | 4.7827 | 4.6995 | 4.1592 | 4.0922 | 3.1484 | 0.8909 | 0.134 | 0.7126 | 0.6914 |
| congestion | traffic_flow | 648.3315 | 676.685 | 840.9415 | 555.4487 | 323.7795 | 586.1079 | 260.8487 | 0.2164 | 0.8354 | 0.7257 |
| congestion | density | 62.2866 | 66.8612 | 73.7136 | 64.9045 | 25.0417 | 43.8813 | 13.0357 | 0.1442 | 0.9914 | 0.9618 |
| congestion | occupancy | 18.5895 | 17.8454 | 20.5597 | 15.1606 | 9.39 | 14.2342 | 5.0853 | 0.1488 | 0.9893 | 0.9491 |
| congestion | waiting_time | 345.2 | 203.66 | 1045.2284 | 426.0899 | 0.0 | 3.6223 | 164.0448 | 0.1031 | 0.9753 | 0.9692 |
| incident | vehicle_count | 5.4767 | 6.8067 | 7.3021 | 7.5051 | 3.0 | 4.049 | 1.3471 | 0.2114 | 0.9585 | 0.8471 |
| incident | average_speed | 7.1496 | 6.4672 | 4.3743 | 4.5286 | 8.6922 | 6.7908 | 0.7993 | 0.1323 | 0.5552 | 0.5532 |
| incident | traffic_flow | 451.9351 | 429.0371 | 524.0771 | 450.1826 | 266.2601 | 284.9375 | 71.585 | 0.1322 | 0.766 | 0.5217 |
| incident | density | 19.793 | 26.1947 | 25.1291 | 28.4688 | 12.5209 | 15.6507 | 6.4871 | 0.1914 | 0.9555 | 0.7686 |
| incident | occupancy | 5.5106 | 7.3751 | 5.441 | 6.6845 | 3.76 | 5.5476 | 1.908 | 0.2189 | 0.922 | 0.789 |
| incident | waiting_time | 28.539 | 59.3367 | 87.8192 | 192.5625 | 0.0 | 0.0 | 30.7977 | 0.0903 | 0.6349 | 0.7989 |

## 3. Feature Correlation Matrix Frobenius Distance

| scenario | corr_frobenius_diff |
|---|---|
| normal | 0.8198 |
| congestion | 0.7098 |
| incident | 0.8322 |

## 4. Physical Relationship Correlations

| scenario | pair | real_corr | syn_corr | abs_diff |
|---|---|---|---|---|
| normal | vehicle_count vs density | 0.9963 | 0.9492 | 0.0471 |
| normal | waiting_time vs average_speed | -0.434 | -0.4379 | 0.0039 |
| normal | occupancy vs vehicle_count | 0.8309 | 0.91 | 0.0792 |
| normal | average_speed vs traffic_flow | 0.5987 | 0.5166 | 0.0821 |
| congestion | vehicle_count vs density | 0.9958 | 0.9964 | 0.0006 |
| congestion | waiting_time vs average_speed | -0.337 | -0.4103 | 0.0733 |
| congestion | occupancy vs vehicle_count | 0.8673 | 0.9603 | 0.093 |
| congestion | average_speed vs traffic_flow | 0.4518 | 0.2939 | 0.1579 |
| incident | vehicle_count vs density | 0.9992 | 0.9767 | 0.0225 |
| incident | waiting_time vs average_speed | -0.3852 | -0.3834 | 0.0017 |
| incident | occupancy vs vehicle_count | 0.9653 | 0.9553 | 0.01 |
| incident | average_speed vs traffic_flow | 0.4282 | 0.394 | 0.0341 |

## 5. Scenario-Wise Separation (Real vs. Synthetic)

| pair | real_mean_wasserstein | syn_mean_wasserstein | real_veh_mean_diff | syn_veh_mean_diff | real_spd_mean_diff | syn_spd_mean_diff |
|---|---|---|---|---|---|---|
| normal vs incident | 26.2923 | 35.1263 | 2.488 | 3.5416 | 0.6946 | 0.4622 |
| normal vs congestion | 126.1407 | 111.2974 | 14.0238 | 15.6279 | 2.6149 | 2.1467 |
| congestion vs incident | 100.3676 | 76.1999 | 11.5358 | 12.0863 | 1.9203 | 1.6846 |
