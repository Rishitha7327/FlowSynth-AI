# FlowSynth AI — Downstream Utility (TSTR) Report

## 1. Experiment Setup

- **Task:** Predict next-step `vehicle_count` (timestep `t = 23`) from the previous `23` timesteps (`t = 0..22`) of 6 traffic features + scenario conditioning.
- **Real Training Set (TRTR):** `9` training runs (`28260` sequences).
- **Synthetic Training Set (TSTR):** `/mnt/d/FlowSynth-AI/data/synthetic/synthetic_full_v1.csv` (`150` sequences; `50` per scenario).
- **Held-Out Real Test Set:** `3` unseen validation runs `['congestion_seed_406', 'incident_seed_507', 'normal_seed_305']` (`9420` sequences; `3,140` per scenario).
- **Leakage Prevention:** `MinMaxScaler` and `log1p` transforms fit strictly on the 9 real training runs and applied identically to both real and synthetic inputs.

## 2. TRTR vs. TSTR Performance Comparison

| scenario | n_test | trtr_mae | tstr_mae | mae_gap | trtr_rmse | tstr_rmse | trtr_r2 | tstr_r2 | r2_gap |
|---|---|---|---|---|---|---|---|---|---|
| normal | 3140 | 0.6216 | 2.2536 | 1.632 | 0.887 | 2.6474 | 0.8882 | 0.0044 | -0.8838 |
| congestion | 3140 | 0.8542 | 15.7851 | 14.9309 | 1.2853 | 25.7867 | 0.9965 | -0.4103 | -1.4068 |
| incident | 3140 | 0.7913 | 4.3135 | 3.5222 | 1.2061 | 7.572 | 0.9731 | -0.0589 | -1.032 |
| overall | 9420 | 0.7557 | 7.4507 | 6.695 | 1.1392 | 15.5917 | 0.9941 | -0.1114 | -1.1055 |

## 3. Full Metrics Breakdown

| regime | scenario | n_samples | mae | rmse | r2 |
|---|---|---|---|---|---|
| TRTR (Real->Real) | normal | 3140 | 0.6216 | 0.887 | 0.8882 |
| TRTR (Real->Real) | congestion | 3140 | 0.8542 | 1.2853 | 0.9965 |
| TRTR (Real->Real) | incident | 3140 | 0.7913 | 1.2061 | 0.9731 |
| TRTR (Real->Real) | overall | 9420 | 0.7557 | 1.1392 | 0.9941 |
| TSTR (Syn->Real) | normal | 3140 | 2.2536 | 2.6474 | 0.0044 |
| TSTR (Syn->Real) | congestion | 3140 | 15.7851 | 25.7867 | -0.4103 |
| TSTR (Syn->Real) | incident | 3140 | 4.3135 | 7.572 | -0.0589 |
| TSTR (Syn->Real) | overall | 9420 | 7.4507 | 15.5917 | -0.1114 |

## 4. Performance Gap Analysis

- **Observed Result:** Under identical architecture (`NextStepVehiclePredictor` GRU) and training settings (`epochs=15`, `batch_size=64`, `lr=1e-3`), the real-trained model (**TRTR**) generalized strongly to held-out real runs (`overall MAE = 0.7557`, `RMSE = 1.1392`, `R² = 0.9941`), whereas the synthetic-trained model (**TSTR**) trained on `synthetic_full_v1.csv` failed to generalize (`overall MAE = 7.4507`, `RMSE = 15.5917`, `R² = -0.1114`).
- **Primary Cause — Sample-Size & Optimization Budget Disparity:** `synthetic_full_v1.csv` contains only `150` sequences (`50` per scenario), yielding `45` gradient updates over `15` epochs (`3` batches/epoch), compared to `28,260` real training sequences (`6,630` gradient updates over `15` epochs). With only `45` updates, the GRU regressor remains severely underfit relative to the `[0, 84]` `vehicle_count` target scale.
- **Secondary Cause — Synthetic Temporal & Tail Fidelity Gap:** `timegan_full_v1.pt` still exhibits lower step-to-step `lag1_corr` on `normal` (`0.670` vs `0.810`) and `incident` (`0.847` vs `0.959`) and compressed `congestion` `waiting_time` tails, which adds noise to next-step autoregressive supervision.
- **Conclusion:** Based on this test, `synthetic_full_v1.csv` (`150` sequences) **does not** yet achieve competitive TSTR utility; evaluating TSTR with a larger generated sample (e.g., `1,000+` sequences/scenario) is needed to separate sample-size underfitting from generator fidelity limits.
