# FlowSynth AI — TSTR v2 Evaluation Report (Size- & Budget-Matched)

## 1. Experimental Controls & Leakage Verification

- **Task:** Predict `vehicle_count` at `t = 23` from `t = 0..22` (6 traffic features + scenario one-hot).
- **Train Runs (9, never tested):** `['congestion_seed_101', 'congestion_seed_404', 'congestion_seed_405', 'incident_seed_202', 'incident_seed_505', 'incident_seed_506', 'normal_seed_42', 'normal_seed_303', 'normal_seed_304']`
- **Held-Out Real Test Runs (3, never trained):** `['congestion_seed_406', 'incident_seed_507', 'normal_seed_305']` (`9420` sequences = `3,140` per scenario).
- **Synthetic Dataset:** `/mnt/d/FlowSynth-AI/data/synthetic/synthetic_full_v1_3k.csv` (`3000` sequences = `1,000` per scenario).
- **Scaler Fit Scope:** `log1p` + `MinMaxScaler(0, 1)` fit strictly on the 9 real training runs.
- **Architecture & Optimizer:** Identical `NextStepVehiclePredictor` (`GRU(6, 32) + MLP`), `Adam(lr=1e-3)`, `batch_size=64`, matched gradient update budgets.

## 2. Full Results Table (Persistence, Size-Matched A, Budget-Matched B)

| experiment | regime | n_train | gradient_updates | scenario | n_test | mae | rmse | r2 |
|---|---|---|---|---|---|---|---|---|
| Baseline | Persistence (t-1) | 0 | 0 | normal | 3140 | 0.9806 | 1.6281 | 0.6235 |
| Baseline | Persistence (t-1) | 0 | 0 | congestion | 3140 | 1.6959 | 2.7069 | 0.9845 |
| Baseline | Persistence (t-1) | 0 | 0 | incident | 3140 | 1.3089 | 2.1078 | 0.918 |
| Baseline | Persistence (t-1) | 0 | 0 | pooled_overall | 9420 | 1.3285 | 2.1924 | 0.978 |
| Baseline | Persistence (t-1) | 0 | 0 | macro_avg | 9420 | 1.3285 | 2.1476 | 0.842 |
| A: Size-Matched (3k vs 3k) | TRTR (Real 3k) | 3000 | 1000 | normal | 3140 | 0.9922 | 1.4572 | 0.6983 |
| A: Size-Matched (3k vs 3k) | TRTR (Real 3k) | 3000 | 1000 | congestion | 3140 | 2.0039 | 3.365 | 0.976 |
| A: Size-Matched (3k vs 3k) | TRTR (Real 3k) | 3000 | 1000 | incident | 3140 | 1.25 | 1.8835 | 0.9345 |
| A: Size-Matched (3k vs 3k) | TRTR (Real 3k) | 3000 | 1000 | pooled_overall | 9420 | 1.4154 | 2.3801 | 0.9741 |
| A: Size-Matched (3k vs 3k) | TRTR (Real 3k) | 3000 | 1000 | macro_avg | 9420 | 1.4154 | 2.2353 | 0.8696 |
| A: Size-Matched (3k vs 3k) | TSTR (Syn 3k) | 3000 | 1000 | normal | 3140 | 1.164 | 1.7373 | 0.5712 |
| A: Size-Matched (3k vs 3k) | TSTR (Syn 3k) | 3000 | 1000 | congestion | 3140 | 3.0767 | 4.5783 | 0.9555 |
| A: Size-Matched (3k vs 3k) | TSTR (Syn 3k) | 3000 | 1000 | incident | 3140 | 1.5694 | 2.4571 | 0.8885 |
| A: Size-Matched (3k vs 3k) | TSTR (Syn 3k) | 3000 | 1000 | pooled_overall | 9420 | 1.9367 | 3.1632 | 0.9543 |
| A: Size-Matched (3k vs 3k) | TSTR (Syn 3k) | 3000 | 1000 | macro_avg | 9420 | 1.9367 | 2.9242 | 0.8051 |
| B: Full Real vs Expanded Syn | TRTR (Real Full 28.26k) | 28260 | 4500 | normal | 3140 | 0.7463 | 1.0536 | 0.8423 |
| B: Full Real vs Expanded Syn | TRTR (Real Full 28.26k) | 28260 | 4500 | congestion | 3140 | 0.9764 | 1.4418 | 0.9956 |
| B: Full Real vs Expanded Syn | TRTR (Real Full 28.26k) | 28260 | 4500 | incident | 3140 | 0.8931 | 1.3322 | 0.9672 |
| B: Full Real vs Expanded Syn | TRTR (Real Full 28.26k) | 28260 | 4500 | pooled_overall | 9420 | 0.8719 | 1.2863 | 0.9924 |
| B: Full Real vs Expanded Syn | TRTR (Real Full 28.26k) | 28260 | 4500 | macro_avg | 9420 | 0.8719 | 1.2759 | 0.935 |
| B: Full Real vs Expanded Syn | TSTR (Syn 3k) | 3000 | 4500 | normal | 3140 | 1.2011 | 1.6963 | 0.5912 |
| B: Full Real vs Expanded Syn | TSTR (Syn 3k) | 3000 | 4500 | congestion | 3140 | 2.112 | 3.144 | 0.979 |
| B: Full Real vs Expanded Syn | TSTR (Syn 3k) | 3000 | 4500 | incident | 3140 | 1.5189 | 2.1924 | 0.9112 |
| B: Full Real vs Expanded Syn | TSTR (Syn 3k) | 3000 | 4500 | pooled_overall | 9420 | 1.6107 | 2.42 | 0.9732 |
| B: Full Real vs Expanded Syn | TSTR (Syn 3k) | 3000 | 4500 | macro_avg | 9420 | 1.6107 | 2.3442 | 0.8272 |

## 3. Pooled R² vs. Macro-Averaged R²

- **Why `pooled_overall` R² exceeds within-scenario R²:** `R² = 1 - MSE / Var(y)`. When `normal` (mean ~3.0), `incident` (mean ~5.5), and `congestion` (mean ~17.0, max 84) are pooled, `Var(y_pooled)` includes large **between-scenario variance**, inflating `R²` even when within-scenario errors (e.g., on `normal` where `Var(y)` is small) are higher.
- **`macro_avg` R²** averages each scenario's within-scenario `R²` equally (`(R²_normal + R²_congestion + R²_incident) / 3`), measuring true within-regime predictive skill without between-scenario variance inflation.
