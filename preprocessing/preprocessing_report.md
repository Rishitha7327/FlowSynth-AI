# FlowSynth AI — Dataset Analysis & Preprocessing Report

## 1. Multi-Run Dataset Inventory & Verification

All **12 independent SUMO 1.25.0 simulation runs** (4 runs per scenario × 3 scenarios = **43,200 total observations**) were verified:

| Scenario | Baseline Run (`data/`) | Additional Runs (`data/runs/`) | Total Runs | Rows/Run | Steps/Run | Edges/Step |
|---|---|---|---:|---:|---:|---:|
| `normal` | `normal_traffic.csv` (seed `42`) | `normal_seed_303.csv`, `304`, `305` | 4 | 3,600 | 180 | 20 |
| `congestion` | `congestion_traffic.csv` (seed `101`) | `congestion_seed_404.csv`, `405`, `406` | 4 | 3,600 | 180 | 20 |
| `incident` | `incident_traffic.csv` (seed `202`) | `incident_seed_505.csv`, `506`, `507` | 4 | 3,600 | 180 | 20 |

- **Integrity across all 12 runs:** `0` missing values, `0` duplicate `(scenario, simulation_time, edge_id)` records, `0` negative values, strictly monotonic `simulation_time` (`10.0s` to `1800.0s` at `10.0s` intervals), and `0` constant features.
- **Original baseline CSVs:** `data/normal_traffic.csv`, `data/congestion_traffic.csv`, and `data/incident_traffic.csv` remain completely unmodified.

---

## 2. Feature Schema, Units & Zero-Speed Semantics

- **6 Numerical Features:** `vehicle_count` (veh), `average_speed` (m/s), `traffic_flow` (veh/h), `density` (veh/km), `occupancy` (percentage `0.0–100.0`), `waiting_time` (s).
- **Schema & Unit Validation:** `preprocess.py` validates feature bounds from `feature_schema.json` (`min_valid`, `max_valid`) and rejects fractional (`0–1`) or mixed-unit `occupancy` runs.
- **Fractional Backup:** Original fractional seeded CSVs were backed up to `data/backups/runs_fractional_backup/` before converting `data/runs/*.csv` to `0–100%`.
- **Categorical Conditioning:** `scenario` is preserved as integer IDs (`normal=0`, `congestion=1`, `incident=2`) and one-hot vectors `(N, 3)` for conditional generative modeling.
- **Zero-Speed Handling:** `average_speed == 0.0` is preserved for both empty edges (`vehicle_count == 0`) and stopped queues (`vehicle_count > 0`); the pipeline enforces `vehicle_count == 0 => average_speed == 0.0`.

---

## 3. Run-Level Split Strategy & Leakage Prevention

- **Complete-Run Splitting:** Data is split strictly by complete simulation run (`run_id`), never by individual rows or sliding windows.
- **Training Runs (9 runs, 3 per scenario, 32,400 rows):**
  - `normal`: seeds `42`, `303`, `304`
  - `congestion`: seeds `101`, `404`, `405`
  - `incident`: seeds `202`, `505`, `506`
- **Held-Out Evaluation Runs (3 runs, 1 per scenario, 10,800 rows):**
  - `normal_seed_305`, `congestion_seed_406`, `incident_seed_507`
- **Normalization & Windowing:**
  - `MinMaxScaler(feature_range=(0.0, 1.0))` is fit **strictly on the 9 training runs**.
  - Sliding windows (`seq_len=24`, `stride=1`) are extracted within each `(run_id, scenario, edge_id)` group (`157` windows per edge × `20` edges = `3,140` windows per run), never crossing run, scenario, or edge boundaries.

---

## 4. Verification Run Output (`python -m preprocessing.preprocess` in WSL2)

- **Features (6):** `['vehicle_count', 'average_speed', 'traffic_flow', 'density', 'occupancy', 'waiting_time']`
- **Train runs (9):** `congestion_seed_101`, `congestion_seed_404`, `congestion_seed_405`, `incident_seed_202`, `incident_seed_505`, `incident_seed_506`, `normal_seed_42`, `normal_seed_303`, `normal_seed_304`
- **Val runs (3):** `congestion_seed_406`, `incident_seed_507`, `normal_seed_305`
- **Train sequences:** `(28260, 24, 6)`, `onehot=(28260, 3)`, range `[0.0000, 1.0000]` (`9,420` windows per scenario)
- **Val sequences:** `(9420, 24, 6)`, `onehot=(9420, 3)`, range `[0.0000, 1.0000]` (`3,140` windows per scenario)
- **Inverse transform sample:** `(5, 24, 6)`, `min=0.0000`
