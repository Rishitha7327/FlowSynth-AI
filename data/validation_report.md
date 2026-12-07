# FlowSynth AI — Traffic Dataset Validation Report

Validated **12 datasets** (3 baseline + 9 seeded runs).

## 1. Per-File Dataset Integrity & Occupancy Units (All 12 Runs)

| Dataset | Scenario | Rows | Steps | Missing | Duplicates | Negatives | Out-of-Range | Occupancy Range (%) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| normal_traffic.csv | normal | 3600 | 180 | 0 | 0 | 0 | 0 | 0.00–9.99 (pct) |
| congestion_traffic.csv | congestion | 3600 | 180 | 0 | 0 | 0 | 0 | 0.00–64.55 (pct) |
| incident_traffic.csv | incident | 3600 | 180 | 0 | 0 | 0 | 0 | 0.00–38.60 (pct) |
| runs/congestion_seed_404.csv | congestion | 3600 | 180 | 0 | 0 | 0 | 0 | 0.00–64.55 (pct) |
| runs/congestion_seed_405.csv | congestion | 3600 | 180 | 0 | 0 | 0 | 0 | 0.00–64.55 (pct) |
| runs/congestion_seed_406.csv | congestion | 3600 | 180 | 0 | 0 | 0 | 0 | 0.00–64.55 (pct) |
| runs/incident_seed_505.csv | incident | 3600 | 180 | 0 | 0 | 0 | 0 | 0.00–33.88 (pct) |
| runs/incident_seed_506.csv | incident | 3600 | 180 | 0 | 0 | 0 | 0 | 0.00–33.09 (pct) |
| runs/incident_seed_507.csv | incident | 3600 | 180 | 0 | 0 | 0 | 0 | 0.00–33.09 (pct) |
| runs/normal_seed_303.csv | normal | 3600 | 180 | 0 | 0 | 0 | 0 | 0.00–9.99 (pct) |
| runs/normal_seed_304.csv | normal | 3600 | 180 | 0 | 0 | 0 | 0 | 0.00–9.99 (pct) |
| runs/normal_seed_305.csv | normal | 3600 | 180 | 0 | 0 | 0 | 0 | 0.00–9.99 (pct) |

## 2. Speed Range & Vehicle Count Distribution

| Scenario | Speed Min (m/s) | Speed Mean (non-empty, m/s) | Speed Max (m/s) | Veh Min | Veh Median | Veh P95 | Veh Max | Veh Mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| normal | 0.00 | 8.97 | 15.27 | 0 | 2.0 | 8.0 | 13 | 2.91 |
| congestion | 0.00 | 6.26 | 14.99 | 0 | 6.0 | 70.0 | 84 | 16.33 |
| incident | 0.00 | 8.05 | 15.20 | 0 | 3.0 | 21.0 | 49 | 5.55 |

## 3. Scenario Comparison (Network-Wide Means)

| Scenario | Mean Veh/Edge | Mean Speed (non-empty, m/s) | Mean Flow (veh/h) | Mean Density (veh/km) | Mean Occupancy (%) | Mean Waiting Time (s) |
|---|---:|---:|---:|---:|---:|---:|
| normal | 2.91 | 8.97 | 314.3 | 10.71 | 3.23 | 13.92 |
| congestion | 16.33 | 6.26 | 621.5 | 59.88 | 17.99 | 309.99 |
| incident | 5.55 | 8.05 | 440.7 | 20.04 | 5.56 | 30.48 |

## 4. Incident Impact Check (`J1_J2` & Upstream `W_J1`, `t = 300..1190s`)

| Edge | Scenario | Mean Speed (non-empty, m/s) | Mean Occupancy (%) | Mean Waiting Time (s) |
|---|---|---:|---:|---:|
| J1_J2 | normal | 8.56 | 4.32 | 27.74 |
| J1_J2 | incident | 2.68 | 26.31 | 77.99 |
| W_J1 | normal | 8.63 | 5.07 | 38.58 |
| W_J1 | incident | 5.64 | 13.22 | 121.00 |
