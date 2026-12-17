# FlowSynth AI

**AI-powered synthetic traffic data generation, validation, and evaluation platform** built with **Eclipse SUMO + TraCI**, **PyTorch Conditional TimeGAN**, **FastAPI + SQLite**, and **React + TypeScript + Plotly**.

FlowSynth AI simulates realistic multi-scenario urban traffic, learns temporal and physical dynamics with a leakage-safe Conditional TimeGAN, evaluates statistical fidelity and downstream machine-learning utility (**TSTR**), and serves an interactive analytics dashboard.

---

## Tech Stack

| Layer | Technologies |
|---|---|
| **Traffic Simulation** | Eclipse SUMO `1.25.0`, TraCI `1.25.0`, `sumolib 1.25.0` |
| **Data & Preprocessing** | Python `3.12`, Pandas, NumPy, scikit-learn, SciPy |
| **Generative Model** | PyTorch `2.16.0+cpu` (Conditional TimeGAN with 4 learned zero-indicator channels) |
| **Backend & Storage** | FastAPI, Uvicorn, Pydantic v2, SQLite (`sqlite3`) |
| **Frontend & Charts** | React `18`, TypeScript, Vite `6`, Plotly (`plotly.js-dist-min`), Lucide Icons |

---

## Project Architecture

```text
FlowSynth-AI/
├── simulation/       # SUMO 3-intersection arterial network (.net.xml), 3 scenarios (.sumocfg/.rou.xml), TraCI runner
├── data_collection/  # Per-edge TraCI telemetry collector, CLI pipeline, 12-dataset integrity validator
├── data/             # Baseline CSVs, 9 multi-seed runs (data/runs/), generated synthetic CSVs (data/synthetic/)
├── preprocessing/    # Feature schema (feature_schema.json), log1p + MinMaxScaler, run-level train/val splitter
├── models/           # ConditionalTimeGAN (Embedder, Recovery, Generator, Supervisor, Discriminator) & checkpoints
├── training/         # 3-stage training loop (autoencoder, supervisor, joint) + hyperparameters
├── generation/       # Conditional synthetic sampling, inverse transforms, learned zero-indicator gating
├── evaluation/       # Statistical & temporal evaluator (evaluate.py) + TRTR vs. TSTR v2 benchmark (tstr_v2.py)
├── backend/          # FastAPI REST API, SQLite job repository, Swagger docs (/docs), API test suite
├── frontend/         # Light-themed React + TypeScript + Plotly analytics dashboard (6 pages)
├── experiments/      # Training logs and epoch-by-epoch loss curves (timegan_full_v1_history.json)
└── docs/             # Simulation and data collection reference documentation
```

---

## 1. SUMO Simulation & Datasets

- **Road Network (`simulation/network/`):** 3 signalized intersections (`J1`, `J2`, `J3`) along a 2-lane East–West arterial (`50 km/h`) with 1-lane North–South cross-streets (`40 km/h`), totaling **20 directed road edges**.
- **Scenarios (`simulation/scenarios/`):**
  - `normal` (`seed=42`, plus seeds `303–305`): Smooth urban demand.
  - `congestion` (`seed=101`, plus seeds `404–406`): High demand exceeding signal capacity.
  - `incident` (`seed=202`, plus seeds `505–507`): TraCI-controlled stalled-vehicle bottleneck on `J1_J2_1` with reduced speed (`4.17 m/s`) on `J1_J2_0` during `t = 300..1200s`, restoring capacity at `t = 1200s`.
- **12 Verified Datasets (`43,200` total observations):** `1,800s` horizon sampled every `10s` (`180` steps × `20` edges = `3,600` rows/run), with `0` missing values, `0` duplicates, `0` negatives, and standardized `0–100%` occupancy.

### Dataset Schema

| Column | Type | Unit | Description |
|---|---|---|---|
| `simulation_time` | float | `s` | Simulation clock (`10.0` – `1800.0`) |
| `scenario` | string | — | `normal`, `congestion`, or `incident` |
| `edge_id` | string | — | Non-internal SUMO edge ID (`20` edges) |
| `vehicle_count` | int | `vehicles` | Vehicles on the edge in the step |
| `average_speed` | float | `m/s` | Mean vehicle speed (`0.0` when empty or stopped) |
| `traffic_flow` | float | `veh/h` | `density * (average_speed * 3.6)` |
| `density` | float | `veh/km` | `vehicle_count / edge_length_km` |
| `occupancy` | float | `%` | Percentage of edge occupied (`0.0 – 100.0`) |
| `waiting_time` | float | `s` | Total halting waiting time on the edge |

---

## 2. Preprocessing & Conditional TimeGAN

- **Leakage-Safe Splitting (`preprocessing/preprocess.py`):** Splits strictly by complete simulation run (`9` training runs = `28,260` windows vs. `3` unseen held-out test runs = `9,420` windows, `seq_len = 24`, `stride = 1`).
- **Skew & Zero-Inflation Handling:**
  - `np.log1p` + `MinMaxScaler(0, 1)` applied to `traffic_flow`, `density`, and `waiting_time` (fit strictly on training runs; `log1p(0) = 0`).
  - **4 Learned Zero-Indicator Channels** (`vehicle_count`, `average_speed`, `traffic_flow`, `waiting_time`) trained jointly inside `ConditionalTimeGAN` (`34,547` parameters, `hidden_dim = 24`) to preserve exact zeros and distinguish empty edges from occupied stopped queues.
- **3-Stage Training (`training/train_timegan.py`):** `15` reconstruction epochs → `15` supervised epochs → `20` joint adversarial epochs with sequence-diversity moment loss and Generator latent temporal supervision. Best validation checkpoint ([timegan_full_v1.pt](models/checkpoints/timegan_full_v1.pt)) selected at Joint Epoch `10` (`best_val_moment_loss = 0.3517`).

---

## 3. Evaluation Results

### Statistical & Structural Fidelity (`evaluation/evaluation_report.md`)
- **Validity:** `0` NaNs, `0` Infs, `0` negative values, `0` out-of-bounds occupancy values, and `0.00e+00` scaler roundtrip error.
- **Correlation Matrix Frobenius Distance (`corr_frobenius_diff`):** `0.8198` (`normal`), `0.7098` (`congestion`), `0.8322` (`incident`).
- **Physical Relationships:** All `12` `(scenario, pair)` correlations match physical signs (`vehicle_count vs density` `0.949–0.996`, `waiting_time vs average_speed` `-0.383` to `-0.438`, `average_speed vs traffic_flow` `+0.294` to `+0.517`).

### Downstream Utility — TSTR v2 (`evaluation/tstr_v2_report.md`)
Next-step `vehicle_count` prediction (`NextStepVehiclePredictor` GRU) evaluated on `9,420` unseen held-out real test sequences:

| Experiment / Regime | Train Seqs | Updates | `normal` R² | `congestion` R² | `incident` R² | Pooled R² | Macro R² |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Persistence (`t-1`)** | 0 | 0 | `0.6235` | `0.9845` | `0.9180` | `0.9780` | `0.8420` |
| **A: TRTR (Real 3k)** | 3,000 | 1,000 | `0.6983` | `0.9760` | `0.9345` | `0.9741` | `0.8696` |
| **A: TSTR (Syn 3k)** | 3,000 | 1,000 | `0.5712` | `0.9555` | `0.8885` | `0.9543` | `0.8051` |
| **B: TRTR (Real Full)** | 28,260 | 4,500 | `0.8423` | `0.9956` | `0.9672` | `0.9924` | `0.9350` |
| **B: TSTR (Syn 3k)** | 3,000 | 4,500 | `0.5912` | `0.9790` | `0.9112` | `0.9732` | `0.8272` |

---

## 4. FastAPI Backend & React Dashboard

### API Endpoints (`backend/main.py`)
- `GET /health` — API, TimeGAN checkpoint, and SQLite status
- `GET /scenarios` — SUMO scenario metadata
- `GET /metrics` — Statistical (`metrics.csv`) and TSTR v2 (`tstr_v2_metrics.csv`) metrics
- `POST /generate` — Generates synthetic CSVs via `timegan_full_v1.pt` and persists jobs to SQLite (`backend/flowsynth.db`)
- `GET /jobs` — Lists recorded generation jobs
- `GET /datasets` & `GET /datasets/{dataset_name}/download` — Lists and safely downloads real/synthetic CSVs
- `GET /experiments` — Lists checkpoints, training histories, and evaluation reports
- `GET /docs` — Interactive Swagger UI

### React Dashboard (`frontend/`)
Six responsive views built with a clean light-mode design system (`#28CB8B` primary green, `#263238` charcoal, `#F5F7FA` neutral background, `#FFFFFF` cards, `#2194F3` info blue):
- **Overview** · **Generate Data** · **Traffic Analytics** · **Model Evaluation** · **Datasets** · **Generation History**

---

## 5. Running the Project (WSL2 Ubuntu)

### Start the Full Stack (2 Terminals)

**Terminal 1 — FastAPI Backend (`http://localhost:8000`):**
```bash
source ~/.venvs/flowsynth/bin/activate
cd /mnt/d/FlowSynth-AI
uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
```

**Terminal 2 — React + Vite Frontend (`http://localhost:5173`):**
```bash
cd /mnt/d/FlowSynth-AI/frontend
npm install
npm run dev -- --host 0.0.0.0
```

*(From Windows PowerShell, prefix commands with `wsl -d Ubuntu -- bash -c "..."`.)*

### Pipeline & Verification CLI Commands

```bash
source ~/.venvs/flowsynth/bin/activate
cd /mnt/d/FlowSynth-AI

# 1. Validate all 12 SUMO datasets
python -m data_collection.validate

# 2. Verify leakage-safe preprocessing
python -m preprocessing.preprocess

# 3. Train Conditional TimeGAN (full 15/15/20 epochs)
python -m training.train_timegan --checkpoint-name timegan_full_v1.pt

# 4. Generate synthetic sequences
python -m generation.generate --checkpoint models/checkpoints/timegan_full_v1.pt --num-sequences 1000 --output-path data/synthetic/synthetic_full_v1_3k.csv

# 5. Evaluate statistical fidelity & TSTR v2 utility
python -m evaluation.evaluate --checkpoint models/checkpoints/timegan_full_v1.pt --synthetic-csv data/synthetic/synthetic_full_v1.csv
python -m evaluation.tstr_v2

# 6. Run automated FastAPI backend tests
python -m backend.test_api
```
