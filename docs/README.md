# FlowSynth AI — Phase 1: SUMO Simulation & Data Collection

## 1. Network Design

The SUMO road network (`simulation/network/network.net.xml`, built with `netconvert` from `nodes.nod.xml` and `edges.edg.xml`) models a 3-intersection urban arterial corridor with north–south cross-streets:

- **Main East–West Arterial (`W ↔ J1 ↔ J2 ↔ J3 ↔ E`):** 300 m segments, 2 lanes per direction, 50 km/h (`13.89 m/s`) speed limit.
- **Signalized Intersections:** `J1` (`0, 0`), `J2` (`300, 0`), and `J3` (`600, 0`), each controlled by SUMO-generated traffic lights.
- **Cross-Streets (`N1/S1`, `N2/S2`, `N3/S3`):** 250 m segments, 1 lane per direction, 40 km/h (`11.11 m/s`) speed limit.
- **Total Directed Edges:** 20 non-internal road edges (`W_J1`, `J1_J2`, `J2_J3`, `J3_E`, `E_J3`, `J3_J2`, `J2_J1`, `J1_W`, and 12 cross-street edges).

---

## 2. Scenario Definitions

All scenarios run for `1800` simulation seconds (`step-length = 1.0 s`) with distinct random seeds for repeatability:

| Scenario | Seed | Config File | Demand & Mechanism |
|---|---:|---|---|
| `normal` | `42` | `simulation/scenarios/normal.sumocfg` | Regular urban demand (~420–450 veh/h arterial, 140 veh/h cross-streets, 60–80 veh/h turns). |
| `congestion` | `101` | `simulation/scenarios/congestion.sumocfg` | High demand (~1550–1650 veh/h arterial, 360 veh/h cross-streets, 180–240 veh/h turns) exceeding signal capacity. |
| `incident` | `202` | `simulation/scenarios/incident.sumocfg` | Moderate-high demand (900 veh/h EB, 500 veh/h WB) with a TraCI-controlled stalled vehicle on `J1_J2_1` (`pos=155m`) and speed drop to `4.17 m/s` (15 km/h) on `J1_J2_0` during `t = 300..1200s`, restoring capacity at `t = 1200s`. |

---

## 3. How to Run Simulations

Activate the WSL2 virtual environment and navigate to the project root:

```bash
source ~/.venvs/flowsynth/bin/activate
cd /mnt/d/FlowSynth-AI
```

Run all three scenarios:

```bash
python -m data_collection.run_pipeline
```

Run specific scenarios or override parameters:

```bash
python -m data_collection.run_pipeline --scenarios normal incident --sample-interval 10 --max-steps 1800
python -m data_collection.run_pipeline --scenarios normal --gui
```

Validate the generated CSV datasets:

```bash
python -m data_collection.validate
```

---

## 4. Data Collection & Dataset Schema

`simulation/runner.py` (`SumoSimulationRunner`) executes SUMO via TraCI step-by-step and invokes `data_collection/collector.py` (`TrafficDataCollector`) every `sample_interval` seconds (default `10 s`, yielding `180` sample steps × `20` edges = `3,600` rows per scenario).

Outputs are saved to:
- `data/normal_traffic.csv`
- `data/congestion_traffic.csv`
- `data/incident_traffic.csv`

### Columns and Units

| Column | Type | Unit | Definition |
|---|---|---|---|
| `simulation_time` | float | `s` | Current SUMO simulation clock (`traci.simulation.getTime()`). |
| `scenario` | string | — | Scenario name (`normal`, `congestion`, `incident`). |
| `edge_id` | string | — | Non-internal SUMO edge identifier. |
| `vehicle_count` | int | `vehicles` | Vehicles on the edge in the last step (`traci.edge.getLastStepVehicleNumber`). |
| `average_speed` | float | `m/s` | Mean vehicle speed (`traci.edge.getLastStepMeanSpeed`); `0.0` when `vehicle_count == 0`. |
| `traffic_flow` | float | `veh/h` | Fundamental flow `density * (average_speed * 3.6)`; `0.0` when `vehicle_count == 0`. |
| `density` | float | `veh/km` | `vehicle_count / edge_length_km`. |
| `occupancy` | float | `%` | Percentage of edge length occupied (`traci.edge.getLastStepOccupancy * 100`); `0.0` when `vehicle_count == 0`. |
| `waiting_time` | float | `s` | Total halting waiting time on the edge (`traci.edge.getWaitingTime`); `0.0` when `vehicle_count == 0`. |

---

## 5. Validation Results

Verified via `python -m data_collection.validate` (report saved to `data/validation_report.md`):

- **Integrity:** All 3 CSVs contain `3,600` observations across `180` simulation steps, with `0` missing values, `0` duplicate records, and `0` negative values.
- **Network-Wide Comparison:**
  - `normal`: mean `2.91` veh/edge, `8.97 m/s` (non-empty), `314.3 veh/h`, `10.71 veh/km`, `3.23%` occupancy, `13.92 s` waiting time.
  - `congestion`: mean `16.33` veh/edge, `6.26 m/s` (non-empty), `621.5 veh/h`, `59.88 veh/km`, `17.99%` occupancy, `309.99 s` waiting time.
  - `incident`: mean `5.55` veh/edge, `8.05 m/s` (non-empty), `440.7 veh/h`, `20.04 veh/km`, `5.56%` occupancy, `30.48 s` waiting time.
- **Localized Incident Impact (`t = 300..1190s`):**
  - `J1_J2`: mean speed dropped from `8.56 m/s` (`normal`) to `2.68 m/s` (`incident`), occupancy rose from `4.32%` to `26.31%`, and waiting time rose from `27.74 s` to `77.99 s`.
  - Upstream `W_J1`: mean speed dropped from `8.63 m/s` to `5.64 m/s`, occupancy rose from `5.07%` to `13.22%`, and waiting time rose from `38.58 s` to `121.00 s`.
