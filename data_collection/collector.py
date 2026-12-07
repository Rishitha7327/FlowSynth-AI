"""TraCI traffic telemetry collector for SUMO simulations."""

from pathlib import Path
from typing import Dict, List

import pandas as pd
import traci


DATASET_COLUMNS = [
    "simulation_time",
    "scenario",
    "edge_id",
    "vehicle_count",
    "average_speed",
    "traffic_flow",
    "density",
    "occupancy",
    "waiting_time",
]


class TrafficDataCollector:
    """Collects per-edge traffic measurements from an active TraCI session."""

    def __init__(self, scenario_name: str) -> None:
        self.scenario_name = scenario_name
        self._records: List[Dict[str, object]] = []
        self._edge_lengths_km: Dict[str, float] = {}

    def _initialize_edges(self) -> None:
        """Discover non-internal road edges and cache their lengths in km."""
        edge_ids = sorted(
            eid for eid in traci.edge.getIDList() if not eid.startswith(":")
        )
        for eid in edge_ids:
            length_m = float(traci.lane.getLength(f"{eid}_0"))
            self._edge_lengths_km[eid] = length_m / 1000.0

    def sample(self, simulation_time: float) -> None:
        """Record traffic measurements for all road edges at the current step."""
        if not self._edge_lengths_km:
            self._initialize_edges()

        for edge_id, length_km in self._edge_lengths_km.items():
            vehicle_count = int(traci.edge.getLastStepVehicleNumber(edge_id))

            if vehicle_count == 0:
                avg_speed = 0.0
                density = 0.0
                traffic_flow = 0.0
                occupancy = 0.0
                waiting_time = 0.0
            else:
                raw_speed = float(traci.edge.getLastStepMeanSpeed(edge_id))
                avg_speed = max(0.0, raw_speed)
                density = vehicle_count / length_km if length_km > 0.0 else 0.0
                traffic_flow = density * (avg_speed * 3.6)
                raw_occupancy = float(traci.edge.getLastStepOccupancy(edge_id))
                occupancy = max(0.0, raw_occupancy * 100.0)
                raw_wait = float(traci.edge.getWaitingTime(edge_id))
                waiting_time = max(0.0, raw_wait)

            self._records.append(
                {
                    "simulation_time": round(simulation_time, 2),
                    "scenario": self.scenario_name,
                    "edge_id": edge_id,
                    "vehicle_count": vehicle_count,
                    "average_speed": round(avg_speed, 4),
                    "traffic_flow": round(traffic_flow, 4),
                    "density": round(density, 4),
                    "occupancy": round(occupancy, 4),
                    "waiting_time": round(waiting_time, 4),
                }
            )

    def to_dataframe(self) -> pd.DataFrame:
        """Return collected records as a DataFrame with canonical column order."""
        if not self._records:
            return pd.DataFrame(columns=DATASET_COLUMNS)
        return pd.DataFrame(self._records, columns=DATASET_COLUMNS)

    def save_csv(self, output_path: Path) -> Path:
        """Persist collected records to CSV, creating parent directories if needed."""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df = self.to_dataframe()
        df.to_csv(output_path, index=False)
        return output_path
