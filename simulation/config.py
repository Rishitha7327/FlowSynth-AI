"""Configurable parameters for SUMO scenarios and TraCI execution."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional


PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class IncidentConfig:
    """Controlled capacity-reduction incident on a target road segment."""

    edge_id: str = "J1_J2"
    closed_lane_id: str = "J1_J2_1"
    open_lane_id: str = "J1_J2_0"
    reduced_speed_mps: float = 4.17
    restored_speed_mps: float = 13.89
    start_time: float = 300.0
    end_time: float = 1200.0


@dataclass(frozen=True)
class ScenarioSpec:
    """Definition of a single SUMO simulation scenario."""

    name: str
    sumocfg_path: Path
    output_filename: str
    seed: int
    description: str
    incident: Optional[IncidentConfig] = None


@dataclass
class SimulationConfig:
    """Top-level configuration for running SUMO simulations via TraCI."""

    sumo_binary: str = "sumo"
    step_length: float = 1.0
    sample_interval: int = 10
    max_steps: int = 1800
    data_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "data")
    scenarios: Dict[str, ScenarioSpec] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.scenarios:
            scenarios_dir = PROJECT_ROOT / "simulation" / "scenarios"
            self.scenarios = {
                "normal": ScenarioSpec(
                    name="normal",
                    sumocfg_path=scenarios_dir / "normal.sumocfg",
                    output_filename="normal_traffic.csv",
                    seed=42,
                    description="Regular urban demand with smooth intersection flow.",
                ),
                "congestion": ScenarioSpec(
                    name="congestion",
                    sumocfg_path=scenarios_dir / "congestion.sumocfg",
                    output_filename="congestion_traffic.csv",
                    seed=101,
                    description="High demand exceeding intersection capacity.",
                ),
                "incident": ScenarioSpec(
                    name="incident",
                    sumocfg_path=scenarios_dir / "incident.sumocfg",
                    output_filename="incident_traffic.csv",
                    seed=202,
                    description=(
                        "Lane closure and speed reduction on J1_J2 from t=300s to t=1200s."
                    ),
                    incident=IncidentConfig(),
                ),
            }
