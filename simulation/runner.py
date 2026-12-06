"""TraCI simulation runner for FlowSynth AI scenarios."""

import logging
import os
from pathlib import Path
from typing import Callable, Optional

import traci
from traci.exceptions import FatalTraCIError, TraCIException

from simulation.config import IncidentConfig, ScenarioSpec

if "SUMO_HOME" not in os.environ and Path("/usr/share/sumo").exists():
    os.environ["SUMO_HOME"] = "/usr/share/sumo"

logger = logging.getLogger(__name__)

StepCallback = Callable[[float], None]


class SumoSimulationRunner:
    """Manages SUMO lifecycle, controlled incidents, and step-by-step execution."""

    def __init__(
        self,
        sumo_binary: str = "sumo",
        sample_interval: int = 10,
        max_steps: int = 1800,
    ) -> None:
        if sample_interval <= 0:
            raise ValueError("sample_interval must be a positive integer.")
        if max_steps <= 0:
            raise ValueError("max_steps must be a positive integer.")
        self.sumo_binary = sumo_binary
        self.sample_interval = sample_interval
        self.max_steps = max_steps

    def run(
        self,
        scenario: ScenarioSpec,
        on_sample: StepCallback,
        seed_override: Optional[int] = None,
    ) -> int:
        """Execute a SUMO scenario via TraCI and invoke on_sample at fixed intervals.

        Returns the number of simulation steps executed.
        """
        if not scenario.sumocfg_path.exists():
            raise FileNotFoundError(
                f"SUMO config not found for '{scenario.name}': {scenario.sumocfg_path}"
            )

        seed = seed_override if seed_override is not None else scenario.seed
        sumo_cmd = [
            self.sumo_binary,
            "-c",
            str(scenario.sumocfg_path),
            "--seed",
            str(seed),
            "--no-step-log",
            "true",
            "--duration-log.disable",
            "true",
        ]

        incident_active = False
        steps_executed = 0

        logger.info(
            "Starting SUMO scenario '%s' (seed=%d, binary=%s)",
            scenario.name,
            seed,
            self.sumo_binary,
        )

        traci.start(sumo_cmd)
        try:
            while steps_executed < self.max_steps:
                if traci.simulation.getMinExpectedNumber() <= 0 and steps_executed > 0:
                    logger.info("No vehicles remaining; ending simulation early at step %d.", steps_executed)
                    break

                traci.simulationStep()
                steps_executed += 1
                sim_time = float(traci.simulation.getTime())

                if scenario.incident is not None:
                    incident_active = self._update_incident_state(
                        scenario.incident, sim_time, incident_active
                    )

                if int(round(sim_time)) % self.sample_interval == 0:
                    on_sample(sim_time)

        except (TraCIException, FatalTraCIError) as exc:
            logger.error("TraCI error during scenario '%s': %s", scenario.name, exc)
            raise
        finally:
            try:
                traci.close(wait=False)
            except Exception as close_exc:
                logger.warning("Ignoring error while closing TraCI: %s", close_exc)

        logger.info(
            "Completed scenario '%s' after %d steps.", scenario.name, steps_executed
        )
        return steps_executed

    @staticmethod
    def _update_incident_state(
        incident: IncidentConfig, sim_time: float, is_active: bool
    ) -> bool:
        """Activate or clear the lane-closure incident based on simulation time."""
        blocker_id = "__incident_blocker"
        route_id = "__incident_route"

        if not is_active and incident.start_time <= sim_time < incident.end_time:
            # Model the lane closure with a stopped vehicle so turning connections
            # to/from closed_lane_id remain valid in SUMO's routing graph.
            closed_lane_idx = int(incident.closed_lane_id.rsplit("_", 1)[-1])
            if route_id not in traci.route.getIDList():
                traci.route.add(route_id, [incident.edge_id])
            if blocker_id not in traci.vehicle.getIDList():
                traci.vehicle.add(
                    vehID=blocker_id,
                    routeID=route_id,
                    typeID="passenger",
                    depart="now",
                    departLane=str(closed_lane_idx),
                    departPos="150.0",
                    departSpeed="0",
                )
                traci.vehicle.setStop(
                    vehID=blocker_id,
                    edgeID=incident.edge_id,
                    pos=155.0,
                    laneIndex=closed_lane_idx,
                    duration=max(1.0, incident.end_time - sim_time),
                )
            traci.lane.setMaxSpeed(incident.open_lane_id, incident.reduced_speed_mps)
            logger.info(
                "Incident activated at t=%.1fs on %s (closed=%s, speed=%.2f m/s).",
                sim_time,
                incident.edge_id,
                incident.closed_lane_id,
                incident.reduced_speed_mps,
            )
            return True

        if is_active and sim_time >= incident.end_time:
            if blocker_id in traci.vehicle.getIDList():
                traci.vehicle.remove(blocker_id)
            traci.lane.setMaxSpeed(incident.open_lane_id, incident.restored_speed_mps)
            logger.info(
                "Incident cleared at t=%.1fs on %s (capacity restored).",
                sim_time,
                incident.edge_id,
            )
            return False

        return is_active
