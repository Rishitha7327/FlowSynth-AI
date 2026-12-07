"""CLI entrypoint for running SUMO scenarios and collecting traffic CSVs."""

import argparse
import logging
from pathlib import Path
from typing import Dict, List

from data_collection.collector import TrafficDataCollector
from simulation.config import SimulationConfig
from simulation.runner import SumoSimulationRunner


def run_scenarios(
    scenario_names: List[str],
    config: SimulationConfig,
    seed_override: int | None = None,
    seeds: List[int] | None = None,
    runs_dir: Path | None = None,
) -> Dict[str, Path]:
    """Run one or more SUMO scenarios and return output CSV paths."""
    runner = SumoSimulationRunner(
        sumo_binary=config.sumo_binary,
        sample_interval=config.sample_interval,
        max_steps=config.max_steps,
    )
    target_dir = runs_dir if runs_dir is not None else config.data_dir
    target_dir.mkdir(parents=True, exist_ok=True)
    outputs: Dict[str, Path] = {}

    for name in scenario_names:
        if name not in config.scenarios:
            available = ", ".join(config.scenarios.keys())
            raise ValueError(f"Unknown scenario '{name}'. Available: {available}")

        spec = config.scenarios[name]
        seed_list = seeds if seeds else [seed_override if seed_override is not None else spec.seed]

        for run_seed in seed_list:
            collector = TrafficDataCollector(scenario_name=spec.name)
            steps = runner.run(spec, on_sample=collector.sample, seed_override=run_seed)
            if runs_dir is not None or seeds is not None:
                out_path = target_dir / f"{spec.name}_seed_{run_seed}.csv"
                key = f"{spec.name}_seed_{run_seed}"
            else:
                out_path = target_dir / spec.output_filename
                key = spec.name

            collector.save_csv(out_path)
            df = collector.to_dataframe()
            logging.info(
                "Saved %d rows (%d steps, seed=%d) for '%s' -> %s",
                len(df),
                steps,
                run_seed,
                spec.name,
                out_path,
            )
            outputs[key] = out_path

    return outputs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run FlowSynth AI SUMO traffic simulations and collect datasets."
    )
    parser.add_argument(
        "--scenarios",
        nargs="+",
        default=["normal", "congestion", "incident"],
        help="Scenarios to run (default: normal congestion incident).",
    )
    parser.add_argument(
        "--sample-interval",
        type=int,
        default=10,
        help="Sampling interval in simulation seconds (default: 10).",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=1800,
        help="Maximum simulation steps in seconds (default: 1800).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional random seed override applied to selected scenarios.",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=None,
        help="Optional list of seeds; saves each run as <scenario>_seed_<seed>.csv.",
    )
    parser.add_argument(
        "--gui",
        action="store_true",
        help="Use sumo-gui instead of headless sumo.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional output directory (default: <project_root>/data).",
    )
    parser.add_argument(
        "--runs-dir",
        type=Path,
        default=None,
        help="Optional directory for multi-seed run CSVs (e.g. data/runs).",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = parse_args()
    config = SimulationConfig(
        sumo_binary="sumo-gui" if args.gui else "sumo",
        sample_interval=args.sample_interval,
        max_steps=args.max_steps,
    )
    if args.output_dir is not None:
        config.data_dir = args.output_dir

    run_scenarios(
        args.scenarios,
        config,
        seed_override=args.seed,
        seeds=args.seeds,
        runs_dir=args.runs_dir,
    )


if __name__ == "__main__":
    main()
