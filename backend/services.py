"""Backend service helpers reusing existing FlowSynth AI modules."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pandas as pd

from backend.database import JobRepository
from generation.generate import generate_synthetic_sequences
from simulation.config import PROJECT_ROOT, SimulationConfig


DEFAULT_CHECKPOINT_PATH = PROJECT_ROOT / "models" / "checkpoints" / "timegan_full_v1.pt"
DATA_DIR = PROJECT_ROOT / "data"
EVAL_DIR = PROJECT_ROOT / "evaluation"
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"
CHECKPOINTS_DIR = PROJECT_ROOT / "models" / "checkpoints"


def _count_csv_rows(csv_path: Path) -> int:
    with csv_path.open("r", encoding="utf-8") as fh:
        return max(0, sum(1 for _ in fh) - 1)


def get_scenarios_metadata() -> List[Dict[str, Any]]:
    sim_cfg = SimulationConfig()
    return [
        {
            "name": spec.name,
            "seed": spec.seed,
            "description": spec.description,
            "sumocfg_path": str(spec.sumocfg_path.relative_to(PROJECT_ROOT)),
            "output_filename": spec.output_filename,
            "has_incident": spec.incident is not None,
        }
        for spec in sim_cfg.scenarios.values()
    ]


def load_evaluation_metrics() -> Dict[str, Any]:
    stat_path = EVAL_DIR / "metrics.csv"
    tstr_path = EVAL_DIR / "tstr_v2_metrics.csv"
    if not stat_path.exists():
        raise FileNotFoundError(f"Statistical metrics not found: {stat_path}")
    if not tstr_path.exists():
        raise FileNotFoundError(f"TSTR v2 metrics not found: {tstr_path}")

    stat_df = pd.read_csv(stat_path)
    tstr_df = pd.read_csv(tstr_path)
    return {
        "statistical_metrics": stat_df.to_dict(orient="records"),
        "tstr_v2_metrics": tstr_df.to_dict(orient="records"),
        "statistical_source": str(stat_path.relative_to(PROJECT_ROOT)),
        "tstr_v2_source": str(tstr_path.relative_to(PROJECT_ROOT)),
    }


def discover_datasets() -> Tuple[List[Dict[str, Any]], Dict[str, Path]]:
    """Discover real and synthetic CSVs under data/ (excluding backups/)."""
    items: List[Dict[str, Any]] = []
    registry: Dict[str, Path] = {}

    candidates: List[Tuple[str, Path]] = []
    for p in sorted(DATA_DIR.glob("*.csv")):
        candidates.append(("real_baseline", p))
    runs_dir = DATA_DIR / "runs"
    if runs_dir.exists():
        for p in sorted(runs_dir.glob("*.csv")):
            candidates.append(("real_seeded", p))
    syn_dir = DATA_DIR / "synthetic"
    if syn_dir.exists():
        for p in sorted(syn_dir.glob("*.csv")):
            candidates.append(("synthetic", p))

    for category, path in candidates:
        dataset_name = path.name
        if dataset_name in registry:
            dataset_name = f"{category}_{path.name}"
        registry[dataset_name] = path.resolve()
        items.append(
            {
                "dataset_name": dataset_name,
                "category": category,
                "relative_path": str(path.relative_to(PROJECT_ROOT)),
                "size_bytes": path.stat().st_size,
                "row_count": _count_csv_rows(path),
            }
        )

    return items, registry


def resolve_dataset_path(dataset_name: str) -> Path:
    """Safely resolve a dataset CSV path by exact registered filename."""
    if "/" in dataset_name or "\\" in dataset_name or ".." in dataset_name:
        raise ValueError("Invalid dataset name.")
    _, registry = discover_datasets()
    if dataset_name not in registry:
        raise FileNotFoundError(f"Dataset '{dataset_name}' not found.")
    return registry[dataset_name]


def list_experiments() -> Dict[str, List[Dict[str, Any]]]:
    checkpoints: List[Dict[str, Any]] = []
    if CHECKPOINTS_DIR.exists():
        for p in sorted(CHECKPOINTS_DIR.glob("*.pt")):
            checkpoints.append(
                {
                    "name": p.name,
                    "relative_path": str(p.relative_to(PROJECT_ROOT)),
                    "size_bytes": p.stat().st_size,
                }
            )

    training_experiments: List[Dict[str, Any]] = []
    if EXPERIMENTS_DIR.exists():
        for p in sorted(EXPERIMENTS_DIR.glob("*_history.json")):
            payload = json.loads(p.read_text(encoding="utf-8"))
            training_experiments.append(
                {
                    "name": p.stem,
                    "relative_path": str(p.relative_to(PROJECT_ROOT)),
                    "config": payload.get("config"),
                    "parameter_summary": payload.get("parameter_summary"),
                    "training_duration_sec": payload.get("training_duration_sec"),
                    "best_val_moment_loss": payload.get("best_val_moment_loss"),
                    "final_joint": (payload.get("loss_history", {}).get("joint") or [None])[-1],
                }
            )

    evaluation_reports: List[Dict[str, Any]] = []
    if EVAL_DIR.exists():
        for p in sorted(EVAL_DIR.iterdir()):
            if p.suffix in {".md", ".csv"}:
                evaluation_reports.append(
                    {
                        "name": p.name,
                        "relative_path": str(p.relative_to(PROJECT_ROOT)),
                        "size_bytes": p.stat().st_size,
                    }
                )

    return {
        "checkpoints": checkpoints,
        "training_experiments": training_experiments,
        "evaluation_reports": evaluation_reports,
    }


def run_generation_job(
    repo: JobRepository,
    scenario: str,
    num_sequences: int,
    seed: int,
    checkpoint_path: Path = DEFAULT_CHECKPOINT_PATH,
) -> Dict[str, Any]:
    """Create a SQLite job, run TimeGAN generation, and persist result metadata."""
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    job_id = uuid.uuid4().hex[:12]
    repo.create_job(job_id=job_id, scenario=scenario, num_sequences=num_sequences)

    try:
        _, df = generate_synthetic_sequences(
            checkpoint_path=checkpoint_path,
            scenarios=[scenario],
            num_sequences_per_scenario=num_sequences,
            seed=seed,
            device="cpu",
        )
        out_name = f"api_{scenario}_{job_id}.csv"
        out_path = DATA_DIR / "synthetic" / out_name
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_path, index=False)

        return repo.complete_job(
            job_id=job_id,
            output_file=str(out_path.relative_to(PROJECT_ROOT)),
            dataset_name=out_name,
            row_count=len(df),
        )
    except Exception as exc:
        repo.fail_job(job_id=job_id, error_message=str(exc))
        raise
