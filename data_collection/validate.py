"""Validation and comparative analysis for collected SUMO traffic datasets."""

import argparse
from pathlib import Path
from typing import Dict, List

import pandas as pd

from preprocessing.preprocess import load_feature_bounds
from simulation.config import PROJECT_ROOT


NUMERIC_COLUMNS = [
    "simulation_time",
    "vehicle_count",
    "average_speed",
    "traffic_flow",
    "density",
    "occupancy",
    "waiting_time",
]

SCENARIO_FILES = {
    "normal": "normal_traffic.csv",
    "congestion": "congestion_traffic.csv",
    "incident": "incident_traffic.csv",
}


def _discover_all_datasets(data_dir: Path) -> List[tuple[str, str, Path]]:
    """Discover the 3 baseline CSVs and all seeded CSVs in data_dir/runs/."""
    datasets: List[tuple[str, str, Path]] = []
    for scenario, filename in SCENARIO_FILES.items():
        path = data_dir / filename
        if not path.exists():
            raise FileNotFoundError(f"Expected baseline dataset not found: {path}")
        datasets.append((scenario, filename, path))

    runs_dir = data_dir / "runs"
    if runs_dir.exists():
        for path in sorted(runs_dir.glob("*.csv")):
            prefix = path.name.split("_", 1)[0]
            if prefix in SCENARIO_FILES:
                datasets.append((prefix, f"runs/{path.name}", path))
    return datasets


def validate_datasets(data_dir: Path) -> str:
    """Validate all baseline and seeded scenario CSVs in data_dir."""
    datasets = _discover_all_datasets(data_dir)
    bounds = load_feature_bounds()
    frames: Dict[str, pd.DataFrame] = {}
    all_runs: List[tuple[str, str, pd.DataFrame]] = []

    for scenario, label, path in datasets:
        df = pd.read_csv(path)
        all_runs.append((scenario, label, df))
        if label == SCENARIO_FILES.get(scenario):
            frames[scenario] = df

    lines: List[str] = [
        "# FlowSynth AI — Traffic Dataset Validation Report",
        "",
        f"Validated **{len(all_runs)} datasets** (3 baseline + {len(all_runs) - 3} seeded runs).",
        "",
        "## 1. Per-File Dataset Integrity & Occupancy Units (All 12 Runs)",
        "",
        "| Dataset | Scenario | Rows | Steps | Missing | Duplicates | Negatives | Out-of-Range | Occupancy Range (%) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]

    for scenario, label, df in all_runs:
        obs = len(df)
        steps = int(df["simulation_time"].nunique())
        missing = int(df.isna().sum().sum())
        dupes = int(
            df.duplicated(subset=["scenario", "simulation_time", "edge_id"]).sum()
        )
        negatives = int((df[NUMERIC_COLUMNS] < 0).sum().sum())
        oob = 0
        for fname, (min_v, max_v) in bounds.items():
            if fname in df.columns:
                if min_v is not None:
                    oob += int((df[fname] < min_v).sum())
                if max_v is not None:
                    oob += int((df[fname] > max_v).sum())
        occ_min = float(df["occupancy"].min())
        occ_max = float(df["occupancy"].max())
        unit_tag = "pct" if occ_max > 1.0 else "FRACTION_ERR"
        lines.append(
            f"| {label} | {scenario} | {obs} | {steps} | {missing} | {dupes} | {negatives} | {oob} | {occ_min:.2f}–{occ_max:.2f} ({unit_tag}) |"
        )

    lines.extend(
        [
            "",
            "## 2. Speed Range & Vehicle Count Distribution",
            "",
            "| Scenario | Speed Min (m/s) | Speed Mean (non-empty, m/s) | Speed Max (m/s) | Veh Min | Veh Median | Veh P95 | Veh Max | Veh Mean |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )

    for scenario, df in frames.items():
        non_empty = df[df["vehicle_count"] > 0]
        mean_non_empty_speed = (
            float(non_empty["average_speed"].mean()) if len(non_empty) > 0 else 0.0
        )
        lines.append(
            f"| {scenario} | {df['average_speed'].min():.2f} | "
            f"{mean_non_empty_speed:.2f} | {df['average_speed'].max():.2f} | "
            f"{int(df['vehicle_count'].min())} | {df['vehicle_count'].median():.1f} | "
            f"{df['vehicle_count'].quantile(0.95):.1f} | {int(df['vehicle_count'].max())} | "
            f"{df['vehicle_count'].mean():.2f} |"
        )

    lines.extend(
        [
            "",
            "## 3. Scenario Comparison (Network-Wide Means)",
            "",
            "| Scenario | Mean Veh/Edge | Mean Speed (non-empty, m/s) | Mean Flow (veh/h) | Mean Density (veh/km) | Mean Occupancy (%) | Mean Waiting Time (s) |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )

    for scenario, df in frames.items():
        non_empty = df[df["vehicle_count"] > 0]
        mean_speed = (
            float(non_empty["average_speed"].mean()) if len(non_empty) > 0 else 0.0
        )
        lines.append(
            f"| {scenario} | {df['vehicle_count'].mean():.2f} | {mean_speed:.2f} | "
            f"{df['traffic_flow'].mean():.1f} | {df['density'].mean():.2f} | "
            f"{df['occupancy'].mean():.2f} | {df['waiting_time'].mean():.2f} |"
        )

    # Incident localized check on J1_J2 and upstream W_J1 during t=[300, 1200)
    inc_df = frames["incident"]
    norm_df = frames["normal"]
    lines.extend(
        [
            "",
            "## 4. Incident Impact Check (`J1_J2` & Upstream `W_J1`, `t = 300..1190s`)",
            "",
            "| Edge | Scenario | Mean Speed (non-empty, m/s) | Mean Occupancy (%) | Mean Waiting Time (s) |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for edge in ("J1_J2", "W_J1"):
        for sc_name, sc_df in (("normal", norm_df), ("incident", inc_df)):
            sub = sc_df[
                (sc_df["edge_id"] == edge)
                & (sc_df["simulation_time"] >= 300.0)
                & (sc_df["simulation_time"] < 1200.0)
            ]
            ne = sub[sub["vehicle_count"] > 0]
            spd = float(ne["average_speed"].mean()) if len(ne) > 0 else 0.0
            lines.append(
                f"| {edge} | {sc_name} | {spd:.2f} | "
                f"{sub['occupancy'].mean():.2f} | {sub['waiting_time'].mean():.2f} |"
            )

    return "\n".join(lines) + "\n"


def validate_runs_dir(runs_dir: Path, expected_steps: int = 180, expected_edges: int = 20) -> str:
    """Validate all individual simulation run CSVs in runs_dir."""
    if not runs_dir.exists():
        raise FileNotFoundError(f"Runs directory not found: {runs_dir}")

    csv_files = sorted(runs_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No run CSV files found in: {runs_dir}")

    lines: List[str] = [
        "# FlowSynth AI — Multi-Seed Run Validation Report",
        "",
        "| Run File | Scenario | Rows | Steps | Edges/Step | Chronological | Missing | Dupes | Negatives | Status |",
        "|---|---|---:|---:|---:|:---:|---:|---:|---:|:---:|",
    ]

    for path in csv_files:
        df = pd.read_csv(path)
        obs = len(df)
        steps = int(df["simulation_time"].nunique())
        edges_per_step = df.groupby("simulation_time")["edge_id"].nunique()
        min_edges = int(edges_per_step.min()) if len(edges_per_step) else 0
        max_edges = int(edges_per_step.max()) if len(edges_per_step) else 0
        is_chrono = bool(df["simulation_time"].is_monotonic_increasing)
        missing = int(df.isna().sum().sum())
        dupes = int(df.duplicated(subset=["scenario", "simulation_time", "edge_id"]).sum())
        negatives = int((df[NUMERIC_COLUMNS] < 0).sum().sum())
        scenario = str(df["scenario"].iloc[0]) if obs > 0 else "unknown"

        ok = (
            steps == expected_steps
            and min_edges == expected_edges
            and max_edges == expected_edges
            and is_chrono
            and missing == 0
            and dupes == 0
            and negatives == 0
        )
        status = "PASS" if ok else "FAIL"
        lines.append(
            f"| {path.name} | {scenario} | {obs} | {steps} | {min_edges}-{max_edges} | "
            f"{is_chrono} | {missing} | {dupes} | {negatives} | {status} |"
        )
        if not ok:
            raise ValueError(f"Run validation failed for {path}")

    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate FlowSynth AI traffic CSVs.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=PROJECT_ROOT / "data",
        help="Directory containing scenario CSV files.",
    )
    parser.add_argument(
        "--runs-dir",
        type=Path,
        default=None,
        help="Optional directory containing multi-seed run CSV files to validate.",
    )
    parser.add_argument(
        "--report-path",
        type=Path,
        default=PROJECT_ROOT / "data" / "validation_report.md",
        help="Path to write the Markdown validation report.",
    )
    args = parser.parse_args()

    if args.runs_dir is not None:
        report = validate_runs_dir(args.runs_dir)
        print(report)
        return

    report = validate_datasets(args.data_dir)
    args.report_path.parent.mkdir(parents=True, exist_ok=True)
    args.report_path.write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
