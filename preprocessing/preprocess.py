"""Leakage-safe multi-run time-series preprocessing pipeline for FlowSynth AI."""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SCHEMA_PATH = Path(__file__).resolve().parent / "feature_schema.json"

BASELINE_SCENARIO_FILES: Dict[str, Tuple[str, int]] = {
    "normal": ("normal_traffic.csv", 42),
    "congestion": ("congestion_traffic.csv", 101),
    "incident": ("incident_traffic.csv", 202),
}

NUMERICAL_FEATURES: List[str] = [
    "vehicle_count",
    "average_speed",
    "traffic_flow",
    "density",
    "occupancy",
    "waiting_time",
]

LOG1P_FEATURES: List[str] = [
    "traffic_flow",
    "density",
    "waiting_time",
]

ZERO_INDICATOR_FEATURES: List[str] = [
    "vehicle_count",
    "average_speed",
    "traffic_flow",
    "waiting_time",
]

SCENARIO_ID_MAP: Dict[str, int] = {
    "normal": 0,
    "congestion": 1,
    "incident": 2,
}

_RUN_FILE_PATTERN = re.compile(r"^(normal|congestion|incident)_seed_(\d+)\.csv$")


def apply_forward_transforms(
    values: np.ndarray,
    feature_names: List[str],
    log1p_features: List[str],
) -> np.ndarray:
    """Apply log1p to specified columns, preserving exact zeros (log1p(0) == 0)."""
    out = values.astype(np.float64, copy=True)
    for fname in log1p_features:
        if fname in feature_names:
            idx = feature_names.index(fname)
            out[:, idx] = np.log1p(np.maximum(out[:, idx], 0.0))
    return out


def apply_inverse_transforms(
    values: np.ndarray,
    feature_names: List[str],
    log1p_features: List[str],
) -> np.ndarray:
    """Reverse log1p via expm1, preserving exact zeros (expm1(0) == 0)."""
    out = values.astype(np.float64, copy=True)
    for fname in log1p_features:
        if fname in feature_names:
            idx = feature_names.index(fname)
            out[..., idx] = np.expm1(out[..., idx])
    return out


@dataclass
class PreprocessedData:
    """Container for normalized TimeGAN sequences, zero indicators, and scaler."""

    train_sequences: np.ndarray
    val_sequences: np.ndarray
    train_zero_indicators: np.ndarray
    val_zero_indicators: np.ndarray
    train_scenarios: np.ndarray
    val_scenarios: np.ndarray
    train_scenario_onehot: np.ndarray
    val_scenario_onehot: np.ndarray
    train_edges: np.ndarray
    val_edges: np.ndarray
    train_run_ids: List[str]
    val_run_ids: List[str]
    scaler: MinMaxScaler
    feature_names: List[str]
    log1p_features: List[str]
    zero_indicator_features: List[str]
    seq_len: int

    def inverse_transform(
        self,
        scaled_sequences: np.ndarray,
        zero_mask: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Map scaled sequences (N, T, F) back to original physical units."""
        if scaled_sequences.ndim != 3:
            raise ValueError(
                f"Expected 3D array (N, T, F), got shape {scaled_sequences.shape}"
            )
        n_seq, seq_len, n_feat = scaled_sequences.shape
        flat = scaled_sequences.reshape(-1, n_feat)
        unscaled = self.scaler.inverse_transform(flat).reshape(n_seq, seq_len, n_feat)
        restored = apply_inverse_transforms(
            unscaled, self.feature_names, self.log1p_features
        )
        if zero_mask is not None:
            for z_idx, fname in enumerate(self.zero_indicator_features):
                if fname in self.feature_names:
                    f_idx = self.feature_names.index(fname)
                    restored[..., f_idx] = np.where(
                        zero_mask[..., z_idx] > 0.5, 0.0, restored[..., f_idx]
                    )
        return restored

    def get_transformation_metadata(self) -> Dict[str, object]:
        """Return serializable metadata describing all fitted preprocessing transforms."""
        return {
            "feature_names": list(self.feature_names),
            "log1p_features": list(self.log1p_features),
            "zero_indicator_features": list(self.zero_indicator_features),
            "scaler_feature_range": list(self.scaler.feature_range),
            "scaler_data_min": self.scaler.data_min_.tolist(),
            "scaler_data_max": self.scaler.data_max_.tolist(),
        }


def load_feature_bounds(
    schema_path: Path = DEFAULT_SCHEMA_PATH,
) -> Dict[str, Tuple[Optional[float], Optional[float]]]:
    """Load min_valid and max_valid bounds for numerical features from feature_schema.json."""
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    bounds: Dict[str, Tuple[Optional[float], Optional[float]]] = {}
    for feat in schema.get("numerical_features", []):
        name = str(feat["name"])
        min_v = float(feat["min_valid"]) if feat.get("min_valid") is not None else None
        max_v = float(feat["max_valid"]) if feat.get("max_valid") is not None else None
        bounds[name] = (min_v, max_v)
    return bounds


def _validate_single_run_df(
    df: pd.DataFrame,
    source_path: Path,
    expected_edges: Optional[List[str]] = None,
    feature_bounds: Optional[Dict[str, Tuple[Optional[float], Optional[float]]]] = None,
) -> List[str]:
    """Validate integrity, edge consistency, and invariants for one run CSV."""
    if df.isna().any().any():
        raise ValueError(f"Missing values detected in {source_path}")

    if df.duplicated(subset=["scenario", "simulation_time", "edge_id"]).any():
        raise ValueError(f"Duplicate (scenario, time, edge) rows in {source_path}")

    if (df[NUMERICAL_FEATURES] < 0).any().any():
        raise ValueError(f"Negative numerical values detected in {source_path}")

    bounds = feature_bounds if feature_bounds is not None else load_feature_bounds()
    for feat_name, (min_v, max_v) in bounds.items():
        if feat_name not in df.columns:
            continue
        col = df[feat_name]
        if min_v is not None and (col < min_v).any():
            raise ValueError(
                f"Feature '{feat_name}' below min_valid={min_v} in {source_path}: min={col.min()}"
            )
        if max_v is not None and (col > max_v).any():
            raise ValueError(
                f"Feature '{feat_name}' exceeds max_valid={max_v} in {source_path}: max={col.max()}"
            )

    if df["occupancy"].max() <= 1.0 and df["density"].max() > 10.0:
        raise ValueError(
            f"Inconsistent occupancy unit in {source_path}: max occupancy={df['occupancy'].max():.4f} "
            "appears to be fractional (0-1) instead of percentage (0-100)."
        )

    empty_nonzero_speed = df[(df["vehicle_count"] == 0) & (df["average_speed"] != 0.0)]
    if len(empty_nonzero_speed) > 0:
        raise ValueError(
            f"Found {len(empty_nonzero_speed)} empty-edge rows with non-zero speed in {source_path}"
        )

    edges = sorted(df["edge_id"].unique().tolist())
    if expected_edges is not None and edges != expected_edges:
        raise ValueError(f"Inconsistent edge set in {source_path}")

    edges_per_step = df.groupby("simulation_time")["edge_id"].nunique()
    if (edges_per_step != len(edges)).any():
        raise ValueError(f"Incomplete edge count per step in {source_path}")

    return edges


def load_all_runs(
    data_dir: Path,
    runs_dir: Optional[Path] = None,
) -> pd.DataFrame:
    """Load baseline scenario CSVs and any multi-seed runs in runs_dir."""
    frames: List[pd.DataFrame] = []
    expected_edges: Optional[List[str]] = None
    seen_run_ids: set[str] = set()
    feature_bounds = load_feature_bounds()

    for scenario, (filename, default_seed) in BASELINE_SCENARIO_FILES.items():
        path = data_dir / filename
        if not path.exists():
            raise FileNotFoundError(f"Expected baseline dataset not found: {path}")

        df = pd.read_csv(path)
        expected_edges = _validate_single_run_df(df, path, expected_edges, feature_bounds)
        run_id = f"{scenario}_seed_{default_seed}"
        df["run_id"] = run_id
        df["seed"] = default_seed
        seen_run_ids.add(run_id)
        frames.append(df.sort_values(["edge_id", "simulation_time"]).reset_index(drop=True))

    effective_runs_dir = runs_dir if runs_dir is not None else data_dir / "runs"
    if effective_runs_dir.exists():
        for path in sorted(effective_runs_dir.glob("*.csv")):
            match = _RUN_FILE_PATTERN.match(path.name)
            if not match:
                continue
            scenario, seed_str = match.group(1), match.group(2)
            seed = int(seed_str)
            run_id = f"{scenario}_seed_{seed}"
            if run_id in seen_run_ids:
                continue

            df = pd.read_csv(path)
            expected_edges = _validate_single_run_df(df, path, expected_edges, feature_bounds)
            df["run_id"] = run_id
            df["seed"] = seed
            seen_run_ids.add(run_id)
            frames.append(df.sort_values(["edge_id", "simulation_time"]).reset_index(drop=True))

    combined = pd.concat(frames, ignore_index=True)
    run_occ_max = combined.groupby("run_id")["occupancy"].max()
    if (run_occ_max > 5.0).any() and (run_occ_max <= 1.0).any():
        bad_runs = run_occ_max[run_occ_max <= 1.0].to_dict()
        raise ValueError(
            f"Mixed occupancy units detected across runs (expected 0-100%): {bad_runs}"
        )
    return combined


def _create_windows(
    values: np.ndarray,
    seq_len: int,
    stride: int,
) -> np.ndarray:
    """Slice a single chronologically ordered 2D series (T, F) into (W, seq_len, F)."""
    t_steps = values.shape[0]
    if t_steps < seq_len:
        return np.empty((0, seq_len, values.shape[1]), dtype=np.float32)

    windows = [
        values[start : start + seq_len]
        for start in range(0, t_steps - seq_len + 1, stride)
    ]
    return np.asarray(windows, dtype=np.float32)


def _one_hot(indices: np.ndarray, num_classes: int) -> np.ndarray:
    out = np.zeros((len(indices), num_classes), dtype=np.float32)
    if len(indices) > 0:
        out[np.arange(len(indices)), indices] = 1.0
    return out


def preprocess_datasets(
    data_dir: Path,
    runs_dir: Optional[Path] = None,
    seq_len: int = 24,
    stride: int = 1,
    val_runs_per_scenario: int = 1,
    log1p_features: Optional[List[str]] = None,
    zero_indicator_features: Optional[List[str]] = None,
) -> PreprocessedData:
    """Run leakage-safe run-level split, log1p + MinMax scaling, and TimeGAN windowing.

    Complete simulation runs (run_id) are partitioned per scenario so that held-out
    evaluation uses entirely unseen simulation runs. Forward log1p and MinMaxScaler(0, 1)
    are fit strictly on the training runs without clipping validation values.
    """
    if seq_len < 2:
        raise ValueError("seq_len must be >= 2.")
    if stride < 1:
        raise ValueError("stride must be >= 1.")
    if val_runs_per_scenario < 1:
        raise ValueError("val_runs_per_scenario must be >= 1.")

    active_log1p = list(LOG1P_FEATURES) if log1p_features is None else list(log1p_features)
    active_zero_ind = (
        list(ZERO_INDICATOR_FEATURES)
        if zero_indicator_features is None
        else list(zero_indicator_features)
    )
    zero_indices = [NUMERICAL_FEATURES.index(f) for f in active_zero_ind]

    df = load_all_runs(data_dir=data_dir, runs_dir=runs_dir)

    train_run_ids: List[str] = []
    val_run_ids: List[str] = []

    for scenario in sorted(SCENARIO_ID_MAP.keys()):
        scen_runs = (
            df[df["scenario"] == scenario][["run_id", "seed"]]
            .drop_duplicates()
            .sort_values("seed")
        )
        run_list = scen_runs["run_id"].tolist()
        if len(run_list) <= val_runs_per_scenario:
            raise ValueError(
                f"Scenario '{scenario}' has only {len(run_list)} run(s); "
                f"need > {val_runs_per_scenario} for run-level held-out split."
            )
        train_run_ids.extend(run_list[:-val_runs_per_scenario])
        val_run_ids.extend(run_list[-val_runs_per_scenario:])

    train_df = df[df["run_id"].isin(train_run_ids)]
    val_df = df[df["run_id"].isin(val_run_ids)]

    train_raw = train_df[NUMERICAL_FEATURES].to_numpy(dtype=np.float64)
    train_transformed = apply_forward_transforms(
        train_raw, NUMERICAL_FEATURES, active_log1p
    )
    scaler = MinMaxScaler(feature_range=(0.0, 1.0))
    scaler.fit(train_transformed)

    def _build_split(
        split_df: pd.DataFrame,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        seqs, zero_masks, scens, edges = [], [], [], []
        for (run_id, scenario, edge_id), group in split_df.groupby(
            ["run_id", "scenario", "edge_id"], sort=True
        ):
            raw = group.sort_values("simulation_time")[NUMERICAL_FEATURES].to_numpy(
                dtype=np.float64
            )
            transformed = apply_forward_transforms(
                raw, NUMERICAL_FEATURES, active_log1p
            )
            scaled = scaler.transform(transformed)
            windows = _create_windows(scaled, seq_len=seq_len, stride=stride)
            if len(windows) > 0:
                seqs.append(windows)
                if zero_indices:
                    z_raw = (raw[:, zero_indices] == 0.0).astype(np.float32)
                    z_windows = _create_windows(z_raw, seq_len=seq_len, stride=stride)
                else:
                    z_windows = np.empty((len(windows), seq_len, 0), dtype=np.float32)
                zero_masks.append(z_windows)
                scens.extend([SCENARIO_ID_MAP[str(scenario)]] * len(windows))
                edges.extend([str(edge_id)] * len(windows))
        return (
            np.concatenate(seqs, axis=0),
            np.concatenate(zero_masks, axis=0),
            np.asarray(scens, dtype=np.int64),
            np.asarray(edges),
        )

    train_seqs, train_z, train_scens, train_edges = _build_split(train_df)
    val_seqs, val_z, val_scens, val_edges = _build_split(val_df)

    num_classes = len(SCENARIO_ID_MAP)
    return PreprocessedData(
        train_sequences=train_seqs,
        val_sequences=val_seqs,
        train_zero_indicators=train_z,
        val_zero_indicators=val_z,
        train_scenarios=train_scens,
        val_scenarios=val_scens,
        train_scenario_onehot=_one_hot(train_scens, num_classes),
        val_scenario_onehot=_one_hot(val_scens, num_classes),
        train_edges=train_edges,
        val_edges=val_edges,
        train_run_ids=train_run_ids,
        val_run_ids=val_run_ids,
        scaler=scaler,
        feature_names=list(NUMERICAL_FEATURES),
        log1p_features=active_log1p,
        zero_indicator_features=active_zero_ind,
        seq_len=seq_len,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run multi-run TimeGAN preprocessing on FlowSynth AI datasets."
    )
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--runs-dir", type=Path, default=PROJECT_ROOT / "data" / "runs")
    parser.add_argument("--seq-len", type=int, default=24)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--val-runs-per-scenario", type=int, default=1)
    parser.add_argument(
        "--schema-path",
        type=Path,
        default=DEFAULT_SCHEMA_PATH,
        help="Path to feature_schema.json for consistency check.",
    )
    args = parser.parse_args()

    if args.schema_path.exists():
        schema = json.loads(args.schema_path.read_text(encoding="utf-8"))
        schema_features = [f["name"] for f in schema["numerical_features"]]
        if schema_features != NUMERICAL_FEATURES:
            raise ValueError("Feature mismatch between preprocess.py and feature_schema.json")

    result = preprocess_datasets(
        data_dir=args.data_dir,
        runs_dir=args.runs_dir,
        seq_len=args.seq_len,
        stride=args.stride,
        val_runs_per_scenario=args.val_runs_per_scenario,
    )
    restored = result.inverse_transform(result.train_sequences[:5])

    print(f"Features ({len(result.feature_names)}): {result.feature_names}")
    print(f"Train runs ({len(result.train_run_ids)}): {result.train_run_ids}")
    print(f"Val runs   ({len(result.val_run_ids)}): {result.val_run_ids}")
    print(
        f"Train sequences: {result.train_sequences.shape}, "
        f"onehot={result.train_scenario_onehot.shape}, "
        f"range=[{result.train_sequences.min():.4f}, {result.train_sequences.max():.4f}]"
    )
    print(
        f"Val sequences:   {result.val_sequences.shape}, "
        f"onehot={result.val_scenario_onehot.shape}, "
        f"range=[{result.val_sequences.min():.4f}, {result.val_sequences.max():.4f}]"
    )
    print(
        f"Train scenario counts: {dict(zip(*np.unique(result.train_scenarios, return_counts=True)))}"
    )
    print(
        f"Val scenario counts:   {dict(zip(*np.unique(result.val_scenarios, return_counts=True)))}"
    )
    print(f"Inverse transform sample shape: {restored.shape}, min={restored.min():.4f}")


if __name__ == "__main__":
    main()
