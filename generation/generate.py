"""Generate conditional synthetic traffic sequences from a trained TimeGAN checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import MinMaxScaler

from models.timegan import ConditionalTimeGAN
from preprocessing.preprocess import apply_inverse_transforms
from training.config import PROJECT_ROOT


def _restore_scaler(scaler_state: Dict[str, object]) -> MinMaxScaler:
    scaler = MinMaxScaler(feature_range=tuple(scaler_state["feature_range"]))  # type: ignore[arg-type]
    scaler.min_ = np.asarray(scaler_state["min_"], dtype=np.float64)
    scaler.scale_ = np.asarray(scaler_state["scale_"], dtype=np.float64)
    scaler.data_min_ = np.asarray(scaler_state["data_min_"], dtype=np.float64)
    scaler.data_max_ = np.asarray(scaler_state["data_max_"], dtype=np.float64)
    scaler.data_range_ = np.asarray(scaler_state["data_range_"], dtype=np.float64)
    scaler.n_features_in_ = int(scaler_state["n_features_in_"])  # type: ignore[arg-type]
    return scaler


def load_checkpoint_for_generation(
    checkpoint_path: Path,
    device: str = "cpu",
) -> Tuple[ConditionalTimeGAN, MinMaxScaler, Dict[str, object]]:
    """Load trained ConditionalTimeGAN, fitted MinMaxScaler, and checkpoint metadata."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    cfg = ckpt["config"]

    model = ConditionalTimeGAN(
        feature_dim=int(cfg["feature_dim"]),
        condition_dim=int(cfg["num_scenarios"]),
        hidden_dim=int(cfg["hidden_dim"]),
        z_dim=int(cfg["z_dim"]),
        num_layers=int(cfg["num_layers"]),
        zero_indicator_dim=int(cfg.get("zero_indicator_dim", 0)),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    scaler = _restore_scaler(ckpt["scaler_state"])
    return model, scaler, ckpt


def generate_synthetic_sequences(
    checkpoint_path: Path,
    scenarios: List[str],
    num_sequences_per_scenario: int,
    seed: int = 42,
    device: str = "cpu",
) -> Tuple[np.ndarray, pd.DataFrame]:
    """Generate inverse-transformed synthetic traffic sequences and a tidy CSV DataFrame."""
    if num_sequences_per_scenario <= 0:
        raise ValueError("num_sequences_per_scenario must be positive.")

    torch.manual_seed(seed)
    np.random.seed(seed)

    model, scaler, ckpt = load_checkpoint_for_generation(checkpoint_path, device=device)
    cfg = ckpt["config"]
    seq_len = int(cfg["seq_len"])
    num_scenarios = int(cfg["num_scenarios"])
    feature_names: List[str] = list(ckpt["feature_names"])
    scenario_id_map: Dict[str, int] = dict(ckpt["scenario_id_map"])

    feature_dim = int(cfg["feature_dim"])
    preproc_meta = ckpt.get("preprocessing_meta", {})
    log1p_features: List[str] = list(preproc_meta.get("log1p_features", []))
    zero_ind_features: List[str] = list(preproc_meta.get("zero_indicator_features", []))
    zero_gate_threshold = float(cfg.get("zero_gate_threshold", 0.5))

    all_arrays: List[np.ndarray] = []
    rows: List[Dict[str, object]] = []
    global_seq_id = 0

    for scenario in scenarios:
        if scenario not in scenario_id_map:
            raise ValueError(f"Unknown scenario '{scenario}'. Available: {list(scenario_id_map)}")
        sid = scenario_id_map[scenario]
        cond = torch.zeros((num_sequences_per_scenario, num_scenarios), dtype=torch.float32)
        cond[:, sid] = 1.0

        scaled_full = model.generate(
            num_sequences=num_sequences_per_scenario,
            seq_len=seq_len,
            cond=cond,
            device=device,
        ).cpu().numpy()

        n_seq, t_steps, _ = scaled_full.shape
        scaled = scaled_full[:, :, :feature_dim]
        unscaled = scaler.inverse_transform(scaled.reshape(-1, feature_dim)).reshape(
            n_seq, t_steps, feature_dim
        )
        restored = apply_inverse_transforms(unscaled, feature_names, log1p_features)

        if zero_ind_features and scaled_full.shape[-1] >= feature_dim + len(zero_ind_features):
            zero_probs = scaled_full[:, :, feature_dim : feature_dim + len(zero_ind_features)]
            for z_idx, fname in enumerate(zero_ind_features):
                if fname in feature_names:
                    f_idx = feature_names.index(fname)
                    restored[:, :, f_idx] = np.where(
                        zero_probs[:, :, z_idx] >= zero_gate_threshold,
                        0.0,
                        restored[:, :, f_idx],
                    )
        all_arrays.append(restored)

        for local_idx in range(n_seq):
            for t_idx in range(t_steps):
                record: Dict[str, object] = {
                    "sequence_id": global_seq_id,
                    "timestep": t_idx,
                    "scenario": scenario,
                }
                for f_idx, fname in enumerate(feature_names):
                    val = float(restored[local_idx, t_idx, f_idx])
                    record[fname] = round(val, 4)
                rows.append(record)
            global_seq_id += 1

    combined_array = np.concatenate(all_arrays, axis=0)
    df = pd.DataFrame(rows)
    return combined_array, df


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate synthetic traffic sequences from a trained TimeGAN checkpoint."
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=PROJECT_ROOT / "models" / "checkpoints" / "timegan_smoke.pt",
    )
    parser.add_argument(
        "--scenarios",
        nargs="+",
        default=["normal", "congestion", "incident"],
    )
    parser.add_argument("--num-sequences", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output-path",
        type=Path,
        default=PROJECT_ROOT / "data" / "synthetic" / "synthetic_traffic.csv",
    )
    args = parser.parse_args()

    arr, df = generate_synthetic_sequences(
        checkpoint_path=args.checkpoint,
        scenarios=args.scenarios,
        num_sequences_per_scenario=args.num_sequences,
        seed=args.seed,
    )
    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output_path, index=False)

    print(f"Generated array shape: {arr.shape}")
    print(f"Saved {len(df)} rows to {args.output_path}")
    print(f"Scenario row counts: {df['scenario'].value_counts().to_dict()}")


if __name__ == "__main__":
    main()
