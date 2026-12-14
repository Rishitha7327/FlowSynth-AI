"""Downstream utility evaluation (TRTR vs. TSTR) for FlowSynth AI.

Trains two identical next-step vehicle_count predictors:
  - Model A (TRTR): Trained on real training runs, tested on held-out real runs.
  - Model B (TSTR): Trained on synthetic_full_v1.csv, tested on held-out real runs.

All scalers are fit strictly on the real training runs to prevent data leakage.
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from torch.utils.data import DataLoader, TensorDataset

from evaluation.evaluate import _df_to_markdown, _load_synthetic_sequences
from preprocessing.preprocess import (
    LOG1P_FEATURES,
    NUMERICAL_FEATURES,
    PROJECT_ROOT,
    SCENARIO_ID_MAP,
    ZERO_INDICATOR_FEATURES,
    apply_forward_transforms,
    preprocess_datasets,
)


class NextStepVehiclePredictor(nn.Module):
    """Conditional GRU regressor predicting next-step vehicle_count."""

    def __init__(
        self,
        feature_dim: int = 6,
        num_scenarios: int = 3,
        hidden_dim: int = 32,
    ) -> None:
        super().__init__()
        self.gru = nn.GRU(
            input_size=feature_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim + num_scenarios, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x_seq: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        _, h_last = self.gru(x_seq)
        feat = torch.cat([h_last.squeeze(0), cond], dim=-1)
        return self.head(feat).squeeze(-1)


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _train_predictor(
    x_train: np.ndarray,
    c_train: np.ndarray,
    y_train: np.ndarray,
    epochs: int,
    batch_size: int,
    lr: float = 1e-3,
    seed: int = 42,
) -> NextStepVehiclePredictor:
    _set_seed(seed)
    model = NextStepVehiclePredictor(
        feature_dim=x_train.shape[-1],
        num_scenarios=c_train.shape[-1],
        hidden_dim=32,
    )
    ds = TensorDataset(
        torch.tensor(x_train, dtype=torch.float32),
        torch.tensor(c_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.float32),
    )
    rng = torch.Generator().manual_seed(seed)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, generator=rng)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    model.train()
    for _ in range(epochs):
        for xb, cb, yb in loader:
            optimizer.zero_grad()
            pred = model(xb, cb)
            loss = loss_fn(pred, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

    model.eval()
    return model


@torch.no_grad()
def _evaluate_predictor(
    model: NextStepVehiclePredictor,
    x_test: np.ndarray,
    c_test: np.ndarray,
    y_test: np.ndarray,
    scenarios_test: np.ndarray,
    regime_label: str,
) -> List[Dict[str, object]]:
    x_t = torch.tensor(x_test, dtype=torch.float32)
    c_t = torch.tensor(c_test, dtype=torch.float32)
    preds = np.clip(model(x_t, c_t).cpu().numpy(), 0.0, None)

    rows: List[Dict[str, object]] = []
    for scenario, sid in SCENARIO_ID_MAP.items():
        mask = scenarios_test == sid
        yt = y_test[mask]
        yp = preds[mask]
        mae = float(mean_absolute_error(yt, yp))
        rmse = float(np.sqrt(mean_squared_error(yt, yp)))
        r2 = float(r2_score(yt, yp))
        rows.append(
            {
                "regime": regime_label,
                "scenario": scenario,
                "n_samples": int(mask.sum()),
                "mae": round(mae, 4),
                "rmse": round(rmse, 4),
                "r2": round(r2, 4),
            }
        )

    rows.append(
        {
            "regime": regime_label,
            "scenario": "overall",
            "n_samples": int(len(y_test)),
            "mae": round(float(mean_absolute_error(y_test, preds)), 4),
            "rmse": round(float(np.sqrt(mean_squared_error(y_test, preds))), 4),
            "r2": round(float(r2_score(y_test, preds)), 4),
        }
    )
    return rows


def run_tstr_evaluation(
    synthetic_csv: Path,
    data_dir: Path,
    runs_dir: Path,
    output_dir: Path,
    seed: int = 42,
) -> Tuple[pd.DataFrame, str]:
    """Run TRTR vs. TSTR next-step vehicle_count prediction evaluation."""
    data = preprocess_datasets(
        data_dir=data_dir,
        runs_dir=runs_dir,
        log1p_features=LOG1P_FEATURES,
        zero_indicator_features=ZERO_INDICATOR_FEATURES,
    )
    veh_idx = NUMERICAL_FEATURES.index("vehicle_count")
    num_classes = len(SCENARIO_ID_MAP)

    # Real training & held-out validation splits (23 context steps -> step 23 vehicle_count)
    real_train_raw = data.inverse_transform(data.train_sequences)
    real_val_raw = data.inverse_transform(data.val_sequences)

    x_real_train = data.train_sequences[:, :-1, :]
    y_real_train = real_train_raw[:, -1, veh_idx].astype(np.float32)
    c_real_train = data.train_scenario_onehot

    x_real_test = data.val_sequences[:, :-1, :]
    y_real_test = real_val_raw[:, -1, veh_idx].astype(np.float32)
    c_real_test = data.val_scenario_onehot

    # Synthetic training set scaled with the SAME real-train-fit MinMaxScaler
    syn_by_scen = _load_synthetic_sequences(synthetic_csv, NUMERICAL_FEATURES)
    syn_x_list, syn_y_list, syn_c_list = [], [], []
    for scenario, sid in SCENARIO_ID_MAP.items():
        seq_raw = syn_by_scen[scenario]  # (N_s, 24, 6)
        n_s, t_s, f_s = seq_raw.shape
        trans = apply_forward_transforms(
            seq_raw.reshape(-1, f_s), NUMERICAL_FEATURES, LOG1P_FEATURES
        )
        scaled = data.scaler.transform(trans).reshape(n_s, t_s, f_s).astype(np.float32)
        onehot = np.zeros((n_s, num_classes), dtype=np.float32)
        onehot[:, sid] = 1.0
        syn_x_list.append(scaled[:, :-1, :])
        syn_y_list.append(seq_raw[:, -1, veh_idx].astype(np.float32))
        syn_c_list.append(onehot)

    x_syn_train = np.concatenate(syn_x_list, axis=0)
    y_syn_train = np.concatenate(syn_y_list, axis=0)
    c_syn_train = np.concatenate(syn_c_list, axis=0)

    # Train Model A (TRTR) and Model B (TSTR) with identical architecture & training settings
    model_real = _train_predictor(
        x_real_train, c_real_train, y_real_train, epochs=15, batch_size=64, seed=seed
    )
    model_syn = _train_predictor(
        x_syn_train, c_syn_train, y_syn_train, epochs=15, batch_size=64, seed=seed
    )

    trtr_rows = _evaluate_predictor(
        model_real, x_real_test, c_real_test, y_real_test, data.val_scenarios, "TRTR (Real->Real)"
    )
    tstr_rows = _evaluate_predictor(
        model_syn, x_real_test, c_real_test, y_real_test, data.val_scenarios, "TSTR (Syn->Real)"
    )

    metrics_df = pd.DataFrame([*trtr_rows, *tstr_rows])
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "tstr_metrics.csv"
    metrics_df.to_csv(metrics_path, index=False)

    # Build comparison table
    trtr_map = {r["scenario"]: r for r in trtr_rows}
    tstr_map = {r["scenario"]: r for r in tstr_rows}
    comp_rows = []
    for key in ("normal", "congestion", "incident", "overall"):
        r_a, r_b = trtr_map[key], tstr_map[key]
        comp_rows.append(
            {
                "scenario": key,
                "n_test": r_a["n_samples"],
                "trtr_mae": r_a["mae"],
                "tstr_mae": r_b["mae"],
                "mae_gap": round(float(r_b["mae"]) - float(r_a["mae"]), 4),
                "trtr_rmse": r_a["rmse"],
                "tstr_rmse": r_b["rmse"],
                "trtr_r2": r_a["r2"],
                "tstr_r2": r_b["r2"],
                "r2_gap": round(float(r_b["r2"]) - float(r_a["r2"]), 4),
            }
        )

    lines = [
        "# FlowSynth AI — Downstream Utility (TSTR) Report",
        "",
        "## 1. Experiment Setup",
        "",
        "- **Task:** Predict next-step `vehicle_count` (timestep `t = 23`) from the previous `23` timesteps (`t = 0..22`) of 6 traffic features + scenario conditioning.",
        f"- **Real Training Set (TRTR):** `9` training runs (`{len(x_real_train)}` sequences).",
        f"- **Synthetic Training Set (TSTR):** `{synthetic_csv.as_posix()}` (`{len(x_syn_train)}` sequences; `50` per scenario).",
        f"- **Held-Out Real Test Set:** `3` unseen validation runs `{data.val_run_ids}` (`{len(x_real_test)}` sequences; `3,140` per scenario).",
        "- **Leakage Prevention:** `MinMaxScaler` and `log1p` transforms fit strictly on the 9 real training runs and applied identically to both real and synthetic inputs.",
        "",
        "## 2. TRTR vs. TSTR Performance Comparison",
        "",
        _df_to_markdown(pd.DataFrame(comp_rows)),
        "",
        "## 3. Full Metrics Breakdown",
        "",
        _df_to_markdown(metrics_df),
        "",
    ]
    report_text = "\n".join(lines)
    report_path = output_dir / "tstr_report.md"
    report_path.write_text(report_text, encoding="utf-8")
    return metrics_df, report_text


def main() -> None:
    parser = argparse.ArgumentParser(description="Run TRTR vs. TSTR evaluation.")
    parser.add_argument(
        "--synthetic-csv",
        type=Path,
        default=PROJECT_ROOT / "data" / "synthetic" / "synthetic_full_v1.csv",
    )
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--runs-dir", type=Path, default=PROJECT_ROOT / "data" / "runs")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "evaluation")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    _, report_text = run_tstr_evaluation(
        synthetic_csv=args.synthetic_csv,
        data_dir=args.data_dir,
        runs_dir=args.runs_dir,
        output_dir=args.output_dir,
        seed=args.seed,
    )
    print(report_text)


if __name__ == "__main__":
    main()
