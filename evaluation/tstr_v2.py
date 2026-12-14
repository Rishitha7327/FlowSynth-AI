"""TSTR v2 evaluation: size-matched & budget-matched TRTR vs. TSTR + persistence baseline."""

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
from evaluation.tstr import NextStepVehiclePredictor
from preprocessing.preprocess import (
    LOG1P_FEATURES,
    NUMERICAL_FEATURES,
    PROJECT_ROOT,
    SCENARIO_ID_MAP,
    ZERO_INDICATOR_FEATURES,
    apply_forward_transforms,
    preprocess_datasets,
)


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _train_with_budget(
    x_train: np.ndarray,
    c_train: np.ndarray,
    y_train: np.ndarray,
    max_updates: int,
    batch_size: int = 64,
    lr: float = 1e-3,
    seed: int = 42,
) -> Tuple[NextStepVehiclePredictor, int]:
    """Train predictor for an exact number of gradient updates."""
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

    updates = 0
    model.train()
    while updates < max_updates:
        for xb, cb, yb in loader:
            optimizer.zero_grad()
            pred = model(xb, cb)
            loss = loss_fn(pred, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            updates += 1
            if updates >= max_updates:
                break

    model.eval()
    return model, updates


def _score_predictions(
    preds: np.ndarray,
    y_test: np.ndarray,
    scenarios_test: np.ndarray,
    experiment: str,
    regime: str,
    n_train: int,
    gradient_updates: int,
) -> List[Dict[str, object]]:
    """Compute per-scenario, pooled overall, and macro-averaged metrics."""
    rows: List[Dict[str, object]] = []
    scen_maes, scen_rmses, scen_r2s = [], [], []

    for scenario, sid in SCENARIO_ID_MAP.items():
        mask = scenarios_test == sid
        yt = y_test[mask]
        yp = preds[mask]
        mae = float(mean_absolute_error(yt, yp))
        rmse = float(np.sqrt(mean_squared_error(yt, yp)))
        r2 = float(r2_score(yt, yp))
        scen_maes.append(mae)
        scen_rmses.append(rmse)
        scen_r2s.append(r2)
        rows.append(
            {
                "experiment": experiment,
                "regime": regime,
                "n_train": n_train,
                "gradient_updates": gradient_updates,
                "scenario": scenario,
                "n_test": int(mask.sum()),
                "mae": round(mae, 4),
                "rmse": round(rmse, 4),
                "r2": round(r2, 4),
            }
        )

    rows.append(
        {
            "experiment": experiment,
            "regime": regime,
            "n_train": n_train,
            "gradient_updates": gradient_updates,
            "scenario": "pooled_overall",
            "n_test": int(len(y_test)),
            "mae": round(float(mean_absolute_error(y_test, preds)), 4),
            "rmse": round(float(np.sqrt(mean_squared_error(y_test, preds))), 4),
            "r2": round(float(r2_score(y_test, preds)), 4),
        }
    )
    rows.append(
        {
            "experiment": experiment,
            "regime": regime,
            "n_train": n_train,
            "gradient_updates": gradient_updates,
            "scenario": "macro_avg",
            "n_test": int(len(y_test)),
            "mae": round(float(np.mean(scen_maes)), 4),
            "rmse": round(float(np.mean(scen_rmses)), 4),
            "r2": round(float(np.mean(scen_r2s)), 4),
        }
    )
    return rows


@torch.no_grad()
def _predict(
    model: NextStepVehiclePredictor, x_test: np.ndarray, c_test: np.ndarray
) -> np.ndarray:
    preds = model(
        torch.tensor(x_test, dtype=torch.float32),
        torch.tensor(c_test, dtype=torch.float32),
    ).cpu().numpy()
    return np.clip(preds, 0.0, None)


def run_tstr_v2(
    synthetic_csv: Path,
    data_dir: Path,
    runs_dir: Path,
    output_dir: Path,
    seed: int = 42,
) -> Tuple[pd.DataFrame, str]:
    """Run persistence baseline + size-matched (A) + budget-matched full-data (B) TSTR."""
    data = preprocess_datasets(
        data_dir=data_dir,
        runs_dir=runs_dir,
        log1p_features=LOG1P_FEATURES,
        zero_indicator_features=ZERO_INDICATOR_FEATURES,
    )
    assert set(data.train_run_ids).isdisjoint(set(data.val_run_ids)), "Train/val leakage!"

    veh_idx = NUMERICAL_FEATURES.index("vehicle_count")
    num_classes = len(SCENARIO_ID_MAP)

    real_train_raw = data.inverse_transform(data.train_sequences)
    real_val_raw = data.inverse_transform(data.val_sequences)

    x_real_full = data.train_sequences[:, :-1, :]
    y_real_full = real_train_raw[:, -1, veh_idx].astype(np.float32)
    c_real_full = data.train_scenario_onehot

    x_test = data.val_sequences[:, :-1, :]
    y_test = real_val_raw[:, -1, veh_idx].astype(np.float32)
    c_test = data.val_scenario_onehot

    # Build balanced 3,000-sequence subset of real training runs (1,000 per scenario)
    rng = np.random.default_rng(seed)
    idx_3k: List[np.ndarray] = []
    for sid in SCENARIO_ID_MAP.values():
        scen_indices = np.where(data.train_scenarios == sid)[0]
        chosen = rng.choice(scen_indices, size=1000, replace=False)
        idx_3k.append(chosen)
    sel_3k = np.concatenate(idx_3k)
    rng.shuffle(sel_3k)

    x_real_3k = x_real_full[sel_3k]
    y_real_3k = y_real_full[sel_3k]
    c_real_3k = c_real_full[sel_3k]

    # Load and scale 3,000 synthetic sequences using real-train-fit MinMaxScaler
    syn_by_scen = _load_synthetic_sequences(synthetic_csv, NUMERICAL_FEATURES)
    syn_x_list, syn_y_list, syn_c_list = [], [], []
    for scenario, sid in SCENARIO_ID_MAP.items():
        seq_raw = syn_by_scen[scenario]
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

    x_syn_3k = np.concatenate(syn_x_list, axis=0)
    y_syn_3k = np.concatenate(syn_y_list, axis=0)
    c_syn_3k = np.concatenate(syn_c_list, axis=0)

    all_rows: List[Dict[str, object]] = []

    # 1. Persistence Baseline: y_hat(t=23) = vehicle_count(t=22)
    persist_preds = real_val_raw[:, -2, veh_idx].astype(np.float32)
    all_rows.extend(
        _score_predictions(
            persist_preds,
            y_test,
            data.val_scenarios,
            experiment="Baseline",
            regime="Persistence (t-1)",
            n_train=0,
            gradient_updates=0,
        )
    )

    # 2. Experiment A: Size-Matched (3,000 Real vs. 3,000 Synthetic, 1,000 updates each)
    m_real_3k, upd_r3k = _train_with_budget(
        x_real_3k, c_real_3k, y_real_3k, max_updates=1000, batch_size=64, seed=seed
    )
    m_syn_3k_a, upd_s3k_a = _train_with_budget(
        x_syn_3k, c_syn_3k, y_syn_3k, max_updates=1000, batch_size=64, seed=seed
    )
    all_rows.extend(
        _score_predictions(
            _predict(m_real_3k, x_test, c_test),
            y_test,
            data.val_scenarios,
            experiment="A: Size-Matched (3k vs 3k)",
            regime="TRTR (Real 3k)",
            n_train=len(x_real_3k),
            gradient_updates=upd_r3k,
        )
    )
    all_rows.extend(
        _score_predictions(
            _predict(m_syn_3k_a, x_test, c_test),
            y_test,
            data.val_scenarios,
            experiment="A: Size-Matched (3k vs 3k)",
            regime="TSTR (Syn 3k)",
            n_train=len(x_syn_3k),
            gradient_updates=upd_s3k_a,
        )
    )

    # 3. Experiment B: Full Real (28,260) vs. Expanded Synthetic (3,000), 4,500 updates each
    m_real_full, upd_rf = _train_with_budget(
        x_real_full, c_real_full, y_real_full, max_updates=4500, batch_size=64, seed=seed
    )
    m_syn_3k_b, upd_s3k_b = _train_with_budget(
        x_syn_3k, c_syn_3k, y_syn_3k, max_updates=4500, batch_size=64, seed=seed
    )
    all_rows.extend(
        _score_predictions(
            _predict(m_real_full, x_test, c_test),
            y_test,
            data.val_scenarios,
            experiment="B: Full Real vs Expanded Syn",
            regime="TRTR (Real Full 28.26k)",
            n_train=len(x_real_full),
            gradient_updates=upd_rf,
        )
    )
    all_rows.extend(
        _score_predictions(
            _predict(m_syn_3k_b, x_test, c_test),
            y_test,
            data.val_scenarios,
            experiment="B: Full Real vs Expanded Syn",
            regime="TSTR (Syn 3k)",
            n_train=len(x_syn_3k),
            gradient_updates=upd_s3k_b,
        )
    )

    metrics_df = pd.DataFrame(all_rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_df.to_csv(output_dir / "tstr_v2_metrics.csv", index=False)

    lines = [
        "# FlowSynth AI — TSTR v2 Evaluation Report (Size- & Budget-Matched)",
        "",
        "## 1. Experimental Controls & Leakage Verification",
        "",
        "- **Task:** Predict `vehicle_count` at `t = 23` from `t = 0..22` (6 traffic features + scenario one-hot).",
        f"- **Train Runs (9, never tested):** `{data.train_run_ids}`",
        f"- **Held-Out Real Test Runs (3, never trained):** `{data.val_run_ids}` (`{len(x_test)}` sequences = `3,140` per scenario).",
        f"- **Synthetic Dataset:** `{synthetic_csv.as_posix()}` (`{len(x_syn_3k)}` sequences = `1,000` per scenario).",
        "- **Scaler Fit Scope:** `log1p` + `MinMaxScaler(0, 1)` fit strictly on the 9 real training runs.",
        "- **Architecture & Optimizer:** Identical `NextStepVehiclePredictor` (`GRU(6, 32) + MLP`), `Adam(lr=1e-3)`, `batch_size=64`, matched gradient update budgets.",
        "",
        "## 2. Full Results Table (Persistence, Size-Matched A, Budget-Matched B)",
        "",
        _df_to_markdown(metrics_df),
        "",
        "## 3. Pooled R² vs. Macro-Averaged R²",
        "",
        "- **Why `pooled_overall` R² exceeds within-scenario R²:** `R² = 1 - MSE / Var(y)`. When `normal` (mean ~3.0), `incident` (mean ~5.5), and `congestion` (mean ~17.0, max 84) are pooled, `Var(y_pooled)` includes large **between-scenario variance**, inflating `R²` even when within-scenario errors (e.g., on `normal` where `Var(y)` is small) are higher.",
        "- **`macro_avg` R²** averages each scenario's within-scenario `R²` equally (`(R²_normal + R²_congestion + R²_incident) / 3`), measuring true within-regime predictive skill without between-scenario variance inflation.",
        "",
    ]
    report_text = "\n".join(lines)
    (output_dir / "tstr_v2_report.md").write_text(report_text, encoding="utf-8")
    return metrics_df, report_text


def main() -> None:
    parser = argparse.ArgumentParser(description="Run TSTR v2 evaluation.")
    parser.add_argument(
        "--synthetic-csv",
        type=Path,
        default=PROJECT_ROOT / "data" / "synthetic" / "synthetic_full_v1_3k.csv",
    )
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--runs-dir", type=Path, default=PROJECT_ROOT / "data" / "runs")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "evaluation")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    _, report_text = run_tstr_v2(
        synthetic_csv=args.synthetic_csv,
        data_dir=args.data_dir,
        runs_dir=args.runs_dir,
        output_dir=args.output_dir,
        seed=args.seed,
    )
    print(report_text)


if __name__ == "__main__":
    main()
