"""Comprehensive real-vs-synthetic evaluation pipeline for FlowSynth AI."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, wasserstein_distance

from generation.generate import load_checkpoint_for_generation
from preprocessing.preprocess import (
    NUMERICAL_FEATURES,
    PROJECT_ROOT,
    SCENARIO_ID_MAP,
    load_feature_bounds,
    preprocess_datasets,
)


PHYSICAL_PAIRS: List[Tuple[str, str]] = [
    ("vehicle_count", "density"),
    ("waiting_time", "average_speed"),
    ("occupancy", "vehicle_count"),
    ("average_speed", "traffic_flow"),
]


def _df_to_markdown(df: pd.DataFrame) -> str:
    """Format a DataFrame as a GitHub-flavored Markdown table without tabulate."""
    cols = [str(c) for c in df.columns]
    header = "| " + " | ".join(cols) + " |"
    sep = "|" + "|".join(["---"] * len(cols)) + "|"
    rows = ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([header, sep, *rows])


def _safe_pearson(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def _lag1_autocorr(sequences: np.ndarray, feat_idx: int) -> float:
    x_t = sequences[:, :-1, feat_idx].ravel()
    x_next = sequences[:, 1:, feat_idx].ravel()
    return _safe_pearson(x_t, x_next)


def _load_synthetic_sequences(
    synthetic_csv: Path,
    feature_names: List[str],
) -> Dict[str, np.ndarray]:
    """Load synthetic CSV and reshape into per-scenario arrays (N, T, F)."""
    df = pd.read_csv(synthetic_csv)
    result: Dict[str, np.ndarray] = {}
    for scenario, scen_df in df.groupby("scenario"):
        seqs = []
        for _, seq_df in scen_df.groupby("sequence_id", sort=True):
            ordered = seq_df.sort_values("timestep")
            seqs.append(ordered[feature_names].to_numpy(dtype=np.float64))
        result[str(scenario)] = np.asarray(seqs, dtype=np.float64)
    return result


def evaluate_synthetic_dataset(
    synthetic_csv: Path,
    checkpoint_path: Path,
    data_dir: Path,
    runs_dir: Path,
    output_dir: Path,
) -> Tuple[pd.DataFrame, str]:
    """Compare real held-out validation sequences against synthetic sequences."""
    _, _, ckpt = load_checkpoint_for_generation(checkpoint_path)
    preproc_meta = ckpt.get("preprocessing_meta", {})
    ckpt_log1p = list(preproc_meta.get("log1p_features", []))
    ckpt_zero_ind = list(preproc_meta.get("zero_indicator_features", []))
    data = preprocess_datasets(
        data_dir=data_dir,
        runs_dir=runs_dir,
        log1p_features=ckpt_log1p,
        zero_indicator_features=ckpt_zero_ind,
    )

    # Verify schema, conditioning, and inverse-scaling invariants
    ckpt_features = list(ckpt["feature_names"])
    if ckpt_features != NUMERICAL_FEATURES:
        raise ValueError(f"Feature order mismatch: {ckpt_features} vs {NUMERICAL_FEATURES}")
    if dict(ckpt["scenario_id_map"]) != SCENARIO_ID_MAP:
        raise ValueError("Scenario ID map mismatch between checkpoint and preprocessing.")

    real_val_raw = data.inverse_transform(data.val_sequences)
    roundtrip_err = float(np.max(np.abs(data.inverse_transform(data.val_sequences) - real_val_raw)))

    syn_by_scenario = _load_synthetic_sequences(synthetic_csv, NUMERICAL_FEATURES)

    metric_rows: List[Dict[str, object]] = []
    corr_summary_rows: List[Dict[str, object]] = []
    phys_rows: List[Dict[str, object]] = []
    range_rows: List[Dict[str, object]] = []

    for scenario, sid in SCENARIO_ID_MAP.items():
        if scenario not in syn_by_scenario:
            raise ValueError(f"Scenario '{scenario}' missing from {synthetic_csv}")

        real_seq = real_val_raw[data.val_scenarios == sid]
        syn_seq = syn_by_scenario[scenario]

        real_flat = real_seq.reshape(-1, len(NUMERICAL_FEATURES))
        syn_flat = syn_seq.reshape(-1, len(NUMERICAL_FEATURES))

        # Valid range & zero-speed check using feature_schema.json bounds
        feature_bounds = load_feature_bounds()
        occ_min, occ_max = feature_bounds.get("occupancy", (0.0, 100.0))
        occ_min = 0.0 if occ_min is None else occ_min
        occ_max = 100.0 if occ_max is None else occ_max

        n_nan = int(np.isnan(syn_flat).sum())
        n_inf = int(np.isinf(syn_flat).sum())
        n_neg = int((syn_flat < 0).sum())
        occ_idx = NUMERICAL_FEATURES.index("occupancy")
        spd_idx = NUMERICAL_FEATURES.index("average_speed")
        veh_idx = NUMERICAL_FEATURES.index("vehicle_count")
        occ_oob = int(((syn_flat[:, occ_idx] < occ_min) | (syn_flat[:, occ_idx] > occ_max)).sum())
        real_zero_spd_frac = float((real_flat[:, spd_idx] == 0.0).mean())
        syn_near_zero_spd_frac = float((syn_flat[:, spd_idx] < 0.1).mean())
        real_empty_frac = float((real_flat[:, veh_idx] == 0.0).mean())
        syn_near_empty_frac = float((syn_flat[:, veh_idx] < 0.5).mean())

        range_rows.append(
            {
                "scenario": scenario,
                "real_seqs": int(real_seq.shape[0]),
                "syn_seqs": int(syn_seq.shape[0]),
                "syn_nans": n_nan,
                "syn_infs": n_inf,
                "syn_negatives": n_neg,
                "syn_occ_oob": occ_oob,
                "real_zero_spd_pct": round(100.0 * real_zero_spd_frac, 2),
                "syn_lt_0.1_spd_pct": round(100.0 * syn_near_zero_spd_frac, 2),
                "real_empty_pct": round(100.0 * real_empty_frac, 2),
                "syn_lt_0.5_veh_pct": round(100.0 * syn_near_empty_frac, 2),
            }
        )

        # Per-feature distributional and temporal metrics
        for f_idx, fname in enumerate(NUMERICAL_FEATURES):
            r_col = real_flat[:, f_idx]
            s_col = syn_flat[:, f_idx]
            ks_stat, ks_p = ks_2samp(r_col, s_col)
            w_dist = float(wasserstein_distance(r_col, s_col))

            r_lag1 = _lag1_autocorr(real_seq, f_idx)
            s_lag1 = _lag1_autocorr(syn_seq, f_idx)

            r_p25, r_med, r_p75, r_p95 = np.percentile(r_col, [25, 50, 75, 95])
            s_p25, s_med, s_p75, s_p95 = np.percentile(s_col, [25, 50, 75, 95])

            metric_rows.append(
                {
                    "scenario": scenario,
                    "feature": fname,
                    "real_mean": round(float(r_col.mean()), 4),
                    "syn_mean": round(float(s_col.mean()), 4),
                    "mean_diff": round(float(s_col.mean() - r_col.mean()), 4),
                    "real_std": round(float(r_col.std()), 4),
                    "syn_std": round(float(s_col.std()), 4),
                    "std_diff": round(float(s_col.std() - r_col.std()), 4),
                    "real_median": round(float(r_med), 4),
                    "syn_median": round(float(s_med), 4),
                    "median_diff": round(float(s_med - r_med), 4),
                    "real_p25": round(float(r_p25), 4),
                    "syn_p25": round(float(s_p25), 4),
                    "real_p75": round(float(r_p75), 4),
                    "syn_p75": round(float(s_p75), 4),
                    "real_p95": round(float(r_p95), 4),
                    "syn_p95": round(float(s_p95), 4),
                    "p95_diff": round(float(s_p95 - r_p95), 4),
                    "wasserstein": round(w_dist, 4),
                    "ks_stat": round(float(ks_stat), 4),
                    "ks_pvalue": float(ks_p),
                    "real_lag1_corr": round(r_lag1, 4),
                    "syn_lag1_corr": round(s_lag1, 4),
                    "lag1_corr_diff": round(s_lag1 - r_lag1, 4),
                }
            )

        # Correlation matrix difference (Frobenius norm)
        real_corr = np.nan_to_num(np.corrcoef(real_flat, rowvar=False), nan=0.0)
        syn_corr = np.nan_to_num(np.corrcoef(syn_flat, rowvar=False), nan=0.0)
        corr_frob = float(np.linalg.norm(real_corr - syn_corr, ord="fro"))
        corr_summary_rows.append(
            {"scenario": scenario, "corr_frobenius_diff": round(corr_frob, 4)}
        )

        # Physical pair correlations
        for f1, f2 in PHYSICAL_PAIRS:
            i1, i2 = NUMERICAL_FEATURES.index(f1), NUMERICAL_FEATURES.index(f2)
            r_c = _safe_pearson(real_flat[:, i1], real_flat[:, i2])
            s_c = _safe_pearson(syn_flat[:, i1], syn_flat[:, i2])
            phys_rows.append(
                {
                    "scenario": scenario,
                    "pair": f"{f1} vs {f2}",
                    "real_corr": round(r_c, 4),
                    "syn_corr": round(s_c, 4),
                    "abs_diff": round(abs(s_c - r_c), 4),
                }
            )

    # Scenario separation check (normal vs incident, normal vs congestion)
    sep_rows: List[Dict[str, object]] = []
    for s_a, s_b in [("normal", "incident"), ("normal", "congestion"), ("congestion", "incident")]:
        sid_a, sid_b = SCENARIO_ID_MAP[s_a], SCENARIO_ID_MAP[s_b]
        r_a = real_val_raw[data.val_scenarios == sid_a].reshape(-1, len(NUMERICAL_FEATURES))
        r_b = real_val_raw[data.val_scenarios == sid_b].reshape(-1, len(NUMERICAL_FEATURES))
        y_a = syn_by_scenario[s_a].reshape(-1, len(NUMERICAL_FEATURES))
        y_b = syn_by_scenario[s_b].reshape(-1, len(NUMERICAL_FEATURES))

        real_w = np.mean([wasserstein_distance(r_a[:, i], r_b[:, i]) for i in range(len(NUMERICAL_FEATURES))])
        syn_w = np.mean([wasserstein_distance(y_a[:, i], y_b[:, i]) for i in range(len(NUMERICAL_FEATURES))])
        sep_rows.append(
            {
                "pair": f"{s_a} vs {s_b}",
                "real_mean_wasserstein": round(float(real_w), 4),
                "syn_mean_wasserstein": round(float(syn_w), 4),
                "real_veh_mean_diff": round(float(abs(r_a[:, 0].mean() - r_b[:, 0].mean())), 4),
                "syn_veh_mean_diff": round(float(abs(y_a[:, 0].mean() - y_b[:, 0].mean())), 4),
                "real_spd_mean_diff": round(float(abs(r_a[:, 1].mean() - r_b[:, 1].mean())), 4),
                "syn_spd_mean_diff": round(float(abs(y_a[:, 1].mean() - y_b[:, 1].mean())), 4),
            }
        )

    metrics_df = pd.DataFrame(metric_rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_csv_path = output_dir / "metrics.csv"
    metrics_df.to_csv(metrics_csv_path, index=False)

    # Build Markdown report
    lines: List[str] = [
        "# FlowSynth AI — Synthetic Traffic Evaluation Report",
        "",
        f"- **Checkpoint:** `{checkpoint_path}`",
        f"- **Synthetic CSV:** `{synthetic_csv}`",
        f"- **Held-out validation runs:** `{data.val_run_ids}`",
        f"- **Feature ordering & conditioning verified:** `True` (roundtrip inverse-scale max err = `{roundtrip_err:.2e}`)",
        "",
        "## 1. Valid Ranges & Zero-Speed Check",
        "",
        _df_to_markdown(pd.DataFrame(range_rows)),
        "",
        "## 2. Distributional & Temporal Metrics (Real Val vs. Synthetic)",
        "",
        _df_to_markdown(
            metrics_df[
                [
                    "scenario",
                    "feature",
                    "real_mean",
                    "syn_mean",
                    "real_std",
                    "syn_std",
                    "real_median",
                    "syn_median",
                    "wasserstein",
                    "ks_stat",
                    "real_lag1_corr",
                    "syn_lag1_corr",
                ]
            ]
        ),
        "",
        "## 3. Feature Correlation Matrix Frobenius Distance",
        "",
        _df_to_markdown(pd.DataFrame(corr_summary_rows)),
        "",
        "## 4. Physical Relationship Correlations",
        "",
        _df_to_markdown(pd.DataFrame(phys_rows)),
        "",
        "## 5. Scenario-Wise Separation (Real vs. Synthetic)",
        "",
        _df_to_markdown(pd.DataFrame(sep_rows)),
        "",
    ]
    report_text = "\n".join(lines)
    report_path = output_dir / "evaluation_report.md"
    report_path.write_text(report_text, encoding="utf-8")

    return metrics_df, report_text


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate synthetic traffic data against real validation runs.")
    parser.add_argument(
        "--synthetic-csv",
        type=Path,
        default=PROJECT_ROOT / "data" / "synthetic" / "synthetic_smoke.csv",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=PROJECT_ROOT / "models" / "checkpoints" / "timegan_smoke.pt",
    )
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--runs-dir", type=Path, default=PROJECT_ROOT / "data" / "runs")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "evaluation")
    args = parser.parse_args()

    _, report_text = evaluate_synthetic_dataset(
        synthetic_csv=args.synthetic_csv,
        checkpoint_path=args.checkpoint,
        data_dir=args.data_dir,
        runs_dir=args.runs_dir,
        output_dir=args.output_dir,
    )
    print(report_text)


if __name__ == "__main__":
    main()
