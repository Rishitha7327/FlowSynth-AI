"""Three-stage conditional TimeGAN trainer using run-level train/val splits."""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from models.timegan import ConditionalTimeGAN
from preprocessing.preprocess import PreprocessedData, SCENARIO_ID_MAP, preprocess_datasets
from training.config import TimeGANConfig, smoke_test_config


def set_reproducible_seed(seed: int) -> None:
    """Set Python, NumPy, and PyTorch seeds for reproducible CPU training."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _conditional_moment_loss(
    x_real: torch.Tensor,
    x_fake: torch.Tensor,
    cond: torch.Tensor,
) -> torch.Tensor:
    """Per-scenario first/second moment + sequence-level diversity matching loss."""
    scen_ids = cond.argmax(dim=-1)
    losses: List[torch.Tensor] = []
    for sid in torch.unique(scen_ids):
        mask = scen_ids == sid
        if int(mask.sum().item()) < 2:
            continue
        xr = x_real[mask]
        xf = x_fake[mask]
        mean_loss = torch.abs(xf.mean(dim=0) - xr.mean(dim=0)).mean()
        std_loss = torch.abs(
            torch.sqrt(xf.var(dim=0, unbiased=False) + 1e-6)
            - torch.sqrt(xr.var(dim=0, unbiased=False) + 1e-6)
        ).mean()
        # Penalize sequence-level mode collapse across samples of the same scenario
        seq_mean_r = xr.mean(dim=1)
        seq_mean_f = xf.mean(dim=1)
        seq_div_loss = torch.abs(
            torch.sqrt(seq_mean_f.var(dim=0, unbiased=False) + 1e-6)
            - torch.sqrt(seq_mean_r.var(dim=0, unbiased=False) + 1e-6)
        ).mean()
        losses.append(mean_loss + std_loss + seq_div_loss)
    if not losses:
        return torch.tensor(0.0, device=x_real.device)
    return torch.stack(losses).mean()


def _serialize_scaler(data: PreprocessedData) -> Dict[str, Any]:
    scaler = data.scaler
    return {
        "min_": scaler.min_.tolist(),
        "scale_": scaler.scale_.tolist(),
        "data_min_": scaler.data_min_.tolist(),
        "data_max_": scaler.data_max_.tolist(),
        "data_range_": scaler.data_range_.tolist(),
        "feature_range": list(scaler.feature_range),
        "n_features_in_": int(scaler.n_features_in_),
    }


def _evaluate_validation(
    model: ConditionalTimeGAN,
    val_loader: DataLoader,
    device: torch.device,
) -> Dict[str, float]:
    """Evaluate reconstruction, supervised, and moment-matching losses on held-out runs."""
    model.eval()
    mse = nn.MSELoss()
    recon_losses: List[float] = []
    sup_losses: List[float] = []
    moment_losses: List[float] = []

    with torch.no_grad():
        for x_val, c_val in val_loader:
            x_val = x_val.to(device)
            c_val = c_val.to(device)
            h, x_tilde = model.forward_autoencoder(x_val, c_val)
            h_sup = model.forward_supervisor(h, c_val)
            z = torch.rand(x_val.size(0), x_val.size(1), model.z_dim, device=device)
            _, h_hat = model.forward_generator(z, c_val)
            x_hat = model.recovery(h_hat, c_val)

            recon_losses.append(float(mse(x_tilde, x_val).item()))
            sup_losses.append(float(mse(h_sup[:, :-1, :], h[:, 1:, :]).item()))
            moment_losses.append(float(_conditional_moment_loss(x_val, x_hat, c_val).item()))

    return {
        "val_recon_mse": float(np.mean(recon_losses)),
        "val_sup_mse": float(np.mean(sup_losses)),
        "val_moment_loss": float(np.mean(moment_losses)),
    }


def train_timegan(config: TimeGANConfig) -> Tuple[Path, Dict[str, Any]]:
    """Train conditional TimeGAN on training runs and select best checkpoint via val runs."""
    set_reproducible_seed(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data = preprocess_datasets(
        data_dir=config.data_dir,
        runs_dir=config.runs_dir,
        seq_len=config.seq_len,
        stride=1,
        val_runs_per_scenario=config.val_runs_per_scenario,
    )

    train_x = data.train_sequences
    val_x = data.val_sequences
    if config.zero_indicator_dim > 0:
        train_x = np.concatenate([train_x, data.train_zero_indicators], axis=-1)
        val_x = np.concatenate([val_x, data.val_zero_indicators], axis=-1)

    train_ds = TensorDataset(
        torch.tensor(train_x, dtype=torch.float32),
        torch.tensor(data.train_scenario_onehot, dtype=torch.float32),
    )
    val_ds = TensorDataset(
        torch.tensor(val_x, dtype=torch.float32),
        torch.tensor(data.val_scenario_onehot, dtype=torch.float32),
    )

    generator_rng = torch.Generator().manual_seed(config.seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=config.batch_size,
        shuffle=True,
        generator=generator_rng,
    )
    val_loader = DataLoader(val_ds, batch_size=config.batch_size, shuffle=False)

    model = ConditionalTimeGAN(
        feature_dim=config.feature_dim,
        condition_dim=config.num_scenarios,
        hidden_dim=config.hidden_dim,
        z_dim=config.z_dim,
        num_layers=config.num_layers,
        zero_indicator_dim=config.zero_indicator_dim,
    ).to(device)

    mse = nn.MSELoss()
    bce = nn.BCEWithLogitsLoss()

    opt_er = torch.optim.Adam(
        list(model.embedder.parameters()) + list(model.recovery.parameters()),
        lr=config.learning_rate,
    )
    opt_s = torch.optim.Adam(model.supervisor.parameters(), lr=config.learning_rate)
    opt_g = torch.optim.Adam(
        list(model.generator.parameters()) + list(model.supervisor.parameters()),
        lr=config.learning_rate,
    )
    opt_d = torch.optim.Adam(model.discriminator.parameters(), lr=config.learning_rate)

    history: Dict[str, List[Dict[str, float]]] = {
        "reconstruction": [],
        "supervised": [],
        "joint": [],
    }
    start_time = time.perf_counter()

    # Stage 1: Reconstruction pretraining (Embedder + Recovery)
    for epoch in range(1, config.recon_epochs + 1):
        model.train()
        batch_losses: List[float] = []
        for x_b, c_b in train_loader:
            x_b, c_b = x_b.to(device), c_b.to(device)
            opt_er.zero_grad()
            _, x_tilde = model.forward_autoencoder(x_b, c_b)
            loss_r = 10.0 * torch.sqrt(mse(x_tilde, x_b) + 1e-8)
            loss_r.backward()
            opt_er.step()
            batch_losses.append(float(loss_r.item()))
        val_metrics = _evaluate_validation(model, val_loader, device)
        history["reconstruction"].append(
            {"epoch": epoch, "train_recon_loss": float(np.mean(batch_losses)), **val_metrics}
        )

    # Stage 2: Supervised temporal learning (Supervisor)
    for epoch in range(1, config.supervisor_epochs + 1):
        model.train()
        batch_losses = []
        for x_b, c_b in train_loader:
            x_b, c_b = x_b.to(device), c_b.to(device)
            opt_s.zero_grad()
            with torch.no_grad():
                h = model.embedder(x_b, c_b)
            h_sup = model.forward_supervisor(h, c_b)
            loss_s = mse(h_sup[:, :-1, :], h[:, 1:, :])
            loss_s.backward()
            opt_s.step()
            batch_losses.append(float(loss_s.item()))
        val_metrics = _evaluate_validation(model, val_loader, device)
        history["supervised"].append(
            {"epoch": epoch, "train_sup_loss": float(np.mean(batch_losses)), **val_metrics}
        )

    # Stage 3: Joint adversarial training (Generator + Supervisor + Embedder + Discriminator)
    best_val_moment = float("inf")
    best_state_dict = None

    for epoch in range(1, config.joint_epochs + 1):
        model.train()
        g_losses, d_losses, er_losses, v_losses = [], [], [], []
        for x_b, c_b in train_loader:
            x_b, c_b = x_b.to(device), c_b.to(device)
            bsz, seq_len, _ = x_b.shape

            # 3a. Train Generator + Supervisor (2 steps per D step, standard TimeGAN)
            for _ in range(2):
                opt_g.zero_grad()
                z = torch.rand(bsz, seq_len, config.z_dim, device=device)
                e_hat, h_hat = model.forward_generator(z, c_b)
                x_hat = model.recovery(h_hat, c_b)

                y_fake = model.forward_discriminator(h_hat, c_b)
                y_fake_e = model.forward_discriminator(e_hat, c_b)

                loss_u = bce(y_fake, torch.ones_like(y_fake))
                loss_u_e = bce(y_fake_e, torch.ones_like(y_fake_e))

                with torch.no_grad():
                    h_real = model.embedder(x_b, c_b)
                h_sup = model.forward_supervisor(h_real, c_b)
                loss_s = mse(h_sup[:, :-1, :], h_real[:, 1:, :])
                loss_s_gen = mse(h_hat[:, :-1, :], e_hat[:, 1:, :])
                loss_v = _conditional_moment_loss(x_b, x_hat, c_b)

                loss_g = (
                    loss_u
                    + config.gamma * loss_u_e
                    + 50.0 * torch.sqrt(loss_s + 1e-8)
                    + 10.0 * torch.sqrt(loss_s_gen + 1e-8)
                    + 20.0 * loss_v
                )
                loss_g.backward()
                torch.nn.utils.clip_grad_norm_(
                    list(model.generator.parameters()) + list(model.supervisor.parameters()),
                    max_norm=1.0,
                )
                opt_g.step()

                g_losses.append(float(loss_g.item()))
                v_losses.append(float(loss_v.item()))

            # 3b. Jointly refine Embedder + Recovery
            opt_er.zero_grad()
            h_real, x_tilde = model.forward_autoencoder(x_b, c_b)
            h_sup = model.forward_supervisor(h_real, c_b)
            loss_r = 10.0 * torch.sqrt(mse(x_tilde, x_b) + 1e-8)
            loss_s_er = mse(h_sup[:, :-1, :], h_real[:, 1:, :])
            loss_er = loss_r + 0.1 * loss_s_er
            loss_er.backward()
            opt_er.step()
            er_losses.append(float(loss_er.item()))

            # 3c. Train Discriminator
            z = torch.rand(bsz, seq_len, config.z_dim, device=device)
            with torch.no_grad():
                h_real = model.embedder(x_b, c_b)
                e_hat, h_hat = model.forward_generator(z, c_b)

            y_real = model.forward_discriminator(h_real, c_b)
            y_fake = model.forward_discriminator(h_hat, c_b)
            y_fake_e = model.forward_discriminator(e_hat, c_b)

            loss_d = (
                bce(y_real, torch.ones_like(y_real))
                + bce(y_fake, torch.zeros_like(y_fake))
                + config.gamma * bce(y_fake_e, torch.zeros_like(y_fake_e))
            )
            if float(loss_d.item()) > config.d_loss_threshold:
                opt_d.zero_grad()
                loss_d.backward()
                opt_d.step()
            d_losses.append(float(loss_d.item()))

        val_metrics = _evaluate_validation(model, val_loader, device)
        epoch_record = {
            "epoch": epoch,
            "train_g_loss": float(np.mean(g_losses)),
            "train_d_loss": float(np.mean(d_losses)),
            "train_er_loss": float(np.mean(er_losses)),
            "train_v_loss": float(np.mean(v_losses)),
            **val_metrics,
        }
        history["joint"].append(epoch_record)

        if val_metrics["val_moment_loss"] < best_val_moment:
            best_val_moment = val_metrics["val_moment_loss"]
            best_state_dict = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    duration_sec = time.perf_counter() - start_time
    if best_state_dict is None:
        best_state_dict = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    config.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = config.checkpoint_dir / config.checkpoint_name

    checkpoint = {
        "model_state_dict": best_state_dict,
        "config": config.to_dict(),
        "scaler_state": _serialize_scaler(data),
        "preprocessing_meta": data.get_transformation_metadata(),
        "feature_names": data.feature_names,
        "scenario_id_map": SCENARIO_ID_MAP,
        "train_run_ids": data.train_run_ids,
        "val_run_ids": data.val_run_ids,
        "parameter_summary": model.parameter_summary(),
        "training_duration_sec": round(duration_sec, 2),
        "best_val_moment_loss": best_val_moment,
        "loss_history": history,
    }
    torch.save(checkpoint, ckpt_path)

    return ckpt_path, checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description="Train conditional TimeGAN on FlowSynth AI runs.")
    parser.add_argument("--smoke-test", action="store_true", help="Run fast 2-epoch CPU smoke test.")
    parser.add_argument("--recon-epochs", type=int, default=None)
    parser.add_argument("--supervisor-epochs", type=int, default=None)
    parser.add_argument("--joint-epochs", type=int, default=None)
    parser.add_argument("--hidden-dim", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--checkpoint-name", type=str, default=None)
    args = parser.parse_args()

    cfg = smoke_test_config() if args.smoke_test else TimeGANConfig()
    if args.checkpoint_name is not None:
        cfg.checkpoint_name = args.checkpoint_name
    if args.recon_epochs is not None:
        cfg.recon_epochs = args.recon_epochs
    if args.supervisor_epochs is not None:
        cfg.supervisor_epochs = args.supervisor_epochs
    if args.joint_epochs is not None:
        cfg.joint_epochs = args.joint_epochs
    if args.hidden_dim is not None:
        cfg.hidden_dim = args.hidden_dim
        cfg.z_dim = args.hidden_dim
    if args.batch_size is not None:
        cfg.batch_size = args.batch_size
    if args.seed is not None:
        cfg.seed = args.seed

    ckpt_path, ckpt = train_timegan(cfg)
    print(f"Checkpoint saved: {ckpt_path}")
    print(f"Parameters: {json.dumps(ckpt['parameter_summary'])}")
    print(f"Duration: {ckpt['training_duration_sec']}s")
    print(f"Final Recon: {ckpt['loss_history']['reconstruction'][-1]}")
    print(f"Final Sup:   {ckpt['loss_history']['supervised'][-1]}")
    print(f"Final Joint: {ckpt['loss_history']['joint'][-1]}")


if __name__ == "__main__":
    main()
