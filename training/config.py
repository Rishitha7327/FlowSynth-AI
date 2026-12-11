"""Configuration dataclasses for conditional TimeGAN training."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict


PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass
class TimeGANConfig:
    """CPU-friendly hyperparameters and paths for conditional TimeGAN."""

    seq_len: int = 24
    feature_dim: int = 6
    zero_indicator_dim: int = 4
    zero_gate_threshold: float = 0.5
    num_scenarios: int = 3
    hidden_dim: int = 24
    z_dim: int = 24
    num_layers: int = 2

    batch_size: int = 128
    learning_rate: float = 1e-3
    recon_epochs: int = 15
    supervisor_epochs: int = 15
    joint_epochs: int = 20
    gamma: float = 1.0
    d_loss_threshold: float = 0.15

    seed: int = 42
    val_runs_per_scenario: int = 1
    data_dir: Path = PROJECT_ROOT / "data"
    runs_dir: Path = PROJECT_ROOT / "data" / "runs"
    checkpoint_dir: Path = PROJECT_ROOT / "models" / "checkpoints"
    checkpoint_name: str = "timegan_best.pt"

    def to_dict(self) -> Dict[str, Any]:
        raw = asdict(self)
        for key in ("data_dir", "runs_dir", "checkpoint_dir"):
            raw[key] = str(raw[key])
        return raw


def smoke_test_config() -> TimeGANConfig:
    """Fast CPU configuration for end-to-end smoke testing."""
    return TimeGANConfig(
        hidden_dim=16,
        z_dim=16,
        num_layers=2,
        batch_size=256,
        recon_epochs=4,
        supervisor_epochs=4,
        joint_epochs=4,
        checkpoint_name="timegan_smoke.pt",
    )
