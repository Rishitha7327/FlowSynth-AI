"""Conditional TimeGAN architecture in PyTorch for synthetic traffic generation."""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn


class _ConditionalGRUBlock(nn.Module):
    """Shared conditional GRU backbone followed by a linear projection."""

    def __init__(
        self,
        input_dim: int,
        condition_dim: int,
        hidden_dim: int,
        output_dim: int,
        num_layers: int = 2,
        activate_sigmoid: bool = True,
    ) -> None:
        super().__init__()
        self.rnn = nn.GRU(
            input_size=input_dim + condition_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
        )
        self.head = nn.Linear(hidden_dim, output_dim)
        self.activation = nn.Sigmoid() if activate_sigmoid else nn.Identity()

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        if cond.ndim == 2:
            cond_seq = cond.unsqueeze(1).expand(-1, x.size(1), -1)
        else:
            cond_seq = cond
        rnn_in = torch.cat([x, cond_seq], dim=-1)
        out, _ = self.rnn(rnn_in)
        return self.activation(self.head(out))


class Embedder(nn.Module):
    """Maps real traffic sequences + scenario condition into latent space."""

    def __init__(
        self,
        feature_dim: int,
        condition_dim: int,
        hidden_dim: int,
        num_layers: int = 2,
    ) -> None:
        super().__init__()
        self.net = _ConditionalGRUBlock(
            input_dim=feature_dim,
            condition_dim=condition_dim,
            hidden_dim=hidden_dim,
            output_dim=hidden_dim,
            num_layers=num_layers,
            activate_sigmoid=True,
        )

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        return self.net(x, cond)


class Recovery(nn.Module):
    """Reconstructs normalized traffic sequences from latent representations."""

    def __init__(
        self,
        hidden_dim: int,
        condition_dim: int,
        feature_dim: int,
        num_layers: int = 2,
    ) -> None:
        super().__init__()
        self.net = _ConditionalGRUBlock(
            input_dim=hidden_dim,
            condition_dim=condition_dim,
            hidden_dim=hidden_dim,
            output_dim=feature_dim,
            num_layers=num_layers,
            activate_sigmoid=True,
        )

    def forward(self, h: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        return self.net(h, cond)


class Generator(nn.Module):
    """Generates synthetic latent sequences from random noise + scenario condition."""

    def __init__(
        self,
        z_dim: int,
        condition_dim: int,
        hidden_dim: int,
        num_layers: int = 2,
    ) -> None:
        super().__init__()
        self.net = _ConditionalGRUBlock(
            input_dim=z_dim,
            condition_dim=condition_dim,
            hidden_dim=hidden_dim,
            output_dim=hidden_dim,
            num_layers=num_layers,
            activate_sigmoid=True,
        )

    def forward(self, z: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        return self.net(z, cond)


class Supervisor(nn.Module):
    """Models temporal next-step transitions inside the latent space."""

    def __init__(
        self,
        hidden_dim: int,
        condition_dim: int,
        num_layers: int = 2,
    ) -> None:
        super().__init__()
        sup_layers = max(1, num_layers - 1)
        self.net = _ConditionalGRUBlock(
            input_dim=hidden_dim,
            condition_dim=condition_dim,
            hidden_dim=hidden_dim,
            output_dim=hidden_dim,
            num_layers=sup_layers,
            activate_sigmoid=True,
        )

    def forward(self, h: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        return self.net(h, cond)


class Discriminator(nn.Module):
    """Distinguishes real vs. synthetic latent sequences conditioned on scenario."""

    def __init__(
        self,
        hidden_dim: int,
        condition_dim: int,
        num_layers: int = 2,
    ) -> None:
        super().__init__()
        self.net = _ConditionalGRUBlock(
            input_dim=hidden_dim,
            condition_dim=condition_dim,
            hidden_dim=hidden_dim,
            output_dim=1,
            num_layers=num_layers,
            activate_sigmoid=False,
        )

    def forward(self, h: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        return self.net(h, cond)


class ConditionalTimeGAN(nn.Module):
    """Five-component conditional TimeGAN for multi-scenario traffic sequences."""

    def __init__(
        self,
        feature_dim: int = 6,
        condition_dim: int = 3,
        hidden_dim: int = 24,
        z_dim: int = 24,
        num_layers: int = 2,
        zero_indicator_dim: int = 0,
    ) -> None:
        super().__init__()
        self.feature_dim = feature_dim
        self.zero_indicator_dim = zero_indicator_dim
        self.total_dim = feature_dim + zero_indicator_dim
        self.condition_dim = condition_dim
        self.hidden_dim = hidden_dim
        self.z_dim = z_dim
        self.num_layers = num_layers

        self.embedder = Embedder(self.total_dim, condition_dim, hidden_dim, num_layers)
        self.recovery = Recovery(hidden_dim, condition_dim, self.total_dim, num_layers)
        self.generator = Generator(z_dim, condition_dim, hidden_dim, num_layers)
        self.supervisor = Supervisor(hidden_dim, condition_dim, num_layers)
        self.discriminator = Discriminator(hidden_dim, condition_dim, num_layers)

    def forward_autoencoder(
        self, x: torch.Tensor, cond: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode real sequences and reconstruct them."""
        h = self.embedder(x, cond)
        x_tilde = self.recovery(h, cond)
        return h, x_tilde

    def forward_supervisor(self, h: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """Predict next-step latent representations."""
        return self.supervisor(h, cond)

    def forward_generator(
        self, z: torch.Tensor, cond: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Generate unsupervised (e_hat) and supervised (h_hat) latent sequences."""
        e_hat = self.generator(z, cond)
        h_hat = self.supervisor(e_hat, cond)
        return e_hat, h_hat

    def forward_discriminator(self, h: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """Score latent sequences (real vs. synthetic logits)."""
        return self.discriminator(h, cond)

    @torch.no_grad()
    def generate(
        self,
        num_sequences: int,
        seq_len: int,
        cond: torch.Tensor,
        device: torch.device | str = "cpu",
    ) -> torch.Tensor:
        """Sample synthetic normalized traffic sequences (N, T, F) in [0, 1]."""
        self.eval()
        cond = cond.to(device)
        if cond.size(0) != num_sequences:
            raise ValueError(
                f"cond batch size ({cond.size(0)}) must match num_sequences ({num_sequences})"
            )
        z = torch.rand(num_sequences, seq_len, self.z_dim, device=device)
        _, h_hat = self.forward_generator(z, cond)
        x_hat = self.recovery(h_hat, cond)
        return x_hat

    def parameter_summary(self) -> Dict[str, int]:
        """Return trainable parameter counts per component and total."""
        components = {
            "embedder": self.embedder,
            "recovery": self.recovery,
            "generator": self.generator,
            "supervisor": self.supervisor,
            "discriminator": self.discriminator,
        }
        summary = {
            name: sum(p.numel() for p in mod.parameters() if p.requires_grad)
            for name, mod in components.items()
        }
        summary["total"] = sum(summary.values())
        return summary
