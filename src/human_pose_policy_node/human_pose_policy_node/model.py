"""Variational Autoencoder for human arm tether points with configurable latent bits."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class VAEConfig:
    num_points: int = 12
    point_dim: int = 3
    latent_dim: int = 8
    bits_per_dim: int | None = None
    quant_bound: float = 3.0
    hidden_dim: int = 256
    num_layers: int = 3
    dropout: float = 0.0

    @property
    def input_dim(self) -> int:
        return self.num_points * self.point_dim

    @property
    def total_latent_bits(self) -> int:
        bpd = 32 if self.bits_per_dim is None else self.bits_per_dim
        return self.latent_dim * bpd


def ste_quantize(
    z: torch.Tensor, bits_per_dim: int | None, bound: float = 3.0
) -> torch.Tensor:
    """Uniform scalar quantization on [-bound, bound] using a straight-through estimator."""
    if bits_per_dim is None:
        return z
    if bits_per_dim < 1:
        raise ValueError(f"bits_per_dim must be >= 1, got {bits_per_dim}")
    levels = (1 << bits_per_dim) - 1
    z_clamped = z.clamp(-bound, bound)
    scaled = (z_clamped + bound) / (2.0 * bound) * levels
    quantized_scaled = scaled + (torch.round(scaled) - scaled).detach()
    return quantized_scaled / levels * (2.0 * bound) - bound


class ResidualMLPBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Dropout(dropout) if dropout > 0.0 else nn.Identity(),
            nn.Linear(dim, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class TetherEncoder(nn.Module):
    """Encodes raw human tether points (B, num_points, 3) into Gaussian posterior parameters."""

    def __init__(self, config: VAEConfig) -> None:
        super().__init__()
        self.config = config
        self.register_buffer("mean", torch.zeros(config.num_points, config.point_dim))
        self.register_buffer("std", torch.ones(config.num_points, config.point_dim))

        self.in_proj = nn.Linear(config.input_dim, config.hidden_dim)
        self.blocks = nn.ModuleList(
            [
                ResidualMLPBlock(config.hidden_dim, dropout=config.dropout)
                for _ in range(config.num_layers)
            ]
        )
        self.out_norm = nn.LayerNorm(config.hidden_dim)
        self.fc_mu = nn.Linear(config.hidden_dim, config.latent_dim)
        self.fc_logvar = nn.Linear(config.hidden_dim, config.latent_dim)

    def set_normalization(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        self.mean.copy_(mean)
        self.std.copy_(std.clamp_min(1e-6))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x_norm = (x - self.mean) / self.std.clamp_min(1e-6)
        h = self.in_proj(x_norm.reshape(x.shape[0], -1))
        for block in self.blocks:
            h = block(h)
        h = F.silu(self.out_norm(h))
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h).clamp(-10.0, 4.0)
        return mu, logvar

    def encode_latent(
        self, x: torch.Tensor, deterministic: bool = True
    ) -> torch.Tensor:
        mu, logvar = self(x)
        if deterministic:
            z = mu
        else:
            std = torch.exp(0.5 * logvar)
            z = mu + std * torch.randn_like(std)
        return ste_quantize(z, self.config.bits_per_dim, bound=self.config.quant_bound)


class TetherDecoder(nn.Module):
    """Decodes latent vectors (B, latent_dim) back to raw tether points (B, num_points, 3)."""

    def __init__(self, config: VAEConfig) -> None:
        super().__init__()
        self.config = config
        self.register_buffer("mean", torch.zeros(config.num_points, config.point_dim))
        self.register_buffer("std", torch.ones(config.num_points, config.point_dim))

        self.in_proj = nn.Linear(config.latent_dim, config.hidden_dim)
        self.blocks = nn.ModuleList(
            [
                ResidualMLPBlock(config.hidden_dim, dropout=config.dropout)
                for _ in range(config.num_layers)
            ]
        )
        self.out_norm = nn.LayerNorm(config.hidden_dim)
        self.out_proj = nn.Linear(config.hidden_dim, config.input_dim)

    def set_normalization(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        self.mean.copy_(mean)
        self.std.copy_(std.clamp_min(1e-6))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(z)
        for block in self.blocks:
            h = block(h)
        h = F.silu(self.out_norm(h))
        out_norm = self.out_proj(h).reshape(
            z.shape[0], self.config.num_points, self.config.point_dim
        )
        return out_norm * self.std + self.mean


class TetherVAE(nn.Module):
    """Gaussian VAE with optional STE scalar bit-quantization in the latent bottleneck."""

    def __init__(self, config: VAEConfig) -> None:
        super().__init__()
        self.config = config
        self.encoder = TetherEncoder(config)
        self.decoder = TetherDecoder(config)

    def set_normalization(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        self.encoder.set_normalization(mean, std)
        self.decoder.set_normalization(mean, std)

    def reparameterize(
        self, mu: torch.Tensor, logvar: torch.Tensor, deterministic: bool = False
    ) -> torch.Tensor:
        if deterministic:
            return mu
        std = torch.exp(0.5 * logvar)
        return mu + std * torch.randn_like(std)

    def forward(
        self, x: torch.Tensor, deterministic: bool = False
    ) -> dict[str, torch.Tensor]:
        mu, logvar = self.encoder(x)
        z_raw = self.reparameterize(mu, logvar, deterministic=deterministic)
        z = ste_quantize(z_raw, self.config.bits_per_dim, bound=self.config.quant_bound)
        recon = self.decoder(z)
        return {
            "recon": recon,
            "z": z,
            "z_raw": z_raw,
            "mu": mu,
            "logvar": logvar,
        }

    def save_components(
        self,
        save_dir: str | Path,
        *,
        epoch: int,
        global_step: int,
        optimizer_state: dict[str, Any] | None = None,
        metrics: dict[str, float] | None = None,
    ) -> None:
        """Save standalone encoder.pt, standalone decoder.pt, and full vae.pt."""
        out_dir = Path(save_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        cfg_dict = asdict(self.config)
        common = {
            "config": cfg_dict,
            "epoch": epoch,
            "global_step": global_step,
            "metrics": metrics or {},
        }
        torch.save(
            {"state_dict": self.encoder.state_dict(), **common}, out_dir / "encoder.pt"
        )
        torch.save(
            {"state_dict": self.decoder.state_dict(), **common}, out_dir / "decoder.pt"
        )
        vae_payload = {"state_dict": self.state_dict(), **common}
        if optimizer_state is not None:
            vae_payload["optimizer_state_dict"] = optimizer_state
        torch.save(vae_payload, out_dir / "vae.pt")

    @classmethod
    def load_encoder(
        cls, path: str | Path, map_location: str | torch.device = "cpu"
    ) -> TetherEncoder:
        ckpt = torch.load(path, map_location=map_location, weights_only=True)
        encoder = TetherEncoder(VAEConfig(**ckpt["config"])).to(map_location)
        encoder.load_state_dict(ckpt["state_dict"])
        return encoder

    @classmethod
    def load_decoder(
        cls, path: str | Path, map_location: str | torch.device = "cpu"
    ) -> TetherDecoder:
        ckpt = torch.load(path, map_location=map_location, weights_only=True)
        decoder = TetherDecoder(VAEConfig(**ckpt["config"])).to(map_location)
        decoder.load_state_dict(ckpt["state_dict"])
        return decoder


def compute_vae_loss(
    x: torch.Tensor,
    recon: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    *,
    recon_loss_type: Literal["mse", "l1", "smooth_l1"] = "mse",
    beta: float = 1e-4,
) -> dict[str, torch.Tensor]:
    """Compute reconstruction loss, analytic Gaussian KL divergence, and L1/MPJPE metrics."""
    if recon_loss_type == "mse":
        recon_loss = F.mse_loss(recon, x)
    elif recon_loss_type == "l1":
        recon_loss = F.l1_loss(recon, x)
    elif recon_loss_type == "smooth_l1":
        recon_loss = F.smooth_l1_loss(recon, x, beta=0.01)
    else:
        raise ValueError(f"Unsupported recon_loss_type: {recon_loss_type!r}")

    # KL(q(z|x) || N(0, I)) summed over latent dims, averaged over batch (in nats)
    kl_per_sample = -0.5 * torch.sum(1.0 + logvar - mu.pow(2) - logvar.exp(), dim=-1)
    kl_loss = kl_per_sample.mean()
    kl_bits = kl_loss / math.log(2.0)

    loss = recon_loss + beta * kl_loss

    with torch.no_grad():
        l1_m = F.l1_loss(recon, x)
        mpjpe_m = torch.linalg.norm(recon - x, dim=-1).mean()

    return {
        "loss": loss,
        "recon_loss": recon_loss,
        "kl_loss": kl_loss,
        "kl_bits": kl_bits,
        "l1_m": l1_m,
        "l1_mm": l1_m * 1000.0,
        "mpjpe_mm": mpjpe_m * 1000.0,
    }
