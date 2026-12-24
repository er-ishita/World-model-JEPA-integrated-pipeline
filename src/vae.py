"""
Step 2 — V Model: Variational Autoencoder
==========================================
Compresses 64×64×3 frames → latent vector z (dim=32).

Architecture (paper Fig. 2):
  Encoder : 4× strided Conv2d  → Flatten → Linear → (μ, log σ²)
  Sample  : z = μ + σ·ε,  ε ~ N(0,I)   (reparameterization trick)
  Decoder : Linear → Reshape → 4× strided ConvTranspose2d → sigmoid

Channel progression:
  Encoder: 3 → 32 → 64 → 128 → 256  (stride=2 halves spatial each time)
           64 → 32 → 16 → 8  → 4    (spatial dimensions)
  Decoder: reverse of above

Loss:
  reconstruction = MSE(x_hat, x)           — pixel-level fidelity
  KL divergence  = -½ Σ(1 + log σ² - μ² - σ²)  — regularise latent space
  Free-bits trick: KL per dim clamped to ≥ KL_TOLERANCE
                   prevents posterior collapse on easy dimensions

Usage:
  from vae import VAE
  model = VAE(latent_size=32).to(device)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import config as cfg


# ── Encoder ────────────────────────────────────────────────────────────────────

class Encoder(nn.Module):
    """
    CNN encoder: (B,3,64,64) → (μ, log_var) each of shape (B, latent_size)

    4 convolutional layers, each with stride=2 (halves spatial resolution).
    BatchNorm + ReLU after each conv for stable training.
    Final flatten → two linear heads for μ and log σ².
    """
    def __init__(self, latent_size: int):
        super().__init__()
        self.latent_size = latent_size

        self.conv = nn.Sequential(
            # (B, 3,  64, 64) → (B, 32, 32, 32)
            nn.Conv2d(3,   32,  kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),

            # (B, 32, 32, 32) → (B, 64, 16, 16)
            nn.Conv2d(32,  64,  kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),

            # (B, 64, 16, 16) → (B, 128, 8, 8)
            nn.Conv2d(64,  128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),

            # (B, 128, 8, 8) → (B, 256, 4, 4)
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )

        # After 4 stride-2 convs on a 64×64 input: spatial = 4×4
        flat_dim = 256 * 4 * 4   # = 4096

        self.fc_mu     = nn.Linear(flat_dim, latent_size)
        self.fc_logvar = nn.Linear(flat_dim, latent_size)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.conv(x)                        # (B, 256, 4, 4)
        h = h.reshape(h.size(0), -1)              # (B, 4096)
        mu     = self.fc_mu(h)                  # (B, latent_size)
        log_var = self.fc_logvar(h)             # (B, latent_size)
        return mu, log_var


# ── Decoder ────────────────────────────────────────────────────────────────────

class Decoder(nn.Module):
    """
    CNN decoder: z (B, latent_size) → x_hat (B, 3, 64, 64)

    Linear projection → reshape → 4 transposed convolutions mirror the encoder.
    Sigmoid output squashes pixel values to [0, 1] to match normalised inputs.
    """
    def __init__(self, latent_size: int):
        super().__init__()

        flat_dim = 256 * 4 * 4   # = 4096

        self.fc = nn.Linear(latent_size, flat_dim)

        self.deconv = nn.Sequential(
            # (B, 256, 4, 4) → (B, 128, 8, 8)
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),

            # (B, 128, 8, 8) → (B, 64, 16, 16)
            nn.ConvTranspose2d(128, 64,  kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),

            # (B, 64, 16, 16) → (B, 32, 32, 32)
            nn.ConvTranspose2d(64,  32,  kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),

            # (B, 32, 32, 32) → (B, 3, 64, 64)
            nn.ConvTranspose2d(32,  3,   kernel_size=4, stride=2, padding=1),
            nn.Sigmoid(),   # output in [0,1] — matches /255 normalisation
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = self.fc(z)                          # (B, 4096)
        h = h.view(h.size(0), 256, 4, 4)       # (B, 256, 4, 4)
        return self.deconv(h)                   # (B, 3, 64, 64)


# ── VAE ────────────────────────────────────────────────────────────────────────

class VAE(nn.Module):
    """
    Full VAE: Encoder + reparameterization + Decoder.

    The reparameterization trick lets gradients flow through the stochastic
    sampling step:  z = μ + σ · ε,  ε ~ N(0, I)

    At inference time, encode() returns μ directly (no noise) for stability.
    """
    def __init__(self, latent_size: int = cfg.LATENT_SIZE):
        super().__init__()
        self.latent_size = latent_size
        self.encoder = Encoder(latent_size)
        self.decoder = Decoder(latent_size)

    def reparameterize(self, mu: torch.Tensor,
                       log_var: torch.Tensor) -> torch.Tensor:
        """
        Sample z using the reparameterization trick.
        During training: z = μ + exp(0.5·log_var) · ε
        """
        std = torch.exp(0.5 * log_var)         # σ = exp(log σ)
        eps = torch.randn_like(std)             # ε ~ N(0, I)
        return mu + std * eps

    def forward(self, x: torch.Tensor
                ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns: (x_hat, mu, log_var)
          x_hat   — reconstructed frame, same shape as x
          mu      — latent mean
          log_var — latent log-variance
        """
        mu, log_var = self.encoder(x)
        z = self.reparameterize(mu, log_var)
        x_hat = self.decoder(z)
        return x_hat, mu, log_var

    @torch.no_grad()
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """
        Inference-time encoding: returns μ (no stochastic noise).
        Used when extracting latents for MDN-RNN training.
        """
        mu, _ = self.encoder(x)
        return mu

    @torch.no_grad()
    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Decode a latent vector back to a frame."""
        return self.decoder(z)


# ── Loss ───────────────────────────────────────────────────────────────────────

def vae_loss(x: torch.Tensor,
             x_hat: torch.Tensor,
             mu: torch.Tensor,
             log_var: torch.Tensor,
             kl_tolerance: float = cfg.KL_TOLERANCE
             ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    VAE loss = Reconstruction loss + KL divergence.

    Reconstruction — MSE per pixel, summed over pixels then averaged over batch.
    Why MSE instead of BCE?
      The paper uses MSE. BCE assumes pixel independence and a Bernoulli
      distribution; MSE is simpler and works well for continuous pixel values.

    KL divergence (per dimension, analytical form for Gaussian):
      KL(q||p) = -½ (1 + log σ² - μ² - σ²)

    Free-bits trick (kl_tolerance):
      Clamp each KL dimension to be at least `kl_tolerance`.
      This prevents the model from "cheating" by collapsing easy dimensions
      to the prior while ignoring them entirely (posterior collapse).
      Paper value: 0.5 nats per dimension.

    Returns: (total_loss, recon_loss, kl_loss)  — all scalar tensors
    """
    B = x.size(0)

    # Reconstruction: MSE summed over spatial/channel dims, averaged over batch
    recon_loss = F.mse_loss(x_hat, x, reduction="sum") / B

    # KL per latent dimension: shape (B, latent_size)
    kl_per_dim = -0.5 * (1.0 + log_var - mu.pow(2) - log_var.exp())

    # Free bits: floor each dimension's KL at kl_tolerance
    kl_per_dim = torch.clamp(kl_per_dim, min=kl_tolerance)

    # Sum over latent dims, average over batch
    kl_loss = kl_per_dim.sum(dim=1).mean()

    total_loss = recon_loss + kl_loss
    return total_loss, recon_loss, kl_loss


# ── Quick model summary ────────────────────────────────────────────────────────

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")

    model = VAE(latent_size=cfg.LATENT_SIZE).to(device)

    # Count parameters
    total = sum(p.numel() for p in model.parameters())
    enc   = sum(p.numel() for p in model.encoder.parameters())
    dec   = sum(p.numel() for p in model.decoder.parameters())
    print(f"VAE Parameters")
    print(f"  Encoder : {enc:,}")
    print(f"  Decoder : {dec:,}")
    print(f"  Total   : {total:,}")

    # Forward pass sanity check
    x = torch.randn(4, 3, 64, 64).to(device)
    x_hat, mu, log_var = model(x)
    loss, recon, kl = vae_loss(x, x_hat, mu, log_var)

    print(f"\nForward pass (batch=4, 64×64×3)")
    print(f"  x shape     : {x.shape}")
    print(f"  x_hat shape : {x_hat.shape}")
    print(f"  mu shape    : {mu.shape}")
    print(f"  Total loss  : {loss.item():.4f}")
    print(f"  Recon loss  : {recon.item():.4f}")
    print(f"  KL loss     : {kl.item():.4f}")

    # Encode-only path
    z = model.encode(x)
    print(f"\n  encode() → z shape: {z.shape}")